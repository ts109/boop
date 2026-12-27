# Boop

Boop (Byrd--Omojokun Optimizer) derives problem-specific SQP solvers from
SymPy nonlinear programs. The current prototype supports nonlinear equality
constraints and parameterized box constraints.

Boop targets small, smooth nonlinear programs for which predictable execution
time and a small deployment footprint matter. It is particularly well suited to
problems with:

- roughly 100 decision variables or fewer (this is a practical target rather
  than a hard limit, and larger problems may also work well);
- twice-continuously differentiable (`C²`) objective and constraint functions;
  and
- a low-dimensional equality-constraint tangent space, meaning that the number
  of independent equality constraints is close to the number of decision
  variables.

This structure occurs, for example, in model predictive control (MPC) and
trajectory optimization when the system dynamics are represented explicitly as
equality constraints. Boop also supports lower and upper bounds on the decision
variables; the bounds may depend on run-time parameters.

Boop is designed for hard real-time use. The generated solver performs a fixed
number of outer SQP iterations, with a fixed upper bound on the work performed
by each inner conjugate-gradient solve. Consequently, the solver has a bounded
algorithmic workload and does not depend on convergence-based stopping tests.
Actual worst-case execution time still needs to be established for the chosen
compiler, target hardware, and integration environment.

For suitable problems, the specialized generated solver can also achieve
sub-millisecond solve times on typical desktop CPUs. Performance depends on the
problem dimensions and structure, solver settings, compiler, and processor, so
applications should benchmark their own generated solver.

Boop uses ahead-of-time code generation: it translates the symbolic nonlinear
program into standard C11 source code. All solver storage is statically sized,
and the generated runtime uses only a small subset of the C standard library.
Problem-specific linear-algebra operations—including sparse equality-system
assembly and factorization—are emitted directly as C code, so the generated
solver does not require BLAS, LAPACK, or another numerical library. This makes
it portable across desktop and embedded targets with a conforming C11 toolchain
and well suited to resource-constrained real-time applications.

```python
import sympy

from boop import NonlinearProgram, SolverOptions, create_compiled_solver

x, y = sympy.symbols("x y")
nlp = NonlinearProgram(
    x=(x, y),
    f=x**2 + y**2,
    g=(x**2 + y - 1,),
    lb=(0, 0),
    ub=(2, 2),
)
solver = create_compiled_solver(nlp, SolverOptions(sqp_iterations=20))
solution = solver([0.8, 0.4])
```

For a full numerical trace, request native diagnostics:

```python
result = solver([0.8, 0.4], diagnostics=True)
print(result.diagnostics.procedure)
print(result.diagnostics.violation)
```

Diagnostic histories remain in the native C structure until their corresponding
Python properties are accessed.

The generation pipeline is deliberately explicit:

1. `build_evaluator_ir` differentiates the normalized `NonlinearProgram`.
2. `analyze_equality_sparsity` plans Gram assembly, fill reduction, and LDL.
3. `generate_program` bundles those target-independent representations.
4. The evaluator and linear-algebra emitters translate their respective IRs.
5. `generate_c_solver` combines generated code with the handwritten C runtime.
6. `create_compiled_solver` optionally compiles and caches a CPython extension.

The generated program contains SymPy expressions for the evaluator and a
problem-specific sparse LDLᵀ schedule. At runtime Boop:

1. evaluates the objective, equalities, objective gradient and Hessian, and
   equality Jacobian;
2. eliminates active bound variables;
3. assembles and factors `E_F E_F.T + rho I`, regularizing only equalities;
4. computes a Byrd--Omojokun normal step;
5. computes the tangential step with projected Steihaug CG;
6. converts a blocking box constraint into a transition-only SQP iteration;
7. tries a box-feasible second-order correction and the uncorrected step; and
8. checks both trial types against the current point and a selective filter.

The switching and filter updates follow the composite-step SQP filter in
[Fletcher et al., Algorithm 2.1](https://pure.unamur.be/ws/portalfiles/portal/1420623/SIAM35725.pdf#page=9).
For a positive predicted objective decrease of at least
`filter_switch * violation**2`, the actual decrease must reach
`trust_accept` times the prediction. The quadratic model uses the trial's
full displacement. A ratio of at least `trust_good` expands the radius by
`trust_expand` when the step uses at least 90% of the radius. The default initial radius is 0.5. Other accepted
steps preserve the radius. Rejection multiplies it by `trust_shrink`.

Only accepted feasibility steps add the previous point to the filter,
discarding entries it dominates. The initial filter is empty.
The native solver keeps the lowest-cost feasible point seen among the
box-projected initial guess and accepted iterates. It always returns that
point, breaking cost ties by lower violation. If none qualified, it returns
the least-violating point, breaking ties by lower cost, with `feasible=False`.
Feasibility uses
the equality infinity norm and `feasibility_tolerance` (default 1e-8).
This selection does not change the search or the diagnostic history.

With diagnostics enabled, `result.objective`, `result.violation` and
`result.feasible` describe `result.x`. The zero-based `result.iteration`
identifies the returned history row, with -1 for a retained initial point.
The C API exposes the same metadata in `workspace.result` after BOOP_OK.
Without diagnostics Python returns the same vector alone.

The initial guess is projected onto the box. Bound crossings never reach the
filter: blocking bounds update the working set while the iterate, trust radius,
and filter remain unchanged. Bounds with invalid multipliers are removed in the
same transition-only fashion.

Each solver instance remembers reached, nonfixed bounds of its last feasible
incumbent. On the next call, only matching contacts at the projected start
are eligible. The first iteration checks independence using its usual factors.
Admitting bounds consumes that iteration (`warm-start`), otherwise normal
discovery proceeds immediately. Single-iteration solves skip seeding. An
infeasible return clears the cache. Standalone C callers must initialize
`BoopWorkspace workspace = {0};` before first use. Use separate workspaces
for independent sequences.

The outer SQP and inner CG iteration counts are fixed. Numerical zero checks
inside linear algebra prevent undefined divisions but are not optimization
termination criteria.

Boop has no interpreted numerical backend. `generate_c_solver(nlp).write(directory)`
emits a standalone C11 solver. Its
public API uses caller-owned workspace and diagnostic structures and performs
no dynamic allocation. `create_compiled_solver(nlp)` builds and caches a CPython
extension around the same runtime. The extension accepts ordinary sequences
(including NumPy arrays through Python's sequence protocol) without using the
NumPy C API, and solutions are returned as plain `list[float]` values. When
diagnostics are requested, it returns an extension-backed object whose
individual histories are converted to Python lists only when their properties
are accessed.

JIT compilation uses setuptools' standard Python extension builder. It honors
`CC`, `CPPFLAGS`, `CFLAGS`, `LDFLAGS`, and `LDSHARED` using the builder's normal
precedence, without adding optimization or warning flags. For example,
`CFLAGS="-O0 -g" python your_script.py` requests a debug build on GCC/Clang.
Build settings are included in the cache key, so changing them rebuilds the
extension. The compiler must support the generated C code (C11); select any
required language-standard option through your toolchain's flags.

Lookup tables are declared alongside scalar parameters. Their shapes are fixed
when generating the solver; coordinates and samples are supplied at runtime:

```python
from boop import LUT

curve = LUT(shape=(4,))
surface = LUT(shape=(3, 2))
nlp = NonlinearProgram(
    x=(x, y),
    f=(curve(x) - 1)**2 + (surface(x, y) - 2)**2,
    luts=(curve, surface),
)
solver = create_compiled_solver(nlp)
solution = solver(
    [0.8, 0.4],
    luts=[
        (([0, 0.5, 1, 2],), [0, 0.2, 1, 3]),
        (([0, 1, 2], [0, 2]), [[0, 2], [1, 3], [4, 6]]),
    ],
)
```

Each runtime slot is `(nodes, values)` in `nlp.luts` declaration order. Nodes
must be finite and strictly increasing, with at least two nodes per axis.
Samples must be finite and match the declared shape. In 2D, `values[i][j]`
belongs to the first axis's node `i` and the second axis's node `j`.

Boop uses natural cubic splines in 1D and their C² tensor product in 2D.
Outside the grid, it extends the boundary polynomial. Spline construction is
linear in the number of samples and happens inside every solve, before the SQP
iterations. Axis factorizations are reused within construction. The solver
stores values and first derivatives at nodes (including mixed derivatives in
2D), then evaluates local Hermite polynomials with analytic gradients and
Hessians. No user derivative implementation is required.

The generated C API accepts `const BoopLutInput *luts` between the scalar
parameters and solution arguments of `boop_solve`. Each declaration-order input
contains `nodes[2]` and `values` pointers; 1D inputs leave `nodes[1]` null. A 2D
sample array is contiguous in row-major order, `values[i * ny + j]`. The
`BOOP_LUT_COUNT` and `BOOP_LUT_SHAPES` configuration macros describe the required
inputs. Pass `NULL` when no LUTs are declared. All spline fields and scratch
storage are statically sized in the caller-owned workspace. Preparation has a
bounded workload fixed by the declared shapes, and each query uses binary
search followed by fixed-size polynomial arithmetic.

An active working set can contain at most `n - m` variable bounds alongside `m`
equalities. Simultaneous blocking bounds are admitted within that capacity;
when it is full, the proposed trial is shortened at the first blocking bound.
These operations stay inside the configured SQP iteration budget. They do not
relax box bounds or imply that the equalities of an infeasible problem were solved.

An invalid initial/fixed working set still raises `RuntimeError` with status 3.
The exception's `solver_state` dictionary exposes `status`, `equalities`, `x` and
`active_bounds` for investigation. Other native errors retain their status code.

Bound-count capacity alone is insufficient: added bound normals must also be
independent of the equalities and current working bounds. Boop checks this by
projecting and orthogonalizing candidate normals with the existing factorization;
no additional factorization/retry loop is introduced.
`active_set_independence_tolerance` controls the squared projected norm threshold.
Objective multiplier releases require a reached, stationary, equality-feasible
face, controlled by `active_set_feasibility_tolerance`. Above
`restoration_tolerance`, iterations on active working faces use the normal
step to repair feasibility. If that repair exceeds the trust radius, its
multipliers can release obstructing reached bounds. If a repair fits the
radius but an effectively zero box fraction prevents movement and no blocker
can be added, the same multipliers may release one reached, nonfixed bound.
This transition preserves the radius and defers the normal-only repair to
the next iteration. Without a suitable release, ordinary trial handling applies.
Diagnostics include `blocking_variable` (first tied index or -1),
`blocking_fraction` (one if unrestricted) and `transition_reason` (`none`,
`warm-start`, `activate`, `objective-release`, `restoration-release`, `blocked-release` or
`rejection-cleanup`). These iterations
share the same SQP budget. Second-order corrections are shortened at box
boundaries before evaluation instead of being discarded for crossing them.

Code generation uses exact repeated-subtree sharing by default. It performs no
symbolic simplification, expansion, factoring, or algebraic CSE. Derivatives
are computed with `simplify=False`; SymPy's ordinary expression construction
and derivative rules still apply. To compare generation and execution costs,
pass `share_subexpressions=False` to either `generate_c_solver` or
`create_compiled_solver`. Disabling sharing can increase generated source size,
compiler work, and repeated calculations at runtime.

See [the code-generation performance audit](docs/codegen-performance.md) for
measurements, remaining bottlenecks, and compilation/runtime tradeoffs. The
reproducible sparse MPC benchmark is `benchmarks/codegen.py`.

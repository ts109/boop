"""Tests for numerical SQP behavior."""

import numpy
import pytest
import sympy

from boop import NonlinearProgram, SolverOptions, create_compiled_solver


def test_equality_constrained_quadratic() -> None:
    """Solve a well-conditioned equality-constrained quadratic."""
    x, y = sympy.symbols("x y")
    model = NonlinearProgram(
        x=(x, y),
        f=(x - sympy.Rational(1, 2)) ** 2 + (y - sympy.Rational(1, 2)) ** 2,
        g=(x + y - 1,),
        lb=(0, 0),
        ub=(2, 2),
    )
    solver = create_compiled_solver(model, SolverOptions(sqp_iterations=6, cg_iterations=4))
    result = solver([0.8, 0.8], diagnostics=True)
    numpy.testing.assert_allclose(result.x, [0.5, 0.5], atol=1e-8)
    assert len(result.diagnostics.procedure) == 6
    assert result.diagnostics.accepted[0]
    assert set(result.diagnostics.procedure) <= {"byrd-omojukun", "rejected"}


def test_active_upper_bound_is_identified_and_enforced() -> None:
    """Identify an optimal upper bound and enforce it exactly."""
    x = sympy.symbols("x")
    model = NonlinearProgram(x=(x,), f=(x - 2) ** 2, lb=(0,), ub=(1,))
    solver = create_compiled_solver(
        model,
        SolverOptions(sqp_iterations=8, cg_iterations=3),
    )
    result = solver([0.0], diagnostics=True)
    numpy.testing.assert_allclose(result.x, [1.0], atol=1e-8)
    assert any(item[0] == 1 for item in result.diagnostics.active_bounds)


def test_blocking_bound_consumes_an_iteration_without_moving() -> None:
    """Keep numerical state fixed during an active-set transition."""
    x = sympy.symbols("x")
    model = NonlinearProgram(x=(x,), f=(x - 2) ** 2, ub=(1,))
    solver = create_compiled_solver(model, SolverOptions(sqp_iterations=2, initial_trust_radius=1.0))
    result = solver([0.0], diagnostics=True)

    assert result.diagnostics.procedure[0] == "active-set-update"
    assert not result.diagnostics.accepted[0]
    numpy.testing.assert_array_equal(result.diagnostics.x[0], [0.0])
    assert result.diagnostics.trust_radius[0] == 1.0
    assert result.diagnostics.active_bounds[0][0] == 1
    assert result.diagnostics.accepted[1]
    numpy.testing.assert_allclose(result.x, [1.0])


def test_bound_is_not_released_before_its_face_is_stationary() -> None:
    """Finish the reduced solve before using multipliers to change faces."""
    x, y = sympy.symbols("x y")
    model = NonlinearProgram(
        x=(x, y),
        f=100 * (y - x**2) ** 2 + (1 - x) ** 2,
        lb=(0, 1.5),
    )
    result = create_compiled_solver(model)([1.224958, 1.5], diagnostics=True)

    numpy.testing.assert_allclose(result.x, [1.224370748736353, 1.5], atol=1e-10)
    transitions = [i for i, procedure in enumerate(result.diagnostics.procedure) if procedure == "active-set-update"]
    assert len(transitions) == 1
    assert result.diagnostics.active_bounds[transitions[0]][1] == -1


def test_initial_guess_is_projected_onto_box() -> None:
    """Project an infeasible initial guess before the first SQP iteration."""
    x = sympy.symbols("x")
    model = NonlinearProgram(x=(x,), f=(x - 0.5) ** 2, lb=(0,), ub=(1,))
    result = create_compiled_solver(model, SolverOptions(sqp_iterations=1))([5.0], diagnostics=True)
    assert 0.0 <= result.x[0] <= 1.0
    assert 0.0 <= result.diagnostics.x[0][0] <= 1.0


def test_steihaug_handles_negative_curvature_at_boundary() -> None:
    """Stop Steihaug CG at the trust boundary under negative curvature."""
    x, y = sympy.symbols("x y")
    model = NonlinearProgram(x=(x, y), f=-(x**2) + y**2)
    options = SolverOptions(sqp_iterations=1, cg_iterations=5, initial_trust_radius=0.25)
    result = create_compiled_solver(model, options)([0.1, 0.1], diagnostics=True)
    step = numpy.asarray(result.x) - numpy.array([0.1, 0.1])
    assert numpy.linalg.norm(step) <= 0.25 + 1e-12
    assert result.diagnostics.procedure[0] in {"byrd-omojukun", "byrd-omojukun-soc"}


def test_nonlinear_equality_with_second_order_correction() -> None:
    """Solve a nonlinear equality problem using second-order corrections."""
    x, y = sympy.symbols("x y")
    model = NonlinearProgram(
        x=(x, y),
        f=x**2 + y**2,
        g=(x**2 + y - 1,),
        lb=(0, 0),
        ub=(2, 2),
    )
    result = create_compiled_solver(
        model,
        SolverOptions(sqp_iterations=15, cg_iterations=8, initial_trust_radius=0.5),
    )([0.8, 0.4], diagnostics=True)
    numpy.testing.assert_allclose(result.x, [numpy.sqrt(0.5), 0.5], atol=2e-5)
    assert abs(result.x[0] ** 2 + result.x[1] - 1.0) < 1e-10
    assert "byrd-omojukun-soc" in result.diagnostics.procedure


def test_tied_bounds_do_not_overconstrain_equality_working_set():
    x, y = sympy.symbols('x y')
    model = NonlinearProgram(x=(x, y), f=(x-2)**2+(y-2)**2,
                             g=(y-x,), lb=(0, 0), ub=(1, 1))
    result = create_compiled_solver(model, SolverOptions(sqp_iterations=12))([0., 0.], diagnostics=True)
    numpy.testing.assert_allclose(result.x, [1., 1.], atol=1e-9)
    assert all(numpy.count_nonzero(active) <= 1 for active in result.diagnostics.active_bounds)
    assert all(numpy.all((numpy.asarray(point) >= 0) & (numpy.asarray(point) <= 1))
               for point in result.diagnostics.x)


def test_full_working_set_keeps_trials_box_feasible_on_infeasible_equalities():
    x, y = sympy.symbols('x y')
    model = NonlinearProgram(x=(x, y), f=(x-2)**2+(y-2)**2,
                             g=(x+y-3,), lb=(0, 0), ub=(1, 1))
    result = create_compiled_solver(model, SolverOptions(sqp_iterations=12))([.5, .5], diagnostics=True)
    assert result.diagnostics.violation[-1] >= 1.
    assert all(numpy.count_nonzero(active) <= 1 for active in result.diagnostics.active_bounds)
    assert all(numpy.all((numpy.asarray(point) >= 0) & (numpy.asarray(point) <= 1))
               for point in result.diagnostics.x)


def test_invalid_fixed_working_set_exposes_failure_state():
    x = sympy.symbols('x')
    model = NonlinearProgram(x=(x,), f=x**2, g=(x-1,), lb=(0,), ub=(0,))
    with pytest.raises(RuntimeError, match='invalid active set') as failed:
        create_compiled_solver(model)([0.])
    assert failed.value.solver_state == dict(status=3, equalities=1, x=[0.], active_bounds=[-1])


def test_dependent_tied_bounds_preserve_equality_rank_below_capacity():
    x, y, z = sympy.symbols('x y z')
    model = NonlinearProgram(x=(x, y, z), f=(x-2)**2+(y+2)**2+z**2,
                             g=(x+y,), lb=(-1, -1, -sympy.oo), ub=(1, 1, sympy.oo))
    result = create_compiled_solver(model, SolverOptions(sqp_iterations=8))([0., 0., 0.], diagnostics=True)
    numpy.testing.assert_allclose(result.x, [1., -1., 0.], atol=1e-8)
    # Two bounds fit the count budget, but fixing both x and y loses the equality's rank.
    assert all(numpy.count_nonzero(active[:2]) <= 1 for active in result.diagnostics.active_bounds)


def test_second_order_correction_stops_at_box_instead_of_being_discarded():
    x, y = sympy.symbols('x y')
    model = NonlinearProgram(x=(x, y), f=-x-y, g=(y-x**2,),
                             lb=(0, -sympy.oo), ub=(sympy.oo, sympy.Rational(351, 1000)))
    result = create_compiled_solver(model, SolverOptions(sqp_iterations=1, initial_trust_radius=numpy.sqrt(.02)))([.5, .25], diagnostics=True)
    numpy.testing.assert_allclose(result.diagnostics.x[0], [.599, .351], atol=1e-8)
    assert result.feasible and result.iteration == -1
    assert result.x == [.5, .25]
    assert result.diagnostics.procedure == ['byrd-omojukun-soc']
    assert result.diagnostics.violation[0] < .01


def test_projected_gradient_diagnostic_uses_iteration_start():
    """Measure constrained stationarity, rather than the nonzero raw gradient."""
    x, y = sympy.symbols('x y')
    solver = create_compiled_solver(
        NonlinearProgram(x=(x, y), f=x**2+2*y**2, g=(x+y-1,)),
        SolverOptions(sqp_iterations=8, cg_iterations=4))
    result = solver([.5, .5], diagnostics=True)
    values = result.diagnostics.projected_gradient_norm
    assert len(values) == 8
    assert values[0] == pytest.approx(numpy.sqrt(.5))
    assert values[-1] < 1e-7
    numpy.testing.assert_allclose(solver([.5, .5]), result.x)


def test_projected_gradient_diagnostic_at_active_bound():
    """A bound optimum has zero working-face gradient despite nonzero df/dx."""
    x = sympy.symbols('x')
    solver = create_compiled_solver(
        NonlinearProgram(x=(x,), f=(x-2)**2, lb=(0,), ub=(1,)),
        SolverOptions(sqp_iterations=8))
    result = solver([0.], diagnostics=True)
    assert result.diagnostics.projected_gradient_norm[0] == pytest.approx(4.)
    assert result.diagnostics.projected_gradient_norm[-1] == pytest.approx(0.)
    assert result.x == pytest.approx([1.])


def test_filter_requires_sufficient_model_reduction():
    """The full step reduces cost by only 0.5% of the predicted unit decrease."""
    x = sympy.Symbol("x")
    model = NonlinearProgram(x=(x,), f=-x + sympy.Rational(199, 200)*x**4)
    solver = create_compiled_solver(model, SolverOptions(sqp_iterations=2, initial_trust_radius=1.))
    result = solver([0.], diagnostics=True)
    assert result.diagnostics.accepted == [0, 1]
    assert result.diagnostics.trust_radius == pytest.approx([.5, .5])
    assert result.x == pytest.approx([.5])
    numpy.testing.assert_allclose(solver([0.]), result.x)


def test_small_interior_step_preserves_trust_radius():
    x = sympy.Symbol("x")
    model = NonlinearProgram(x=(x,), f=x**2)
    result = create_compiled_solver(model, SolverOptions(sqp_iterations=1, initial_trust_radius=1.))([.001], diagnostics=True)
    assert result.diagnostics.accepted[0]
    assert result.diagnostics.trust_radius == [1.]


def test_objective_step_does_not_permanently_block_repair():
    """A fixed bound activates normal-only repair after leaving the parabola."""
    x, y, z = sympy.symbols("x y z")
    model = NonlinearProgram(x=(x, y, z), f=-x+y/2+30*y**2+z**2, g=(y-x**2,),
                             lb=(-sympy.oo, -sympy.oo, 0), ub=(sympy.oo, sympy.oo, 0))
    solver = create_compiled_solver(model, SolverOptions(sqp_iterations=3, initial_trust_radius=1.))
    diag = solver([0., 0., 0.], diagnostics=True).diagnostics
    assert diag.trust_radius == pytest.approx([2., 2., 2.])
    assert diag.objective[0] < 0 < diag.objective[1]
    assert diag.violation[0] > diag.violation[1] > diag.violation[2]
    assert diag.violation[2] < .001


@pytest.mark.parametrize("options", [{"filter_switch": 0}, {"trust_accept": 0}, {"trust_good": 1},
                                     {"trust_accept": .5, "trust_good": .4}])
def test_invalid_filter_thresholds(options):
    with pytest.raises(ValueError):
        SolverOptions(**options)


def test_normal_gradient_is_not_scaled_to_a_tangential_boundary_step():
    """The equality fixes x, even with a large objective derivative in x."""
    x, y = sympy.symbols("x y")
    problem = NonlinearProgram(x=(x, y), f=1000*x+y**2, g=(x-1,))
    result = create_compiled_solver(problem, SolverOptions(sqp_iterations=1))([1., 0.], diagnostics=True)
    assert result.diagnostics.tangential_step_norm == [0.]
    assert result.x == pytest.approx([1., 0.])


def test_incumbent_survives_infeasible_last_step_without_rewriting_history():
    x, y = sympy.symbols("x y")
    problem = NonlinearProgram(x=(x, y), f=-x+y/2+30*y**2, g=(y-x**2,))
    options = SolverOptions(sqp_iterations=2, initial_trust_radius=.125, feasibility_tolerance=.01)
    solver = create_compiled_solver(problem, options)
    result = solver([0., 0.], diagnostics=True)
    history = result.diagnostics
    assert history.violation[0] < .01 < history.violation[1]
    assert history.objective[1] < history.objective[0] < 0
    assert result.feasible and result.iteration == 0
    assert result.x == history.x[0] == solver([0., 0.])
    assert result.objective == history.objective[0]
    assert result.violation == history.violation[0]
    assert history.x[1] != result.x


def test_lower_cost_incumbent_beats_feasible_terminal_point():
    x, y = sympy.symbols("x y")
    problem = NonlinearProgram(x=(x, y), f=-x+y/2+30*y**2, g=(y-x**2,))
    options = SolverOptions(sqp_iterations=3, initial_trust_radius=.125, feasibility_tolerance=.03)
    solver = create_compiled_solver(problem, options)
    result = solver([0., 0.], diagnostics=True)
    history = result.diagnostics
    assert len(history.x) == options.sqp_iterations
    assert history.violation[-1] < history.violation[1] < options.feasibility_tolerance
    assert history.objective[1] < history.objective[-1]
    assert result.feasible and result.iteration == 1
    assert result.x == history.x[1] == solver([0., 0.])
    assert result.objective == history.objective[1]
    assert result.violation == history.violation[1]


def test_projected_initial_incumbent_and_workspace_reset():
    x, y = sympy.symbols("x y")
    problem = NonlinearProgram(x=(x, y), f=-x+y/2+30*y**2, g=(y-x**2,), lb=(0, -sympy.oo))
    solver = create_compiled_solver(problem, SolverOptions(sqp_iterations=1, initial_trust_radius=.5))
    result = solver([-1., 0.], diagnostics=True)
    assert result.diagnostics.violation[-1] > .1
    assert result.feasible and result.iteration == -1
    assert result.objective == result.violation == 0.
    assert result.x == solver([-1., 0.]) == [0., 0.]
    failed = solver([0., 5.], diagnostics=True)
    assert not failed.feasible
    assert 0 < failed.violation < 5
    assert failed.x == failed.diagnostics.x[-1] == solver([0., 5.])


@pytest.mark.parametrize("value", [-1., numpy.nan, numpy.inf])
def test_invalid_feasibility_tolerance(value):
    with pytest.raises(ValueError, match="feasibility_tolerance"):
        SolverOptions(feasibility_tolerance=value)


@pytest.mark.parametrize("extra", [False, True])
def test_blocked_repair_releases_reached_bound_without_moving(extra):
    """Recover from both full and rank-dependent faces at a zero blocker."""
    x, y, z = sympy.symbols("x y z")
    model = NonlinearProgram(x=(x, y, z) if extra else (x, y), f=10*x,
                             g=(x+y-1,), lb=(0, -2, -2) if extra else (0, -2),
                             ub=(2, 0, 2) if extra else (2, 0))
    options = SolverOptions(sqp_iterations=4, initial_trust_radius=2.)
    result = create_compiled_solver(model, options)([0.] * model.dimension, diagnostics=True)
    trace = result.diagnostics
    assert trace.transition_reason == ["activate", "blocked-release", "activate", "none"]
    assert trace.blocking_variable[:3] == [0, 1, 1]
    assert trace.blocking_fraction[:3] == [0., 0., 0.]
    assert trace.trust_radius[:3] == [2.] * 3
    assert trace.procedure[:3] == ["active-set-update"] * 3
    assert not any(trace.active_bounds[1])
    numpy.testing.assert_array_equal(trace.x[:3], numpy.zeros((3, model.dimension)))
    numpy.testing.assert_allclose(result.x[:2], [1., 0.], atol=1e-8)
    assert result.feasible


def test_blocked_repair_without_adverse_multiplier_keeps_rejection_fallback():
    """An impossible repair must not release a correctly signed bound."""
    x, y = sympy.symbols("x y")
    model = NonlinearProgram(x=(x, y), f=x+y, g=(x+y-1,), ub=(0, 0))
    options = SolverOptions(sqp_iterations=2, initial_trust_radius=2.)
    trace = create_compiled_solver(model, options)([0., 0.], diagnostics=True).diagnostics
    assert trace.procedure == ["active-set-update", "rejected"]
    assert trace.blocking_fraction[1] == 0.
    assert trace.trust_radius[1] < trace.trust_radius[0]
    assert trace.active_bounds[1] == trace.active_bounds[0]


def test_native_warm_start_is_local_and_rechecks_contacts():
    x, limit = sympy.symbols("x limit")
    model = NonlinearProgram(x=(x,), f=(x-3)**2, ub=(limit,), parameters=(limit,))
    options = SolverOptions(sqp_iterations=5, initial_trust_radius=2.)
    solver = create_compiled_solver(model, options)
    other = create_compiled_solver(model, options)
    solver([0.], [1.])
    assert other([1.], [1.], diagnostics=True).diagnostics.transition_reason[0] == "activate"
    for _ in range(2):
        result = solver([1.], [1.], diagnostics=True)
        trace = result.diagnostics
        assert trace.transition_reason[0] == "warm-start"
        assert trace.active_bounds[0] == [1]
        assert trace.x[0] == [1.]
        assert trace.trust_radius[0] == 2.
        assert result.iteration == -1
    moved = solver([1.], [2.], diagnostics=True)
    assert moved.diagnostics.transition_reason[0] == "activate"
    assert moved.x == [2.]


def test_warm_start_rechecks_rank_after_jacobian_change():
    x, y, p = sympy.symbols("x y p")
    model = NonlinearProgram(x=(x, y), f=(x-2)**2+(y-1)**2,
                             g=(p*(x-1)+(1-p)*y,), ub=(1, 2), parameters=(p,))
    solver = create_compiled_solver(model, SolverOptions(sqp_iterations=6, initial_trust_radius=2.))
    solver([0., 0.], [0.])
    assert solver([1., 0.], [0.], diagnostics=True).diagnostics.transition_reason[0] == "warm-start"
    result = solver([1., 0.], [1.], diagnostics=True)
    assert result.diagnostics.transition_reason[0] != "warm-start"
    numpy.testing.assert_allclose(result.x, [1., 1.], atol=1e-8)

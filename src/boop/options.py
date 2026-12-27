"""Solver configuration."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SolverOptions:
    """Configure generation and execution of a Boop solver.

    Parameters
    ----------
    sqp_iterations
        Fixed number of outer SQP iterations.
    cg_iterations
        Maximum number of Steihaug CG iterations per tangential step.
    initial_trust_radius
        Trust-region radius used for the first SQP iteration.
    trust_expand
        Radius growth factor for well-predicted steps near the trust boundary.
    trust_shrink
        Factor applied to the trust radius after rejection.
    equality_regularization
        Diagonal regularization added to the equality Gram matrix.
    tangential_damping
        Objective-Hessian damping used by the tangential subproblem.
    curvature_floor
        Relative curvature threshold used to detect negative or negligible
        curvature in Steihaug CG.
    factorization_tolerance
        Smallest acceptable diagonal pivot in the LDL factorization.
    filter_beta
        Fractional constraint-violation improvement required by the filter.
    filter_gamma
        Constraint-violation margin used by the filter objective test.
    filter_switch
        Objective-step threshold relative to squared equality violation.
    trust_accept
        Minimum actual to predicted reduction ratio for objective steps.
    trust_good
        Ratio required for radius expansion near the trust boundary.
    bound_tolerance
        Numerical tolerance for bound activity, blocking, and fixed-bound
        detection.
    active_set_stationarity_tolerance
        Relative face-stationarity tolerance required before an active bound
        may be released based on its multiplier.
    feasibility_tolerance
        Maximum equality violation for a returned feasible solution.
    restoration_tolerance
        Equality residual above which iterations on an active working face
        repair feasibility without an objective-driven tangential step.
    active_set_feasibility_tolerance
        Equality residual limit before objective multipliers may release a
        bound; all working bounds must also have been reached. Restoration
        instead uses normal-step multipliers at reached bounds.
    active_set_independence_tolerance
        Minimum squared norm of a new bound normal projected into the current
        tangent space, after excluding simultaneously added bounds.
    """

    sqp_iterations: int = 10
    cg_iterations: int = 10
    initial_trust_radius: float = 0.5
    trust_expand: float = 2.0
    trust_shrink: float = 0.5
    equality_regularization: float = 1e-10
    tangential_damping: float = 1e-10
    curvature_floor: float = 1e-12
    factorization_tolerance: float = 1e-14
    filter_beta: float = 1e-2
    filter_gamma: float = 1e-5
    filter_switch: float = 1e-4
    trust_accept: float = 0.01
    trust_good: float = 0.9
    bound_tolerance: float = 1e-10
    active_set_stationarity_tolerance: float = 1e-8
    feasibility_tolerance: float = 1e-8
    restoration_tolerance: float = 1e-3
    active_set_feasibility_tolerance: float = 1e-6
    active_set_independence_tolerance: float = 1e-8

    def __post_init__(self) -> None:
        if self.sqp_iterations <= 0 or self.cg_iterations <= 0:
            message = "iteration counts must be positive"
            raise ValueError(message)

        if self.initial_trust_radius <= 0.0:
            message = "initial_trust_radius must be positive"
            raise ValueError(message)

        if not 0 <= self.feasibility_tolerance < float("inf"):
            raise ValueError("feasibility_tolerance must be finite and nonnegative")
        if not 0.0 < self.trust_accept < self.trust_good < 1.0:
            raise ValueError("require 0 < trust_accept < trust_good < 1")
        if not 0.0 < self.filter_switch < float("inf"):
            raise ValueError("filter_switch must be finite and positive")

        if self.trust_expand <= 1.0:
            message = "trust_expand must be greater than one"
            raise ValueError(message)

        if not 0.0 < self.trust_shrink < 1.0:
            message = "trust_shrink must lie between zero and one"
            raise ValueError(message)

        if (
            min(
                self.equality_regularization,
                self.tangential_damping,
                self.curvature_floor,
                self.factorization_tolerance,
                self.filter_beta,
                self.filter_gamma,
                self.bound_tolerance,
                self.active_set_stationarity_tolerance,
                self.restoration_tolerance,
                self.active_set_feasibility_tolerance,
                self.active_set_independence_tolerance,
            )
            < 0.0
        ):
            message = "regularization and tolerance options must be nonnegative"
            raise ValueError(message)

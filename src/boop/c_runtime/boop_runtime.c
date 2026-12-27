#include "boop_runtime.h"

#if BOOP_LUT_COUNT
BoopStatus boop_prepare_luts(BoopWorkspace *workspace, const BoopLutInput *luts);
#endif

#include <float.h>
#include <math.h>
#include <stdbool.h>

typedef struct {
  double normal[BOOP_N];
  double tangent[BOOP_N];
  double compound[BOOP_N];
  double correction[BOOP_N];
  double blocking_fraction;
  int blocking_variable;
  const char *transition_reason;
  int cg_iterations;
  int cg_stop;
  double cg_initial;
  double cg_final;
  double cg_curvature;
  double cg_rayleigh;
} BoopStep;

static void record(BoopDiagnostics *diag, int k, const BoopWorkspace *work,
                   const BoopModel *model, const BoopStep *step, int procedure,
                   int accepted, double trust);

static double dot(int n, const double *a, const double *b) {
  double value = 0.0;
  for (int i = 0; i < n; ++i)
    value += a[i] * b[i];
  return value;
}

static double norm(int n, const double *a) { return sqrt(dot(n, a, a)); }

static void zero_vector(double *values) {
  for (int i = 0; i < BOOP_N; ++i)
    values[i] = 0.0;
}

static void copy_vector(double *destination, const double *source) {
  for (int i = 0; i < BOOP_N; ++i)
    destination[i] = source[i];
}

static void initialize_step(BoopStep *step) {
  zero_vector(step->normal);
  zero_vector(step->tangent);
  zero_vector(step->compound);
  zero_vector(step->correction);
  step->blocking_fraction = 1.0;
  step->blocking_variable = -1;
  step->transition_reason = "none";
  step->cg_iterations = 0;
  step->cg_stop = BOOP_CG_ZERO_RADIUS;
  step->cg_initial = 0.0;
  step->cg_final = 0.0;
  step->cg_curvature = NAN;
  step->cg_rayleigh = NAN;
}

static double violation(const BoopModel *model) {
  double value = 0.0;
  for (int i = 0; i < BOOP_M; ++i)
    value = fmax(value, fabs(model->equalities[i]));
  return value;
}

static void project(const BoopWorkspace *work, const BoopModel *model,
                    const double *vector, double *projected) {
  double rhs[BOOP_STORAGE(BOOP_M)] = {0.0};
  double dual[BOOP_STORAGE(BOOP_M)] = {0.0};
  for (int i = 0; i < BOOP_N; ++i)
    projected[i] = work->free_variables[i] ? vector[i] : 0.0;
  for (int row = 0; row < BOOP_M; ++row)
    for (int col = 0; col < BOOP_N; ++col)
      if (work->free_variables[col])
        rhs[row] += model->jacobian[row * BOOP_N + col] * vector[col];
  if (BOOP_M > 0)
    boop_ldl_solve(work->ldl_lower, work->ldl_diagonal, rhs, dual);
  for (int col = 0; col < BOOP_N; ++col)
    if (work->free_variables[col])
      for (int row = 0; row < BOOP_M; ++row)
        projected[col] -= model->jacobian[row * BOOP_N + col] * dual[row];
}

static double boundary_distance(const double *point, const double *direction,
                                double radius) {
  double a = dot(BOOP_N, direction, direction);
  if (a == 0.0)
    return 0.0;
  double b = dot(BOOP_N, point, direction);
  double discriminant =
      fmax(0.0, b * b + a * (radius * radius - dot(BOOP_N, point, point)));
  return fmax(0.0, (-b + sqrt(discriminant)) / a);
}

static void steihaug(const BoopWorkspace *work, const BoopModel *model,
                     const double *gradient, double radius, BoopStep *step) {
  double residual[BOOP_N], direction[BOOP_N], action[BOOP_N], trial[BOOP_N];
  zero_vector(step->tangent);
  step->cg_iterations = 0;
  step->cg_curvature = NAN;
  step->cg_rayleigh = NAN;
  if (radius <= DBL_EPSILON) {
    step->cg_stop = BOOP_CG_ZERO_RADIUS;
    step->cg_initial = step->cg_final = 0.0;
    return;
  }
  project(work, model, gradient, residual);
  /* A regularized projection can leave a tiny normal component. Refine
     near cancellation before CG scales this error to the trust boundary. */
  if (BOOP_M && norm(BOOP_N, residual) < sqrt(DBL_EPSILON) * norm(BOOP_N, gradient)) {
    project(work, model, residual, trial);
    copy_vector(residual, trial);
  }
  for (int i = 0; i < BOOP_N; ++i)
    residual[i] = direction[i] = -residual[i];
  double residual_sq = dot(BOOP_N, residual, residual);
  step->cg_initial = sqrt(residual_sq);
  if (residual_sq <= DBL_EPSILON) {
    step->cg_stop = BOOP_CG_ZERO_RESIDUAL;
    step->cg_final = step->cg_initial;
    return;
  }
  double hessian_norm_sq = 0.0;
  for (int i = 0; i < BOOP_N * BOOP_N; ++i)
    hessian_norm_sq += model->hessian[i] * model->hessian[i];
  double damping = BOOP_TANGENTIAL_DAMPING * sqrt(hessian_norm_sq);
  for (int iteration = 1; iteration <= BOOP_CG_ITERATIONS; ++iteration) {
    for (int row = 0; row < BOOP_N; ++row) {
      action[row] = damping * direction[row];
      for (int col = 0; col < BOOP_N; ++col)
        action[row] += model->hessian[row * BOOP_N + col] * direction[col];
    }
    project(work, model, action, trial);
    copy_vector(action, trial);
    double curvature = dot(BOOP_N, direction, action);
    double direction_sq = dot(BOOP_N, direction, direction);
    step->cg_iterations = iteration;
    step->cg_curvature = curvature;
    step->cg_rayleigh = curvature / direction_sq;
    if (curvature <= BOOP_CURVATURE_FLOOR * direction_sq) {
      double tau = boundary_distance(step->tangent, direction, radius);
      for (int i = 0; i < BOOP_N; ++i)
        step->tangent[i] += tau * direction[i];
      step->cg_stop = BOOP_CG_NEGATIVE_CURVATURE;
      step->cg_final = sqrt(residual_sq);
      return;
    }
    double alpha = residual_sq / curvature;
    for (int i = 0; i < BOOP_N; ++i)
      trial[i] = step->tangent[i] + alpha * direction[i];
    if (dot(BOOP_N, trial, trial) >= radius * radius) {
      double tau = boundary_distance(step->tangent, direction, radius);
      for (int i = 0; i < BOOP_N; ++i)
        step->tangent[i] += tau * direction[i];
      step->cg_stop = BOOP_CG_TRUST_BOUNDARY;
      step->cg_final = sqrt(residual_sq);
      return;
    }
    copy_vector(step->tangent, trial);
    for (int i = 0; i < BOOP_N; ++i)
      trial[i] = residual[i] - alpha * action[i];
    project(work, model, trial, action);
    double new_sq = dot(BOOP_N, action, action);
    if (new_sq <= DBL_EPSILON) {
      step->cg_stop = BOOP_CG_CONVERGED;
      step->cg_final = sqrt(new_sq);
      return;
    }
    for (int i = 0; i < BOOP_N; ++i)
      direction[i] = action[i] + (new_sq / residual_sq) * direction[i];
    copy_vector(residual, action);
    residual_sq = new_sq;
  }
  step->cg_stop = BOOP_CG_ITERATION_LIMIT;
  step->cg_final = sqrt(residual_sq);
}

typedef enum { REJECT, FEASIBILITY, OBJECTIVE, EXPAND } TrialDecision;

static bool improves(double f, double theta, double reference_f, double reference_theta) {
  return f + BOOP_FILTER_GAMMA * theta <= reference_f ||
         (reference_theta > BOOP_BOUND_TOLERANCE &&
          theta <= (1.0 - BOOP_FILTER_BETA) * reference_theta);
}

/* Both the corrected and ordinary trial face the same immutable filter.
   Evaluate the model on the actual displacement, including any correction. */
static TrialDecision assess_trial(const BoopWorkspace *work, int entries,
                                  const BoopModel *current, const BoopModel *trial,
                                  const double *step, double trust) {
  double length = norm(BOOP_N, step);
  double theta = violation(trial), initial = violation(current);
  if (length <= DBL_EPSILON ||
      !improves(trial->objective, theta, current->objective, initial))
    return REJECT;
  for (int i = 0; i < entries; ++i)
    if (!improves(trial->objective, theta, work->filter_objective[i],
                  work->filter_violation[i]))
      return REJECT;

  double predicted = -dot(BOOP_N, current->gradient, step);
  for (int i = 0; i < BOOP_N; ++i)
    predicted -= 0.5 * step[i] * dot(BOOP_N, current->hessian + i * BOOP_N, step);
  if (!isfinite(predicted))
    return REJECT;
  if (predicted <= 0.0 || predicted < BOOP_FILTER_SWITCH * initial * initial)
    return FEASIBILITY;

  double actual = current->objective - trial->objective;
  if (actual < BOOP_TRUST_ACCEPT * predicted)
    return REJECT;
  if (actual >= BOOP_TRUST_GOOD * predicted && length >= 0.9 * trust)
    return EXPAND;
  return OBJECTIVE;
}

/* Insert the point we left on an h-step, removing dominated entries. */
static int augment_filter(BoopWorkspace *work, int entries, const BoopModel *current) {
  double theta = violation(current);
  int kept = 0;
  for (int i = 0; i < entries; ++i) {
    if (current->objective <= work->filter_objective[i] &&
        theta <= work->filter_violation[i])
      continue;
    work->filter_objective[kept] = work->filter_objective[i];
    work->filter_violation[kept++] = work->filter_violation[i];
  }
  work->filter_objective[kept] = current->objective;
  work->filter_violation[kept] = theta;
  return kept + 1;
}

/* Remaining solver routines are intentionally ordinary loops: generated code
   supplies only the NLP evaluator and sparse equality factorization. */

static BoopStatus linearize(BoopWorkspace *work, const BoopModel *model) {
  int active_count = 0;
  for (int i = 0; i < BOOP_N; ++i) {
    work->free_variables[i] = work->active[i] == 0;
    active_count += work->active[i] != 0;
  }
  if (BOOP_M + active_count > BOOP_N)
    return BOOP_INVALID_ACTIVE_SET;
  boop_assemble_gram(model, work->free_variables, work->gram);
  return boop_ldl_factor(work->gram, work->ldl_lower, work->ldl_diagonal);
}

static void normal_step(const BoopWorkspace *work, const BoopModel *model,
                        const double *x, double *normal, double *multipliers) {
  double rhs[BOOP_STORAGE(BOOP_M)] = {0.0}, dual[BOOP_STORAGE(BOOP_M)] = {0.0};
  zero_vector(normal);
  for (int i = 0; i < BOOP_N; ++i) {
    if (work->active[i] < 0)
      normal[i] = model->lower[i] - x[i];
    if (work->active[i] > 0)
      normal[i] = model->upper[i] - x[i];
  }
  for (int row = 0; row < BOOP_M; ++row) {
    rhs[row] = -model->equalities[row];
    for (int col = 0; col < BOOP_N; ++col)
      if (!work->free_variables[col])
        rhs[row] -= model->jacobian[row * BOOP_N + col] * normal[col];
  }
  if (BOOP_M > 0)
    boop_ldl_solve(work->ldl_lower, work->ldl_diagonal, rhs, dual);
  for (int col = 0; col < BOOP_N; ++col)
    if (work->free_variables[col])
      for (int row = 0; row < BOOP_M; ++row)
        normal[col] += model->jacobian[row * BOOP_N + col] * dual[row];
  for (int col = 0; col < BOOP_N; ++col) {
    double stationarity = normal[col];
    for (int row = 0; row < BOOP_M; ++row)
      stationarity -= model->jacobian[row * BOOP_N + col] * dual[row];
    multipliers[col] = work->active[col] < 0 ? stationarity : -stationarity;
  }
}

static bool restoring_working_face(const BoopWorkspace *work, const BoopModel *model) {
  if (violation(model) <= BOOP_RESTORATION_TOLERANCE)
    return false;
  for (int i = 0; i < BOOP_N; ++i)
    if (work->active[i])
      return true;
  return false;
}

static int removable_bound(const BoopWorkspace *work, const BoopModel *model,
                           const double *restoration_multipliers, bool repair_fits) {
  bool restoring = restoring_working_face(work, model);
  if (restoring && repair_fits)
    return -1;
  double projected[BOOP_N], rhs[BOOP_STORAGE(BOOP_M)] = {0.0},
                            equality[BOOP_STORAGE(BOOP_M)] = {0.0};
  if (!restoring) {
    if (violation(model) > BOOP_ACTIVE_SET_FEASIBILITY_TOLERANCE)
      return -1;
    /* Objective multipliers require a reached, stationary feasible face. */
    for (int i = 0; i < BOOP_N; ++i)
      if (work->active[i]) {
        double bound = work->active[i] < 0 ? model->lower[i] : model->upper[i];
        if (fabs(work->x[i] - bound) > BOOP_BOUND_TOLERANCE)
          return -1;
      }
    project(work, model, model->gradient, projected);
    if (norm(BOOP_N, projected) > BOOP_ACTIVE_SET_STATIONARITY_TOLERANCE *
                                      fmax(1.0, norm(BOOP_N, model->gradient)))
      return -1;
    for (int row = 0; row < BOOP_M; ++row)
      for (int col = 0; col < BOOP_N; ++col)
        if (work->free_variables[col])
          rhs[row] -= model->jacobian[row * BOOP_N + col] * model->gradient[col];
    if (BOOP_M > 0)
      boop_ldl_solve(work->ldl_lower, work->ldl_diagonal, rhs, equality);
  }
  int worst = -1;
  double worst_multiplier = -BOOP_ACTIVE_SET_STATIONARITY_TOLERANCE;
  for (int col = 0; col < BOOP_N; ++col)
    if (work->active[col] && !work->fixed[col]) {
      double bound = work->active[col] < 0 ? model->lower[col] : model->upper[col];
      if (fabs(work->x[col] - bound) > BOOP_BOUND_TOLERANCE)
        continue;
      double multiplier = restoration_multipliers[col];
      if (!restoring) {
        double stationarity = model->gradient[col];
        for (int row = 0; row < BOOP_M; ++row)
          stationarity += model->jacobian[row * BOOP_N + col] * equality[row];
        multiplier = work->active[col] < 0 ? stationarity : -stationarity;
      }
      if (multiplier < worst_multiplier) {
        worst_multiplier = multiplier;
        worst = col;
      }
    }
  return worst;
}

#if BOOP_NONLINEAR_EQUALITIES
static void correction_step(const BoopWorkspace *work, const BoopModel *model,
                            const BoopModel *bo, const double *bo_x,
                            double radius, double *correction) {
  double rhs[BOOP_STORAGE(BOOP_M)] = {0.0}, dual[BOOP_STORAGE(BOOP_M)] = {0.0};
  zero_vector(correction);
  for (int i = 0; i < BOOP_N; ++i) {
    if (work->active[i] < 0)
      correction[i] = model->lower[i] - bo_x[i];
    if (work->active[i] > 0)
      correction[i] = model->upper[i] - bo_x[i];
  }
  for (int row = 0; row < BOOP_M; ++row) {
    rhs[row] = -bo->equalities[row];
    for (int col = 0; col < BOOP_N; ++col)
      if (!work->free_variables[col])
        rhs[row] -= model->jacobian[row * BOOP_N + col] * correction[col];
  }
  if (BOOP_M > 0)
    boop_ldl_solve(work->ldl_lower, work->ldl_diagonal, rhs, dual);
  for (int col = 0; col < BOOP_N; ++col)
    if (work->free_variables[col])
      for (int row = 0; row < BOOP_M; ++row)
        correction[col] += model->jacobian[row * BOOP_N + col] * dual[row];
  double length = norm(BOOP_N, correction);
  if (length > radius)
    for (int i = 0; i < BOOP_N; ++i)
      correction[i] *= radius / length;
}

static double box_step_fraction(const double *x, const double *step,
                                const BoopModel *model) {
  double fraction = 1.0;
  for (int i = 0; i < BOOP_N; ++i) {
    if (step[i] > BOOP_BOUND_TOLERANCE && isfinite(model->upper[i]))
      fraction = fmin(fraction, (model->upper[i] - x[i]) / step[i]);
    if (step[i] < -BOOP_BOUND_TOLERANCE && isfinite(model->lower[i]))
      fraction = fmin(fraction, (model->lower[i] - x[i]) / step[i]);
  }
  return fmax(0.0, fraction);
}

static bool box_feasible(const double *x, const BoopModel *model) {
  for (int i = 0; i < BOOP_N; ++i)
    if (x[i] < model->lower[i] - BOOP_BOUND_TOLERANCE ||
        x[i] > model->upper[i] + BOOP_BOUND_TOLERANCE)
      return false;
  return true;
}
#endif

static bool reached_bound(const BoopModel *model, const double *x, int i,
                          signed char side) {
  double bound = side < 0 ? model->lower[i] : model->upper[i];
  return side && fabs(x[i] - bound) <= BOOP_BOUND_TOLERANCE;
}

/* Warm starts and tied blockers share one rank test on the current factors. */
static int activate_bounds(BoopWorkspace *work, const BoopModel *model,
                           const signed char *candidates) {
  int remaining = BOOP_N - BOOP_M;
  for (int i = 0; i < BOOP_N; ++i)
    remaining -= work->active[i] != 0;
  int changed = 0;
  double axes[BOOP_N][BOOP_N];
  for (int i = 0; i < BOOP_N && changed < remaining; ++i) {
    if (!candidates[i] || work->active[i])
      continue;
    double normal[BOOP_N] = {0.0}, direction[BOOP_N];
    normal[i] = 1.0;
    project(work, model, normal, direction);
    for (int j = 0; j < changed; ++j) {
      double component = dot(BOOP_N, direction, axes[j]);
      for (int k = 0; k < BOOP_N; ++k)
        direction[k] -= component * axes[j][k];
    }
    double squared = dot(BOOP_N, direction, direction);
    if (squared <= BOOP_ACTIVE_SET_INDEPENDENCE_TOLERANCE)
      continue;
    for (int k = 0; k < BOOP_N; ++k)
      axes[changed][k] = direction[k] / sqrt(squared);
    work->active[i] = candidates[i];
    ++changed;
  }
  return changed;
}

static int blocking_bound(const double *x, const double *step,
                          const BoopModel *model, BoopWorkspace *work,
                          BoopStep *trial) {
  signed char *active = work->active;
  double first = INFINITY;
  double fractions[BOOP_N];
  for (int i = 0; i < BOOP_N; ++i) {
    fractions[i] = INFINITY;
    if (active[i])
      continue;
    if (step[i] > BOOP_BOUND_TOLERANCE && isfinite(model->upper[i]))
      fractions[i] = (model->upper[i] - x[i]) / step[i];
    if (step[i] < -BOOP_BOUND_TOLERANCE && isfinite(model->lower[i]))
      fractions[i] = (model->lower[i] - x[i]) / step[i];
    if (fractions[i] < first) {
      first = fractions[i];
      trial->blocking_variable = i;
    }
  }
  if (!isfinite(first) || first > 1.0 + BOOP_BOUND_TOLERANCE) {
    trial->blocking_variable = -1;
    return 0;
  }
  trial->blocking_fraction = fmax(0.0, fmin(1.0, first));
  signed char candidates[BOOP_N] = {0};
  for (int i = 0; i < BOOP_N; ++i)
    if (fabs(fractions[i] - first) <= BOOP_BOUND_TOLERANCE * fmax(1.0, fabs(first)))
      candidates[i] = step[i] < 0.0 ? -1 : 1;
  int changed = activate_bounds(work, model, candidates);
  /* A full working set cannot accept another bound. Keep the trial inside
     the box instead of overconstraining the next equality factorization. */
  if (changed)
    trial->transition_reason = "activate";
  return changed;
}

static void record(BoopDiagnostics *diag, int k, const BoopWorkspace *work,
                   const BoopModel *model, const BoopStep *step, int procedure,
                   int accepted, double trust) {
  if (!diag)
    return;
  diag->blocking_fraction[k] = step->blocking_fraction;
  diag->blocking_variable[k] = step->blocking_variable;
  diag->transition_reason[k] = step->transition_reason;
  diag->procedure[k] = procedure;
  diag->accepted[k] = accepted;
  diag->objective[k] = model->objective;
  diag->violation[k] = violation(model);
  diag->trust_radius[k] = trust;
  copy_vector(diag->x[k], work->x);
  for (int i = 0; i < BOOP_N; ++i)
    diag->active_bounds[k][i] = work->active[i];
  diag->normal_step_norm[k] = norm(BOOP_N, step->normal);
  diag->tangential_step_norm[k] = norm(BOOP_N, step->tangent);
  diag->correction_step_norm[k] = norm(BOOP_N, step->correction);
  diag->cg_iterations[k] = step->cg_iterations;
  diag->cg_stop_reason[k] = step->cg_stop;
  diag->cg_initial_residual[k] = step->cg_initial;
  diag->cg_final_residual[k] = step->cg_final;
  diag->cg_final_curvature[k] = step->cg_curvature;
  diag->cg_final_rayleigh[k] = step->cg_rayleigh;
}

static BoopSolutionInfo solution_info(const BoopModel *model, int iteration) {
  double theta = violation(model);
  return (BoopSolutionInfo){model->objective, theta, theta <= BOOP_FEASIBILITY_TOLERANCE, iteration};
}

static bool better_incumbent(BoopSolutionInfo trial, BoopSolutionInfo best) {
  if (trial.feasible != best.feasible)
    return trial.feasible;
  if (!trial.feasible && trial.violation != best.violation)
    return trial.violation < best.violation;
  return trial.objective < best.objective ||
         (trial.objective == best.objective && trial.violation < best.violation);
}

BoopStatus boop_solve(BoopWorkspace *work, const double *initial,
                      const double *parameters, const BoopLutInput *luts, double *solution,
                      BoopDiagnostics *diag) {
#if BOOP_LUT_COUNT
  BoopStatus preparation = boop_prepare_luts(work, luts);
  if (preparation) return preparation;
#else
  (void)luts;
#endif
  BoopModel current, bo;
#if BOOP_NONLINEAR_EQUALITIES
  BoopModel soc;
#endif
  signed char incumbent_bounds[BOOP_N] = {0};
  bool repair_after_release = false;
  int filter_entries = 0;
  double trust = BOOP_INITIAL_TRUST_RADIUS;
  for (int i = 0; i < BOOP_N; ++i) {
    work->active[i] = 0;
    work->fixed[i] = 0;
  }
  BoopStatus status = boop_evaluate(initial, parameters, work, &current);
  if (status)
    return status;
  for (int i = 0; i < BOOP_N; ++i) {
    work->x[i] = fmin(fmax(initial[i], current.lower[i]), current.upper[i]);
    work->fixed[i] =
        isfinite(current.lower[i]) && isfinite(current.upper[i]) &&
        fabs(current.upper[i] - current.lower[i]) <= BOOP_BOUND_TOLERANCE;
    if (work->fixed[i])
      work->active[i] = -1;
  }
  status = boop_evaluate(work->x, parameters, work, &current);
  if (status)
    return status;
  /* The output buffer holds the incumbent independently of the SQP path. */
  work->result = solution_info(&current, -1);
  copy_vector(solution, work->x);
  for (int iteration = 0; iteration < BOOP_SQP_ITERATIONS; ++iteration) {
    BoopStep step;
    initialize_step(&step);
    status = boop_evaluate(work->x, parameters, work, &current);
    if (status)
      return status;
    status = linearize(work, &current);
    if (status)
      return status;
    if (diag) {
      /* Starting-point stationarity on the current working face, not full KKT. */
      double projected[BOOP_N];
      project(work, &current, current.gradient, projected);
      diag->projected_gradient_norm[iteration] = norm(BOOP_N, projected);
    }
    if (iteration == 0 && BOOP_SQP_ITERATIONS > 1) {
      signed char candidates[BOOP_N] = {0};
      for (int i = 0; i < BOOP_N; ++i)
        if (reached_bound(&current, work->x, i, work->warm_bounds[i]))
          candidates[i] = work->warm_bounds[i];
      if (activate_bounds(work, &current, candidates)) {
        for (int i = 0; i < BOOP_N; ++i)
          incumbent_bounds[i] = work->active[i];
        step.transition_reason = "warm-start";
        record(diag, iteration, work, &current, &step, BOOP_ACTIVE_SET_UPDATE, 0,
               trust);
        continue;
      }
    }
    double restoration_multipliers[BOOP_N];
    normal_step(work, &current, work->x, step.normal, restoration_multipliers);
    double normal_length = norm(BOOP_N, step.normal);
    /* Keep a face whose normal repair fits; releasing it can cause cycling. */
    int removable = removable_bound(work, &current, restoration_multipliers,
                                    normal_length <= trust);
    if (removable >= 0) {
      step.transition_reason = restoring_working_face(work, &current)
                                   ? "restoration-release" : "objective-release";
      work->active[removable] = 0;
      record(diag, iteration, work, &current, &step, BOOP_ACTIVE_SET_UPDATE, 0,
             trust);
      continue;
    }
    /* Walk normally first, then use the remaining radius tangentially. */
    if (normal_length > trust) {
      for (int i = 0; i < BOOP_N; ++i)
        step.normal[i] *= trust / normal_length;
      normal_length = trust;
    }
    double gradient_at_normal[BOOP_N];
    for (int row = 0; row < BOOP_N; ++row) {
      gradient_at_normal[row] = current.gradient[row];
      for (int col = 0; col < BOOP_N; ++col)
        gradient_at_normal[row] +=
            current.hessian[row * BOOP_N + col] * step.normal[col];
    }
    double tangent_radius = sqrt(fmax(0.0, trust * trust - normal_length * normal_length));
    if (repair_after_release || restoring_working_face(work, &current))
      tangent_radius = 0.0;
    steihaug(work, &current, gradient_at_normal, tangent_radius, &step);
    for (int i = 0; i < BOOP_N; ++i)
      step.compound[i] = step.normal[i] + step.tangent[i];
    if (blocking_bound(work->x, step.compound, &current, work, &step)) {
      if (iteration == 0)
        for (int i = 0; i < BOOP_N; ++i)
          incumbent_bounds[i] = work->active[i];
      record(diag, iteration, work, &current, &step, BOOP_ACTIVE_SET_UPDATE, 0,
             trust);
      continue;
    }
    double fraction_limit = step.blocking_fraction;
    /* A repair can fit the radius but be blocked by a dependent bound.
       Reuse its duals and defer movement to the next factorization. */
    if (fraction_limit <= BOOP_BOUND_TOLERANCE &&
        restoring_working_face(work, &current)) {
      removable = removable_bound(work, &current, restoration_multipliers, false);
      if (removable >= 0) {
        work->active[removable] = 0;
        step.transition_reason = "blocked-release";
        /* Even on an empty face, avoid reactivating the bound via the tangent. */
        repair_after_release = true;
        record(diag, iteration, work, &current, &step, BOOP_ACTIVE_SET_UPDATE, 0,
               trust);
        continue;
      }
    }
    repair_after_release = false;
    for (int i = 0; i < BOOP_N; ++i) {
      step.normal[i] *= fraction_limit;
      step.tangent[i] *= fraction_limit;
      step.compound[i] *= fraction_limit;
    }
    /* Evaluate the fixed-cost SOC trial before the uncorrected BO trial. */
    double bo_x[BOOP_N];
#if BOOP_NONLINEAR_EQUALITIES
    double soc_x[BOOP_N];
#endif
    for (int i = 0; i < BOOP_N; ++i)
      bo_x[i] = work->x[i] + step.compound[i];
    status = boop_evaluate(bo_x, parameters, work, &bo);
    if (status)
      return status;
    TrialDecision decision = REJECT;
    int procedure = BOOP_REJECTED;
    const BoopModel *chosen = &current;
    const double *chosen_x = work->x;
#if BOOP_NONLINEAR_EQUALITIES
    double chosen_step[BOOP_N];
    correction_step(work, &current, &bo, bo_x, trust, step.correction);
    double correction_fraction = box_step_fraction(bo_x, step.correction, &current);
    for (int i = 0; i < BOOP_N; ++i) {
      step.correction[i] *= correction_fraction;
      soc_x[i] = bo_x[i] + step.correction[i];
    }
    status = boop_evaluate(soc_x, parameters, work, &soc);
    if (status)
      return status;
    for (int i = 0; i < BOOP_N; ++i)
      chosen_step[i] = step.compound[i] + step.correction[i];
    if (box_feasible(soc_x, &current))
      decision = assess_trial(work, filter_entries, &current, &soc, chosen_step, trust);
    if (decision != REJECT) {
      procedure = BOOP_BYRD_OMOJOKUN_SOC;
      chosen = &soc;
      chosen_x = soc_x;
    }
#endif
    if (decision == REJECT) {
      decision = assess_trial(work, filter_entries, &current, &bo, step.compound, trust);
      if (decision != REJECT) {
        procedure = BOOP_BYRD_OMOJUKUN;
        chosen = &bo;
        chosen_x = bo_x;
      }
    }
    bool accepted = decision != REJECT;
    if (accepted) {
      if (decision == FEASIBILITY)
        filter_entries = augment_filter(work, filter_entries, &current);
      if (decision == EXPAND)
        trust *= BOOP_TRUST_EXPAND;
      copy_vector(work->x, chosen_x);
      BoopSolutionInfo trial = solution_info(chosen, iteration);
      if (better_incumbent(trial, work->result)) {
        work->result = trial;
        copy_vector(solution, chosen_x);
        for (int i = 0; i < BOOP_N; ++i)
          incumbent_bounds[i] = work->active[i];
      }
    } else {
      /* Drop speculative bounds that the rejected trial never reached. */
      trust *= BOOP_TRUST_SHRINK;
      for (int i = 0; i < BOOP_N; ++i)
        if (work->active[i] && !work->fixed[i]) {
          bool reached =
              work->active[i] < 0
                  ? fabs(work->x[i] - current.lower[i]) <= BOOP_BOUND_TOLERANCE
                  : fabs(work->x[i] - current.upper[i]) <= BOOP_BOUND_TOLERANCE;
          if (!reached) {
            work->active[i] = 0;
            step.transition_reason = "rejection-cleanup";
          }
        }
    }
    trust = fmax(trust, DBL_EPSILON);
    record(diag, iteration, work, chosen, &step, procedure, accepted, trust);
  }
  for (int i = 0; i < BOOP_N; ++i)
    work->warm_bounds[i] = work->result.feasible && !work->fixed[i] &&
                           reached_bound(&current, solution, i, incumbent_bounds[i]) ? incumbent_bounds[i] : 0;
  return BOOP_OK;
}

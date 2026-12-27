#include <Python.h>
#include <string.h>

#include "boop_runtime.h"

#define BOOP_JOIN_INNER(a, b) a##b
#define BOOP_JOIN(a, b) BOOP_JOIN_INNER(a, b)

typedef struct {
  PyObject_HEAD BoopDiagnostics diagnostics;
} PyBoopDiagnostics;

typedef struct {
  PyObject_HEAD BoopWorkspace workspace;
  int busy;
  BoopLutInput lut_inputs[BOOP_STORAGE(BOOP_LUT_COUNT)];
  double lut_storage[BOOP_STORAGE(BOOP_LUT_INPUT_SIZE)];
} PyBoopSolver;

static PyObject *double_list(const double *values, Py_ssize_t length) {
  PyObject *result = PyList_New(length);
  if (!result)
    return NULL;
  for (Py_ssize_t i = 0; i < length; ++i) {
    PyObject *value = PyFloat_FromDouble(values[i]);
    if (!value) {
      Py_DECREF(result);
      return NULL;
    }
    PyList_SET_ITEM(result, i, value);
  }
  return result;
}

static PyObject *int_list(const int *values, Py_ssize_t length) {
  PyObject *result = PyList_New(length);
  if (!result)
    return NULL;
  for (Py_ssize_t i = 0; i < length; ++i) {
    PyObject *value = PyLong_FromLong(values[i]);
    if (!value) {
      Py_DECREF(result);
      return NULL;
    }
    PyList_SET_ITEM(result, i, value);
  }
  return result;
}

static PyObject *diagnostics_x(PyBoopDiagnostics *self, void *closure) {
  (void)closure;
  PyObject *outer = PyList_New(BOOP_SQP_ITERATIONS);
  if (!outer)
    return NULL;
  for (int i = 0; i < BOOP_SQP_ITERATIONS; ++i) {
    PyObject *row = double_list(self->diagnostics.x[i], BOOP_N);
    if (!row) {
      Py_DECREF(outer);
      return NULL;
    }
    PyList_SET_ITEM(outer, i, row);
  }
  return outer;
}

static PyObject *diagnostics_active_bounds(PyBoopDiagnostics *self,
                                           void *closure) {
  (void)closure;
  PyObject *outer = PyList_New(BOOP_SQP_ITERATIONS);
  if (!outer)
    return NULL;
  for (int i = 0; i < BOOP_SQP_ITERATIONS; ++i) {
    PyObject *row = PyList_New(BOOP_N);
    if (!row) {
      Py_DECREF(outer);
      return NULL;
    }
    for (int j = 0; j < BOOP_N; ++j) {
      PyObject *value = PyLong_FromLong(self->diagnostics.active_bounds[i][j]);
      if (!value) {
        Py_DECREF(row);
        Py_DECREF(outer);
        return NULL;
      }
      PyList_SET_ITEM(row, j, value);
    }
    PyList_SET_ITEM(outer, i, row);
  }
  return outer;
}

static PyObject *iteration_names(PyBoopDiagnostics *self, int reasons) {
  static const char *names[] = {"active-set-update", "byrd-omojukun-soc",
                                "byrd-omojukun", "rejected"};
  PyObject *result = PyList_New(BOOP_SQP_ITERATIONS);
  if (!result)
    return NULL;
  for (int i = 0; i < BOOP_SQP_ITERATIONS; ++i) {
    PyObject *name =
        PyUnicode_FromString(reasons ? self->diagnostics.transition_reason[i]
                                     : names[self->diagnostics.procedure[i]]);
    if (!name) {
      Py_DECREF(result);
      return NULL;
    }
    PyList_SET_ITEM(result, i, name);
  }
  return result;
}

static PyObject *diagnostics_procedure(PyBoopDiagnostics *self, void *closure) {
  (void)closure;
  return iteration_names(self, 0);
}

static PyObject *diagnostics_transition_reason(PyBoopDiagnostics *self, void *closure) {
  (void)closure;
  return iteration_names(self, 1);
}

#define DOUBLE_GETTER(name, field)                                             \
  static PyObject *name(PyBoopDiagnostics *self, void *closure) {              \
    (void)closure;                                                             \
    return double_list(self->diagnostics.field, BOOP_SQP_ITERATIONS);          \
  }
#define INT_GETTER(name, field)                                                \
  static PyObject *name(PyBoopDiagnostics *self, void *closure) {              \
    (void)closure;                                                             \
    return int_list(self->diagnostics.field, BOOP_SQP_ITERATIONS);             \
  }

DOUBLE_GETTER(diagnostics_objective, objective)
DOUBLE_GETTER(diagnostics_violation, violation)
DOUBLE_GETTER(diagnostics_projected_gradient_norm, projected_gradient_norm)
DOUBLE_GETTER(diagnostics_trust_radius, trust_radius)
DOUBLE_GETTER(diagnostics_normal_step_norm, normal_step_norm)
DOUBLE_GETTER(diagnostics_tangential_step_norm, tangential_step_norm)
DOUBLE_GETTER(diagnostics_correction_step_norm, correction_step_norm)
DOUBLE_GETTER(diagnostics_cg_initial_residual, cg_initial_residual)
DOUBLE_GETTER(diagnostics_cg_final_residual, cg_final_residual)
DOUBLE_GETTER(diagnostics_cg_final_curvature, cg_final_curvature)
DOUBLE_GETTER(diagnostics_cg_final_rayleigh, cg_final_rayleigh)
INT_GETTER(diagnostics_accepted, accepted)
INT_GETTER(diagnostics_cg_iterations, cg_iterations)
DOUBLE_GETTER(diagnostics_blocking_fraction, blocking_fraction)
INT_GETTER(diagnostics_blocking_variable, blocking_variable)
INT_GETTER(diagnostics_cg_stop_reason, cg_stop_reason)

static PyGetSetDef diagnostics_getset[] = {
    {"blocking_fraction", (getter)diagnostics_blocking_fraction, NULL, "First blocking fraction.", NULL},
    {"blocking_variable", (getter)diagnostics_blocking_variable, NULL, "First blocking index.", NULL},
    {"transition_reason", (getter)diagnostics_transition_reason, NULL, "Working-set change.", NULL},
    {"procedure", (getter)diagnostics_procedure, NULL, "Iteration procedures.",
     NULL},
    {"accepted", (getter)diagnostics_accepted, NULL, "Acceptance flags.", NULL},
    {"x", (getter)diagnostics_x, NULL, "Iteration vectors.", NULL},
    {"objective", (getter)diagnostics_objective, NULL, "Objective history.",
     NULL},
    {"violation", (getter)diagnostics_violation, NULL,
     "Equality violation history.", NULL},
    {"projected_gradient_norm", (getter)diagnostics_projected_gradient_norm, NULL,
     "Starting-point projected objective-gradient L2 norms on the working face; not full KKT.", NULL},
    {"trust_radius", (getter)diagnostics_trust_radius, NULL,
     "Trust-radius history.", NULL},
    {"normal_step_norm", (getter)diagnostics_normal_step_norm, NULL,
     "Normal-step norms.", NULL},
    {"tangential_step_norm", (getter)diagnostics_tangential_step_norm, NULL,
     "Tangential-step norms.", NULL},
    {"correction_step_norm", (getter)diagnostics_correction_step_norm, NULL,
     "SOC norms.", NULL},
    {"active_bounds", (getter)diagnostics_active_bounds, NULL,
     "Active-bound history.", NULL},
    {"cg_iterations", (getter)diagnostics_cg_iterations, NULL,
     "CG iteration counts.", NULL},
    {"cg_stop_reason", (getter)diagnostics_cg_stop_reason, NULL,
     "CG stop codes.", NULL},
    {"cg_initial_residual", (getter)diagnostics_cg_initial_residual, NULL,
     "Initial CG residuals.", NULL},
    {"cg_final_residual", (getter)diagnostics_cg_final_residual, NULL,
     "Final CG residuals.", NULL},
    {"cg_final_curvature", (getter)diagnostics_cg_final_curvature, NULL,
     "Final CG curvatures.", NULL},
    {"cg_final_rayleigh", (getter)diagnostics_cg_final_rayleigh, NULL,
     "Final CG Rayleigh quotients.", NULL},
    {NULL, NULL, NULL, NULL, NULL}};

static PyTypeObject PyBoopDiagnosticsType = {
    PyVarObject_HEAD_INIT(NULL, 0).tp_name =
        BOOP_MODULE_STRING ".SolverDiagnostics",
    .tp_basicsize = sizeof(PyBoopDiagnostics),
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Lazy view of a native BoopDiagnostics structure.",
    .tp_getset = diagnostics_getset,
};

/* Return 1 for a native contiguous array, 0 for ordinary sequences. */
static int copy_buffer(PyObject *object, Py_ssize_t rows, Py_ssize_t cols,
                       double *destination, const char *name) {
  if (!PyObject_CheckBuffer(object)) return 0;
  Py_buffer view;
  if (PyObject_GetBuffer(object, &view, PyBUF_FULL_RO) < 0) return -1;
  int doubles = !strcmp(view.format, "d") && view.itemsize == sizeof(double);
  int floats = !strcmp(view.format, "f") && view.itemsize == sizeof(float);
  if ((!doubles && !floats) || !PyBuffer_IsContiguous(&view, 'C')) {
    PyBuffer_Release(&view);
    return 0;
  }
  if (view.ndim != (cols ? 2 : 1) || view.shape[0] != rows ||
      (cols && view.shape[1] != cols)) {
    PyBuffer_Release(&view);
    PyErr_Format(PyExc_ValueError, "incorrect %s shape", name);
    return -1;
  }
  /* Small vectors are cheaper to copy than to hand off the GIL. */
  PyThreadState *state = view.len >= 4096 ? PyEval_SaveThread() : NULL;
  if (doubles) {
    if (view.len) memcpy(destination, view.buf, view.len);
  } else {
    for (Py_ssize_t i = 0; i < view.len / (Py_ssize_t)sizeof(float); ++i) {
      float value;
      memcpy(&value, (char *)view.buf + i * sizeof(float), sizeof(value));
      destination[i] = value;
    }
  }
  if (state) PyEval_RestoreThread(state);
  PyBuffer_Release(&view);
  return 1;
}

static int read_vector(PyObject *object, Py_ssize_t expected,
                       double *destination, const char *name) {
  int copied = copy_buffer(object, expected, 0, destination, name);
  if (copied) return copied < 0 ? -1 : 0;
  PyObject *sequence = PySequence_Fast(object, name);
  if (!sequence)
    return -1;
  if (PySequence_Fast_GET_SIZE(sequence) != expected) {
    PyErr_Format(PyExc_ValueError, "%s must contain %zd values", name,
                 expected);
    Py_DECREF(sequence);
    return -1;
  }
  PyObject **items = PySequence_Fast_ITEMS(sequence);
  for (Py_ssize_t i = 0; i < expected; ++i) {
    destination[i] = PyFloat_AsDouble(items[i]);
    if (PyErr_Occurred()) {
      Py_DECREF(sequence);
      return -1;
    }
  }
  Py_DECREF(sequence);
  return 0;
}

/* Each slot is (axis-node sequences, sample values), in declaration order. */
static int read_luts(PyObject *object, BoopLutInput *inputs, double *storage) {
  static const int shapes[BOOP_STORAGE(BOOP_LUT_COUNT)][2] = BOOP_LUT_SHAPES;
  if (!object) {
    if (BOOP_LUT_COUNT) {
      PyErr_SetString(PyExc_ValueError, "LUT inputs are required");
      return -1;
    }
    return 0;
  }
  PyObject *tables = PySequence_Fast(object, "luts must be a sequence");
  if (!tables) return -1;
  if (PySequence_Fast_GET_SIZE(tables) != BOOP_LUT_COUNT) {
    PyErr_Format(PyExc_ValueError, "luts must contain %d tables", BOOP_LUT_COUNT);
    Py_DECREF(tables);
    return -1;
  }
  for (int k = 0; k < BOOP_LUT_COUNT; ++k) {
    PyObject *table = PySequence_Fast(PySequence_Fast_GET_ITEM(tables, k),
                                      "LUT input must be (nodes, values)");
    PyObject *axes = NULL, *rows = NULL;
    if (!table) goto failure;
    if (PySequence_Fast_GET_SIZE(table) != 2) {
      PyErr_SetString(PyExc_ValueError, "LUT input must be (nodes, values)");
      goto table_failure;
    }
    int nx = shapes[k][0], ny = shapes[k][1], dimensions = ny > 1 ? 2 : 1;
    axes = PySequence_Fast(PySequence_Fast_GET_ITEM(table, 0), "nodes must be a sequence of axes");
    if (!axes) goto table_failure;
    if (PySequence_Fast_GET_SIZE(axes) != dimensions) {
      PyErr_SetString(PyExc_ValueError, "incorrect LUT axis count");
      goto table_failure;
    }
    inputs[k].nodes[1] = NULL;
    for (int axis = 0; axis < dimensions; ++axis) {
      int n = shapes[k][axis];
      inputs[k].nodes[axis] = storage;
      if (read_vector(PySequence_Fast_GET_ITEM(axes, axis), n, storage, "LUT nodes") < 0)
        goto table_failure;
      storage += n;
    }
    inputs[k].values = storage;
    PyObject *values = PySequence_Fast_GET_ITEM(table, 1);
    int copied = dimensions == 2 ? copy_buffer(values, nx, ny, storage, "LUT values") : 0;
    if (copied < 0) goto table_failure;
    if (dimensions == 1) {
      if (read_vector(values, nx, storage, "LUT values") < 0) goto table_failure;
    } else if (!copied) {
      rows = PySequence_Fast(values, "LUT values must be a sequence of rows");
      if (!rows) goto table_failure;
      if (PySequence_Fast_GET_SIZE(rows) != nx) {
        PyErr_SetString(PyExc_ValueError, "incorrect LUT row count");
        goto table_failure;
      }
      for (int i = 0; i < nx; ++i)
        if (read_vector(PySequence_Fast_GET_ITEM(rows, i), ny, storage + i * ny,
                         "LUT row") < 0) goto table_failure;
    }
    storage += nx * ny;
    Py_XDECREF(rows);
    Py_DECREF(axes);
    Py_DECREF(table);
    continue;
  table_failure:
    Py_XDECREF(rows);
    Py_XDECREF(axes);
    Py_DECREF(table);
  failure:
    Py_DECREF(tables);
    return -1;
  }
  Py_DECREF(tables);
  return 0;
}

static PyObject *solve(PyBoopSolver *self, PyObject *args,
                             PyObject *kwargs) {
  static char *keywords[] = {"initial_guess", "parameters", "diagnostics", "luts",
                             NULL};
  PyObject *initial_object;
  PyObject *parameter_object = NULL, *lut_object = NULL;
  int diagnostics_requested = 0;
  if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|OpO:__call__", keywords,
                                   &initial_object, &parameter_object,
                                   &diagnostics_requested, &lut_object))
    return NULL;
  double initial[BOOP_N], parameters[BOOP_STORAGE(BOOP_P)] = {0.0},
                          solution[BOOP_N];
  if (read_vector(initial_object, BOOP_N, initial, "initial_guess") < 0)
    return NULL;
  if (parameter_object) {
    if (read_vector(parameter_object, BOOP_P, parameters, "parameters") < 0)
      return NULL;
  } else if (BOOP_P != 0) {
    PyErr_Format(PyExc_ValueError, "parameters must contain %d values", BOOP_P);
    return NULL;
  }
  if (read_luts(lut_object, self->lut_inputs, self->lut_storage) < 0) return NULL;
  PyBoopDiagnostics *native = NULL;
  if (diagnostics_requested) {
    native = PyObject_New(PyBoopDiagnostics, &PyBoopDiagnosticsType);
    if (!native)
      return NULL;
  }
  BoopStatus status;
  Py_BEGIN_ALLOW_THREADS status =
      boop_solve(&self->workspace, initial, parameters, self->lut_inputs, solution,
                 native ? &native->diagnostics : NULL);
  Py_END_ALLOW_THREADS if (status != BOOP_OK) {
    Py_XDECREF(native);
    if (status == BOOP_INVALID_ACTIVE_SET) {
      int active[BOOP_N];
      for (int i = 0; i < BOOP_N; ++i)
        active[i] = self->workspace.active[i];
      PyObject *error = PyObject_CallFunction(PyExc_RuntimeError, "s",
          "native Boop solver failed with status 3 (invalid active set)");
      PyObject *state = Py_BuildValue("{s:i,s:i,s:N,s:N}",
          "status", status, "equalities", BOOP_M,
          "x", double_list(self->workspace.x, BOOP_N),
          "active_bounds", int_list(active, BOOP_N));
      if (error && state && PyObject_SetAttrString(error, "solver_state", state) == 0)
        PyErr_SetObject(PyExc_RuntimeError, error);
      Py_XDECREF(state);
      Py_XDECREF(error);
    } else {
      PyErr_Format(PyExc_RuntimeError, "native Boop solver failed with status %d",
                   status);
    }
    return NULL;
  }
  PyObject *solution_object = double_list(solution, BOOP_N);
  if (!solution_object) {
    Py_XDECREF(native);
    return NULL;
  }
  if (!native)
    return solution_object;
  BoopSolutionInfo info = self->workspace.result;
  return Py_BuildValue("(NNddOi)", solution_object, (PyObject *)native,
                       info.objective, info.violation, info.feasible ? Py_True : Py_False,
                       info.iteration);
}

static PyObject *solver_call(PyBoopSolver *self, PyObject *args, PyObject *kwargs) {
  /* Protect the reusable workspace through conversions, solve and diagnostics. */
  if (self->busy) {
    PyErr_SetString(PyExc_RuntimeError, "solver instance is already in use");
    return NULL;
  }
  self->busy = 1;
  PyObject *result = solve(self, args, kwargs);
  self->busy = 0;
  return result;
}

static PyTypeObject PyBoopSolverType = {
    PyVarObject_HEAD_INIT(NULL, 0).tp_name = BOOP_MODULE_STRING ".Solver",
    .tp_basicsize = sizeof(PyBoopSolver),
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Compiled Boop solver.",
    .tp_call = (ternaryfunc)solver_call,
    .tp_new = PyType_GenericNew,
};

static PyModuleDef module = {
    PyModuleDef_HEAD_INIT,
    .m_name = BOOP_MODULE_STRING,
    .m_doc = "Generated Boop solver.",
    .m_size = -1,
};

PyMODINIT_FUNC BOOP_JOIN(PyInit_, BOOP_MODULE_TOKEN)(void) {
  if (PyType_Ready(&PyBoopSolverType) < 0 ||
      PyType_Ready(&PyBoopDiagnosticsType) < 0)
    return NULL;
  PyObject *result = PyModule_Create(&module);
  if (!result)
    return NULL;
  Py_INCREF(&PyBoopSolverType);
  if (PyModule_AddObject(result, "Solver", (PyObject *)&PyBoopSolverType) < 0) {
    Py_DECREF(&PyBoopSolverType);
    Py_DECREF(result);
    return NULL;
  }
  Py_INCREF(&PyBoopDiagnosticsType);
  if (PyModule_AddObject(result, "SolverDiagnostics",
                         (PyObject *)&PyBoopDiagnosticsType) < 0) {
    Py_DECREF(&PyBoopDiagnosticsType);
    Py_DECREF(result);
    return NULL;
  }
  return result;
}

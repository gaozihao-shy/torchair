#include <Python.h>

#include "pyascir.h"

static PyModuleDef PyAutofuseModule = {
    PyModuleDef_HEAD_INIT,
    "autofuse",
    "Autofuse module",
    -1,
};

PyMODINIT_FUNC PyInit_pyautofuse(void) {
  auto pyautofuse_module = PyModule_Create(&PyAutofuseModule);
  if (pyautofuse_module == NULL) {
    return NULL;
  }

  auto pyascir_module = PyInit_ascir();
  if (pyascir_module == nullptr) {
    Py_DECREF(pyautofuse_module);
    return NULL;
  }

  PyModule_AddObject(pyautofuse_module, "ascir", pyascir_module);
  return pyautofuse_module;
}

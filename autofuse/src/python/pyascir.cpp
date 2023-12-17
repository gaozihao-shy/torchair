#include "pyascir.h"

#include <Python.h>
#include <structmember.h>

#include "graph/operator.h"

#include "ascir.h"
#include "ascir_utils.h"
#include "ascir_ops.h"

namespace pyascir {
class SizeVar {
 public:
  typedef struct {
    PyObject_HEAD

    int id;
    int value;
    PyObject* name;
    PyObject* type;
  } Object;

  static PyTypeObject Type;
  static PyMemberDef Members[];

  static void _dealloc(PyObject *self);
  static PyObject *_new(PyTypeObject *type, PyObject *args, PyObject *kwargs);
  static int _init(PyObject *self, int id, int value, const char *name, const char *type);
  static int _init(PyObject *self, PyObject *args, PyObject *kwargs);
};

void SizeVar::_dealloc(PyObject *self_pyobject) {
  auto self = (Object *)self_pyobject;
  Py_XDECREF(self->name);
  Py_TYPE(self)->tp_free((PyObject *)self);
}

PyObject *SizeVar::_new(PyTypeObject *type, PyObject *args, PyObject *kwargs) {
  auto self = (Object *)type->tp_alloc(type, 0);
  if (self != nullptr) {
    self->id = -1;
    self->value = -1;
    self->name = Py_None;
    self->type = Py_None;
  }
  return (PyObject *)self;
}

int SizeVar::_init(PyObject *self_pyobject, int id, int value, const char *name, const char *type) {
  auto self = (Object *)self_pyobject;
  self->id = id;
  self->value = value;
  self->name = PyUnicode_FromString(name);
  self->type = PyUnicode_FromString(type);
  return 0;
}


int SizeVar::_init(PyObject *self_pyobject, PyObject *args, PyObject *kwargs) {
  int id;
  int value;
  char *name = nullptr;
  char *type = nullptr;
  if (!PyArg_ParseTuple(args, "iiss", &id, &value, &name, &type)) {
    return -1;
  }

  return _init(self_pyobject, id, value, name, type);
}

PyMemberDef SizeVar::Members[] = {
    {"id", T_INT, offsetof(SizeVar::Object, id), 0, "SizeVar id"},
    {"value", T_INT, offsetof(SizeVar::Object, value), 0, "Size"},
    {"name", T_OBJECT, offsetof(SizeVar::Object, name), 0, "Name"},
    {"type", T_OBJECT, offsetof(SizeVar::Object, type), 0,"Type"},
    {NULL}
};

PyTypeObject SizeVar::Type = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "SizeVar",
    .tp_basicsize = sizeof(SizeVar::Object),
    .tp_itemsize = 0,
    .tp_dealloc = SizeVar::_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_doc = "SizeVar object",
    .tp_methods = nullptr,
    .tp_members = SizeVar::Members,
    .tp_init = SizeVar::_init,
    .tp_new = SizeVar::_new,
};

class SizeExpr {
 public:
  typedef struct {
    PyObject_HEAD

    PyObject* nums; // list of nums
    PyObject* dens; // list of dens
  } Object;

  static PyTypeObject Type;
  static PyMemberDef Members[];

  static void _dealloc(PyObject *self);
  static PyObject *_new(PyTypeObject *type, PyObject *args, PyObject *kwargs);
  static int _init(PyObject *self, PyObject *args, PyObject *kwargs);
  static int _init(PyObject *self, const std::vector<ascir::SizeVarId> &nums,
                           const std::vector<ascir::SizeVarId> &dens);
  static PyObject* FromSizeExpr(const ascir::SizeExpr &expr);
  static ascir::SizeExpr AsSizeExpr(PyObject* obj);
};

PyMemberDef SizeExpr::Members[] = {
    {"nums", T_OBJECT, offsetof(SizeExpr::Object, nums), 0, "List of Size numerators"},
    {"dens", T_OBJECT, offsetof(SizeExpr::Object, dens), 0,"List of size denominators"},
    {NULL}
};

PyTypeObject SizeExpr::Type = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "SizeExpr",
    .tp_basicsize = sizeof(SizeExpr::Object),
    .tp_itemsize = 0,
    .tp_dealloc = SizeExpr::_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_doc = "SizeExpr object",
    .tp_methods = nullptr,
    .tp_members = SizeExpr::Members,
    .tp_init = SizeExpr::_init,
    .tp_new = SizeExpr::_new,
};

void SizeExpr::_dealloc(PyObject *self) {
  auto self_ = (Object *)self;
  Py_XDECREF(self_->nums);
  Py_XDECREF(self_->dens);
  Py_TYPE(self)->tp_free((PyObject *)self);
}

PyObject *SizeExpr::_new(PyTypeObject *type, PyObject *args, PyObject *kwargs) {
  auto self = (Object *)type->tp_alloc(type, 0);
  if (self!= nullptr) {
    self->nums = PyList_New(0);
    self->dens = PyList_New(0);
  }
  return (PyObject *)self;
}

int SizeExpr::_init(PyObject *self_pyobject, PyObject *args, PyObject *kwargs) {
  PyObject *nums = nullptr;
  PyObject *dens = nullptr;
  if (!PyArg_ParseTuple(args, "|OO", &nums, &dens)) {
    return -1;
  }

  auto self = (Object *)self_pyobject;
  if (nums != nullptr) {
    for (int i = 0; i < PyList_Size(nums); ++i) {
      auto size = (SizeVar::Object*)PyList_GetItem(nums, i);
      if (!PyObject_IsInstance((PyObject*)size, (PyObject*)&SizeVar::Type)) {
        return -1;
      }
      PyList_Append(self->nums, PyLong_FromLong(size->id));
    }
  }
  if (dens != nullptr) {
    for (int i = 0; i < PyList_Size(dens); ++i) {
      auto size = (SizeVar::Object *)PyList_GetItem(dens, i);
      if (!PyObject_IsInstance((PyObject*)size, (PyObject*)&SizeVar::Type)) {
        return -1;
      }
      PyList_Append(self->dens, PyLong_FromLong(size->id));
    }
  }

  return 0;
}

int SizeExpr::_init(PyObject *self_pyobject, const std::vector<ascir::SizeVarId> &nums,
                            const std::vector<ascir::SizeVarId> &dens) {
  auto self = (Object *)self_pyobject;
  for (auto num : nums) {
      PyList_Append(self->nums, PyLong_FromLong(num));
  }
  for (auto den : dens) {
      PyList_Append(self->dens, PyLong_FromLong(den));
  }
  return 0;
}

PyObject *SizeExpr::FromSizeExpr(const ascir::SizeExpr &expr) {
  auto size = _new(&SizeExpr::Type, nullptr, nullptr);
  if (size == nullptr) {
    return nullptr;
  }

  _init(size, expr.nums, expr.dens);
  Py_IncRef(size);
  return size;
}

ascir::SizeExpr SizeExpr::AsSizeExpr(PyObject *obj) {
  if (!PyObject_IsInstance(obj, (PyObject*)&SizeExpr::Type)) {
    return ascir::SizeExpr{};
  }

  ascir::SizeExpr size_expr;

  auto size = (SizeExpr::Object*)obj;
  for (int i = 0; i < PyList_Size(size->nums); ++i) {
    size_expr.nums.push_back(PyLong_AsLong(PyList_GetItem(size->nums, i)));
  }
  for (int i = 0; i < PyList_Size(size->dens); ++i) {
    size_expr.dens.push_back(PyLong_AsLong(PyList_GetItem(size->dens, i)));
  }

  return size_expr;
}

class Axis {
 public:
  typedef struct {
    PyObject_HEAD

    int id;
    PyObject *size;
    PyObject *name;
    PyObject *type;
  } Object;

  static PyTypeObject Type;
  static PyMemberDef Members[];

  static void _dealloc(PyObject *self);
  static PyObject *_new(PyTypeObject *type, PyObject *args, PyObject *kwargs);
  static int _init(PyObject *self, int id, const ascir::SizeExpr& size, const char *name, ascir::Axis::Type type);
};

PyMemberDef Axis::Members[] = {
    {"id", T_INT, offsetof(Axis::Object, id), 0, "Axis id"},
    {"size", T_OBJECT, offsetof(Axis::Object, size), 0, "Size expression"},
    {"name", T_OBJECT, offsetof(Axis::Object, name), 0, "Name"},
    {"type", T_OBJECT, offsetof(Axis::Object, type), 0, "Type"},
    {NULL}
};

PyTypeObject Axis::Type = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "Axis",
    .tp_basicsize = sizeof(Axis::Object),
    .tp_itemsize = 0,
    .tp_dealloc = Axis::_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_doc = "Axis object",
    .tp_methods = nullptr,
    .tp_members = Axis::Members,
    .tp_init = nullptr,
    .tp_new = Axis::_new
};

void Axis::_dealloc(PyObject *self) {
  auto self_ = (Object *)self;
  Py_XDECREF(self_->size);
  Py_XDECREF(self_->name);
  Py_XDECREF(self_->type);
  Py_TYPE(self)->tp_free((PyObject *)self);
}

PyObject *Axis::_new(PyTypeObject *type, PyObject *args, PyObject *kwargs) {
  auto self = (Object *)type->tp_alloc(type, 0);
  if (self != nullptr) {
    self->id = -1;
    self->size = Py_None;
    self->name = Py_None;
    self->type = Py_None;
  }
  return (PyObject *)self;
}

int Axis::_init(PyObject *self_pyobject, int id, const ascir::SizeExpr &size, const char *name,
                    ascir::Axis::Type type) {
  auto size_object = SizeExpr::_new(&SizeExpr::Type, nullptr, nullptr);
  if (size_object == nullptr) {
    return -1;
  }

  SizeExpr::_init(size_object, size.nums, size.dens);
  Py_IncRef(size_object);

  auto self = (Object *)self_pyobject;
  self->id = id;
  self->size = size_object;
  self->name = PyUnicode_FromString(name);
  self->type = PyUnicode_FromString(ascir::Axis::TypeStr(type));
  return 0;
}

class Operator {
 public:
  typedef struct {
    PyObject_HEAD

    PyObject *name;
    PyObject *type;
    ge::Operator* op;
  } Object;

  static PyTypeObject Type;
  static PyMemberDef Members[];
  static PyMethodDef Methods[];

  static void _dealloc(PyObject *self);
  static PyObject *_new(PyTypeObject *type, PyObject *args, PyObject *kwargs);
  static int _init(PyObject *self, PyObject* args, PyObject* kwargs);
};

PyMemberDef Operator::Members[] = {
    {"name", T_OBJECT_EX, offsetof(Operator::Object, name)},
    {"type", T_OBJECT_EX, offsetof(Operator::Object, type)},
    {nullptr}};

PyMethodDef Operator::Methods[] = {
    {nullptr}};

PyTypeObject Operator::Type = {
    PyVarObject_HEAD_INIT(nullptr, 0)
    .tp_name = "Operator",
    .tp_basicsize = sizeof(Operator::Object),
    .tp_itemsize = 0,
    .tp_dealloc = Operator::_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_doc = "Operator.",
    .tp_methods = Operator::Methods,
    .tp_members = Operator::Members,
    .tp_init = Operator::_init,
    .tp_new = Operator::_new
};


void Operator::_dealloc(PyObject* self_pyobject) {
  auto self = (Object*)self_pyobject;

  Py_XDECREF(self->name);
  Py_XDECREF(self->type);

  if (self->op != nullptr) {
    // May the derived operator class will change and delete the op
    delete self->op;
  }

  Py_TYPE(self)->tp_free(self_pyobject);
}

PyObject* Operator::_new(PyTypeObject* type, PyObject* args,
                                 PyObject* kwargs) {
  auto self = (Object*)type->tp_alloc(type, 0);
  if (self == nullptr) {
    return nullptr;
  }

  self->name = nullptr;
  self->type = nullptr;
  self->op = nullptr;

  return (PyObject*)self;
}

int Operator::_init(PyObject* self_pyobject, PyObject* args,
                            PyObject* kwargs) {
  auto self = (Object*)self_pyobject;

  char* name;
  char* type;
  if (!PyArg_ParseTuple(args, "ss", &name, &type)) {
    return -1;
  }

  self->name = PyUnicode_FromString(name);
  self->type = PyUnicode_FromString(type);
  self->op = new ge::Operator(name, type);

  return 0;
}

class AttrHolder {
 public:
  typedef struct {
    PyObject_HEAD
    ge::AttrHolder* holder;
  } Object;

  static void _dealloc(PyObject *self);
  static int _init(PyObject *self, ge::AttrHolder* holder);
  static PyTypeObject CreateType(const char *name, PyGetSetDef* getSets, const char* doc);
  static PyObject* FromOp(PyTypeObject* type, ge::Operator* op);
};

void AttrHolder::_dealloc(PyObject *self) {
  Py_TYPE(self)->tp_free(self);
}

int AttrHolder::_init(PyObject *self_pyobject, ge::AttrHolder *holder) {
  auto self = (Object *)self_pyobject;
  self->holder = holder;
  return 0;
}

PyObject *AttrHolder::FromOp(PyTypeObject* type, ge::Operator *op) {
  if (op == nullptr) {
    return nullptr;
  }

  auto self = type->tp_alloc(type, 0);
  if (self == nullptr) {
    return nullptr;
  }

  auto op_desc = ge::OpDescUtils::GetOpDescFromOperator(*op);
  AttrHolder::_init(self, ge::AttrUtils::AttrHolderAdapter(op_desc).get());
  Py_IncRef(self);
  return self;
}

PyTypeObject AttrHolder::CreateType(const char *name, PyGetSetDef* getSets, const char* doc) {
  PyTypeObject type = {
    PyVarObject_HEAD_INIT(nullptr, 0)
    .tp_name = name,
    .tp_basicsize = sizeof(AttrHolder::Object),
    .tp_itemsize = 0,
    .tp_dealloc = AttrHolder::_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_doc = doc,
    .tp_methods = nullptr,
    .tp_members = nullptr,
    .tp_getset = getSets,
  };

  return type;
};

/** Getting attribute from OpsOperatorAttrStruct */
template <const char* ATTR_NAME, typename T>
class AttrFieldGetSet {
 public:
  static PyObject *get(PyObject *self, void *closure);
  static int set(PyObject *self, PyObject *value, void *closure);
};

template <const char* ATTR_NAME, typename T>
PyGetSetDef AttrHolderGetSetDef(const char *name, const char *doc) {
    using t = AttrFieldGetSet<ATTR_NAME, T>;
    return {name, (getter)t::get, (setter)t::set, doc, nullptr};
}

template <const char *ATTR_NAME>
class AttrFieldGetSet<ATTR_NAME, int64_t> {
 public:
  static PyObject *get(PyObject *self, void *closure) {
    auto attr_struct = (AttrHolder::Object*)self;

    int64_t value = 0;
    ge::AttrUtils::GetInt(attr_struct->holder, ATTR_NAME, value);
    return PyLong_FromLong(value);
  }

  static int set(PyObject *self, PyObject *value, void *closure) {
    int64_t val = PyLong_AsLong(value);
    auto attr_struct = (AttrHolder::Object *)self;
    ge::AttrUtils::SetInt(attr_struct->holder, ATTR_NAME, val);
    return 0;
  }
};

template <const char *ATTR_NAME>
class AttrFieldGetSet<ATTR_NAME, std::vector<ascir::SizeExpr>> {
 public:
  static PyObject *get(PyObject *self, void *closure) {
    auto attr_struct = (AttrHolder::Object*)self;

    ascir::AttrField<ge::AttrHolder*, ATTR_NAME, std::vector<ascir::SizeExpr>> field{attr_struct->holder};
    auto value = field();

    PyObject* size_list = PyList_New(value.size());
    for (auto &size : value) {
        PyList_Append(size_list, SizeExpr::FromSizeExpr(size));
    }

    return size_list;
  }

  static int set(PyObject *self, PyObject *value, void *closure) {
    if (!PyList_Check(value)) {
        return -1;
    }

    std::vector<ascir::SizeExpr> size_list;
    auto attr_struct = (AttrHolder::Object *)self;
    for (int i = 0; i < PyList_Size(value); i++) {
      auto size_expr = PyList_GetItem(value, i);
      if (!PyObject_IsInstance(size_expr, (PyObject*)&SizeExpr::Type)) {
        PyErr_Format(PyExc_ValueError, "size expression on %d is not SizeExpr type", i);
        return -1;
      }

      size_list.push_back(SizeExpr::AsSizeExpr(size_expr));
    }

    ascir::AttrField<ge::AttrHolder*, ATTR_NAME, std::vector<ascir::SizeExpr>> field{attr_struct->holder};
    field = size_list;
    return 0;
  }
};

template <const char* ATTR_NAME>
class AttrFieldGetSet<ATTR_NAME, std::vector<ascir::AxisId>> {
 public:
  static PyObject *get(PyObject *self, void *closure) {
    auto attr_struct = (AttrHolder::Object*)self;

    std::vector<ascir::AxisId> value;
    ge::AttrUtils::GetListInt(attr_struct->holder, ATTR_NAME, value);

    auto list = PyList_New(value.size());
    for (int i = 0; i < value.size(); ++i) {
      PyList_SetItem(list, i, PyLong_FromLong(value[i]));
    }
    return list;
  }

  static int set(PyObject *self, PyObject *value, void *closure) {
    if (!PyList_Check(value)) {
      PyErr_SetString(PyExc_TypeError, "value must be a list");
      return -1;
    }

    std::vector<ascir::AxisId> axis_id_list;
    for (int i = 0; i < PyList_Size(value); ++i) {
      auto axis = (Axis::Object*)PyList_GetItem(value, i);
      if (!PyObject_IsInstance((PyObject*)axis, (PyObject*)&Axis::Type)) {
        PyErr_Format(PyExc_ValueError, "axis on %d is not Axis type", i);
        return -1;
      }
      axis_id_list.push_back(axis->id);
    }

    auto attr_struct = (AttrHolder::Object *)self;
    ge::AttrUtils::SetListInt(attr_struct->holder, ATTR_NAME, axis_id_list);
    return 0;
  }
};

static PyGetSetDef OpsOperatorAttrSched_getsetters[] = {
    AttrHolderGetSetDef<ascir::NodeAttr::SCHED_EXEC_ORDER, int64_t>("exec_order", "Execute order."),
    AttrHolderGetSetDef<ascir::NodeAttr::SCHED_AXIS, std::vector<ascir::AxisId>>("axis", "Axis of scheduler."),
    {NULL} /* Sentinel */
};

class OpsOperatorAttrSched {
 public:
  static PyTypeObject Type;
  static PyObject* FromOp(ge::Operator* op);
};

PyTypeObject OpsOperatorAttrSched::Type = AttrHolder::CreateType(
    "OpsOperatorAttrSched", OpsOperatorAttrSched_getsetters, "Operator schedule attributes.");

PyObject *OpsOperatorAttrSched::FromOp(ge::Operator *op) {
  return AttrHolder::FromOp(&OpsOperatorAttrSched::Type, op);
}

class OpsOperatorAttr {
 public:
  typedef struct {
    PyObject_HEAD
    PyObject* sched; // OpsOperatorAttrSched
  } Object;

  static PyMemberDef Members[];
  static PyTypeObject Type;

  static void _dealloc(PyObject *self);
  static PyObject* FromOp(ge::Operator* op);
};

PyMemberDef OpsOperatorAttr::Members[] = {
  {"sched", T_OBJECT_EX, offsetof(Object, sched), 0, nullptr},
  {nullptr}
};

PyTypeObject OpsOperatorAttr::Type = {
  PyVarObject_HEAD_INIT(nullptr, 0)
 .tp_name = "OpsOperatorAttr",
 .tp_basicsize = sizeof(OpsOperatorAttr::Object),
 .tp_itemsize = 0,
 .tp_dealloc = OpsOperatorAttr::_dealloc,
 .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
 .tp_doc = "Operator attributes.",
 .tp_methods = nullptr,
 .tp_members = OpsOperatorAttr::Members,
 .tp_init = nullptr,
 .tp_new = nullptr
};

void OpsOperatorAttr::_dealloc(PyObject *self) {
  auto self_ = (Object *)self;
  Py_XDECREF(self_->sched);
  Py_TYPE(self)->tp_free(self);
}

PyObject *OpsOperatorAttr::FromOp(ge::Operator *op) {
  if (op == nullptr) {
    return nullptr;
  }

  auto attr = (OpsOperatorAttr::Object*)OpsOperatorAttr::Type.tp_alloc(&OpsOperatorAttr::Type, 0);
  if (attr == nullptr) {
    return nullptr;
  }

  attr->sched = OpsOperatorAttrSched::FromOp(op);
  Py_IncRef((PyObject*)attr);
  return (PyObject *)attr;
}

class OpsOperatorInput {
 public:
  static int _setter(PyObject *self, PyObject *value, void *closure);
};

class OpsOperatorOutput {
 public:
  typedef struct {
    AttrHolder::Object attr_holder;
    int index;
    ge::Operator* op;
  } Object;

  static PyGetSetDef GetSetters[];
  static PyTypeObject Type;
  static void _dealloc(PyObject *self);
  static PyObject* _get_dtype(PyObject *self, void *closure);
  static void _set_dtype(PyObject *self, PyObject *value, void *closure);
  static PyObject* FromOp(int index, ge::Operator* op);
  static PyMemberDef CreateMember(const char* name, Py_ssize_t offset);
};

PyGetSetDef OpsOperatorOutput::GetSetters[] = {
  AttrHolderGetSetDef<ascir::TensorAttr::AXIS, std::vector<ascir::AxisId>>("axis", "Axis"),
  AttrHolderGetSetDef<ascir::TensorAttr::REPEATS, std::vector<ascir::SizeExpr>>("size", "Size along each axis"),
  AttrHolderGetSetDef<ascir::TensorAttr::STRIDES, std::vector<ascir::SizeExpr>>("strides", "Stride along each axis"),
  {"dtype", (getter)OpsOperatorOutput::_get_dtype, (setter)OpsOperatorOutput::_set_dtype, "Data type"},
  {nullptr} /* Sentinel */
};

PyTypeObject OpsOperatorOutput::Type = {
  PyVarObject_HEAD_INIT(nullptr, 0)
  .tp_name = "OpsOperatorOutput",
  .tp_basicsize = sizeof(OpsOperatorOutput::Object),
  .tp_itemsize = 0,
  .tp_dealloc = OpsOperatorOutput::_dealloc,
  .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
  .tp_getset = OpsOperatorOutput::GetSetters,
};

void OpsOperatorOutput::_dealloc(PyObject *self) {
  Py_TYPE(self)->tp_free(self);
}

void OpsOperatorOutput::_set_dtype(PyObject *self, PyObject *value, void *closure) {
  auto dtype = PyLong_AsLong(value);
  auto self_ = (OpsOperatorOutput::Object *)self;

  auto op_desc = ge::OpDescUtils::GetOpDescFromOperator(*self_->op);
  op_desc->MutableOutputDesc(self_->index)->SetDataType(static_cast<ge::DataType>(dtype));
}

PyObject* OpsOperatorOutput::_get_dtype(PyObject *self, void *closure) {
  auto self_ = (OpsOperatorOutput::Object *)self;
  auto op_desc = ge::OpDescUtils::GetOpDescFromOperator(*self_->op);
  auto dtype = op_desc->GetOutputDesc(self_->index).GetDataType();

  return PyLong_FromLong(dtype);
}

PyObject *OpsOperatorOutput::FromOp(int index, ge::Operator *op) {
  auto self = (Object*)Type.tp_alloc(&Type, 0);
  if (self == nullptr) {
    return nullptr;
  }

  auto op_desc = ge::OpDescUtils::GetOpDescFromOperator(*op);
  auto output_desc = op_desc->MutableOutputDesc(index);
  AttrHolder::_init((PyObject*)self, ge::AttrUtils::AttrHolderAdapter(*output_desc).get());

  self->op = op;
  self->index = index;
  Py_IncRef((PyObject*)self);
  return (PyObject*)self;
};

PyMemberDef OpsOperatorOutput::CreateMember(const char *name, Py_ssize_t offset) {
  return {name, T_OBJECT_EX, offset, 0, nullptr};
}

template <typename OpType>
class OpsOperator {
public:
 typedef struct {
    Operator::Object op_base;
    OpType* op;
    int input_output_num;

    PyObject *attr; // OpsOperatorAttr
    PyObject* input_outputs[0];
  } Object;

  static void OpsOperator_dealloc(PyObject *self_pyobject) {
    auto self = (Object *)self_pyobject;
    delete self->op;
    self->op_base.op = nullptr;
    Operator::_dealloc((PyObject *)self);
  }

  static PyObject *OpsOperator_new(PyTypeObject *type, PyObject *args, PyObject *kwargs) {
    auto self = (Object *)Operator::_new(type, args, kwargs);
    if (self == nullptr) {
      return nullptr;
    }

    self->attr = Py_None;
    self->input_output_num = 0;
    self->op_base.op = nullptr;

    return (PyObject *)self;
  }

  static int OpsOperator_init(PyObject *self_pyobject, PyObject *args, PyObject *kwargs) {
    char* name;
    if (!PyArg_ParseTuple(args, "s", &name)) {
      return -1;
    }

    auto op = new OpType(name);
    if (op == nullptr) {
        return -1;
    }

    auto attr = OpsOperatorAttr::FromOp(op);
    if (attr == nullptr) {
        delete op;
        return -1;
    }

    auto self = (Object *)self_pyobject;
    self->op_base.name = PyUnicode_FromString(name);
    self->op_base.type = PyUnicode_FromString(OpType::Type);
    self->op_base.op = op;
    self->op = op;
    self->attr = attr;

    for (int i = 0; i < op->GetOutputsSize(); ++i) {
      auto output = OpsOperatorOutput::FromOp(i, op);
      if (output == nullptr) {
          return -1;
      }
      self->input_outputs[self->input_output_num++] = output;
    }

    return 0;
  }

  static PyTypeObject CreateTypeObject() {
    static PyMethodDef methods[] = {{nullptr}};

    auto members = new vector<PyMemberDef>{
        {"attr", T_OBJECT_EX, offsetof(OpsOperator<OpType>::Object, attr), 0, "Operator attributes."},
    };
    auto getsetters = new vector<PyGetSetDef>{};

    // Alloc  *never* free vector to save input/output names
    // So that can set it to members
    auto input_names = std::vector<std::string>();
    auto output_names = std::vector<std::string>();

    OpType sample_op("sample");
    auto sample_op_desc = ge::OpDescUtils::GetOpDescFromOperator(sample_op);
    for (int i = 0; i < sample_op_desc->GetOutputsSize(); i++) {
        output_names.push_back(sample_op_desc->GetOutputNameByIndex(i));
    }
    for (int i = 0; i < sample_op_desc->GetInputsSize(); i++) {
        input_names.push_back(sample_op_desc->GetInputNameByIndex(i));
    }

    int input_output_num = 0;
    for (auto &name : output_names) {
        members->push_back(OpsOperatorOutput::CreateMember(
            name.c_str(),
            offsetof(Object, input_outputs) + input_output_num * sizeof(PyObject *)));
        input_output_num++;
    }
    members->push_back({nullptr});

    for (int i = 0; i < input_names.size(); ++i) {
        getsetters->push_back(
            {input_names[i].c_str(), nullptr, (setter)OpsOperatorInput::_setter, "", PyLong_FromLong(i)});
    }
    getsetters->push_back({nullptr});

    PyTypeObject type_object = {PyVarObject_HEAD_INIT(nullptr, 0)};
    type_object.tp_name = OpType::Type;
    type_object.tp_doc = OpType::Type;
    type_object.tp_base = &Operator::Type;
    type_object.tp_basicsize = sizeof(Object) + input_output_num * sizeof(PyObject *);
    type_object.tp_itemsize = 0;
    type_object.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE;
    type_object.tp_new = OpsOperator_new;
    type_object.tp_init = OpsOperator_init;
    type_object.tp_dealloc = OpsOperator_dealloc;
    type_object.tp_members = members->data();
    type_object.tp_methods = methods;
    type_object.tp_getset = getsetters->data();

    return type_object;
  }
};

int OpsOperatorInput::_setter(PyObject *self, PyObject *value, void *closure) {
  auto self_ = (OpsOperator<ge::Operator>::Object*)self;
  int index = PyLong_AsLong((PyObject*)closure);
  if (PyObject_IsInstance(value, (PyObject *)&Operator::Type)) {
    auto op = (Operator::Object*)value;
    self_->op->SetInput(index, *op->op, 0);
    return 0;
  } else if (PyObject_IsInstance(value, (PyObject *)&OpsOperatorOutput::Type)) {
    auto output = (OpsOperatorOutput::Object *)value;
    self_->op->SetInput(index, *output->op, output->index);
    return 0;
  } else {
    return -1;
  }

  return 0;
}

class HintGraph {
 public:
  typedef struct {
    PyObject_HEAD

    PyObject *name;
    ascir::Graph* graph;
  } Object;

  static PyTypeObject Type;
  static PyMemberDef Members[];
  static PyMethodDef Methods[];

  static void _dealloc(PyObject* self_pyobject);
  static PyObject* _new(PyTypeObject* type, PyObject* args, PyObject* kwargs);
  static int _init(PyObject* self_pyobject, PyObject* args, PyObject* kwargs);
  static PyObject* _create_size(PyObject* self_pyobject, PyObject* args);
  static PyObject* _create_axis(PyObject* self_pyobject, PyObject* args);
  static PyObject* _set_inputs(PyObject* self_pyobject, PyObject* args);
  static PyObject* _set_outputs(PyObject* self_pyobject, PyObject* args);
};

void HintGraph::_dealloc(PyObject *self_pyobject) {
  auto self = (Object *)self_pyobject;

  Py_XDECREF(self->name);
  Py_XDECREF(self);

  delete self->graph;

  Py_TYPE(self_pyobject)->tp_free(self_pyobject);
}

PyObject *HintGraph::_new(PyTypeObject *type, PyObject *args, PyObject *kwargs) {
  auto self = (Object *)type->tp_alloc(type, 0);
  if (self == nullptr) {
    return nullptr;
  }

  self->name = nullptr;
  self->graph = nullptr;

  return (PyObject *)self;
}

int HintGraph::_init(PyObject *self_pyobject, PyObject *args, PyObject *kwargs) {
  auto self = (Object *)self_pyobject;

  char *name;
  if (!PyArg_ParseTuple(args, "s", &name)) {
    return -1;
  }

  self->name = PyUnicode_FromString(name);
  self->graph = new ascir::Graph(name);

  return 0;
}

PyObject *HintGraph::_create_size(PyObject *self_pyobject, PyObject *args) {
  char *size_var_name = nullptr;
  if (!PyArg_ParseTuple(args, "s", &size_var_name)) {
    return nullptr;
  }

  auto self = (Object *)self_pyobject;
  auto new_size = self->graph->CreateSizeVar(size_var_name);
  if (new_size.id == ascir::ID_NONE) {
    return nullptr;
  }

  auto new_size_pyobject = SizeVar::_new(&SizeVar::Type, nullptr, nullptr);
  if (new_size_pyobject == nullptr) {
    return nullptr;
  }

  SizeVar::_init(new_size_pyobject, new_size.id, new_size.value, new_size.name.c_str(), ascir::SizeVar::TypeStr(new_size.type));

  Py_INCREF(new_size_pyobject);
  return new_size_pyobject;
}

PyObject *HintGraph::_create_axis(PyObject *self_pyobject, PyObject *args) {
  char* name;
  SizeVar::Object *size;
  if (!PyArg_ParseTuple(args, "sO!", &name, &SizeVar::Type, &size)) {
    return nullptr;
  }

  auto self = (Object *)self_pyobject;
  auto new_axis = self->graph->CreateAxis(name, ascir::SizeExpr({size->id}));

  auto axis_object = Axis::_new(&Axis::Type, nullptr, nullptr);
  if (axis_object == nullptr) {
    return nullptr;
  }
  Axis::_init(axis_object, new_axis.id, new_axis.size, new_axis.name.c_str(), new_axis.type);
  Py_INCREF(axis_object);
  return axis_object;
}

PyObject *HintGraph::_set_inputs(PyObject *self_pyobject, PyObject *args) {
  PyObject *inputs;
  if (!PyArg_ParseTuple(args, "O", &inputs)) {
    return nullptr;
  }

  std::vector<ge::Operator> input_ops;
  for (int i = 0; i < PyList_Size(inputs); i++) {
    auto op = PyList_GetItem(inputs, i);
    if (!PyObject_IsInstance(op, (PyObject*)&Operator::Type)) {
      return PyErr_Format(PyExc_ValueError, "Input %d is not an Operator", i);
    }

    input_ops.push_back(*((Operator::Object *)op)->op);
  }

  auto self = (Object *)self_pyobject;
  self->graph->SetInputs(input_ops);

  Py_RETURN_NONE;
}

PyObject *HintGraph::_set_outputs(PyObject *self_pyobject, PyObject *args) {
  PyObject *outputs;
  if (!PyArg_ParseTuple(args, "O", &outputs)) {
    return nullptr;
  }

  std::vector<ge::Operator> output_ops;
  for (int i = 0; i < PyList_Size(outputs); i++) {
    auto op = PyList_GetItem(outputs, i);
    if (!PyObject_IsInstance(op, (PyObject*)&Operator::Type)) {
      return PyErr_Format(PyExc_ValueError, "Output %d is not an Operator", i);
    }

    output_ops.push_back(*((Operator::Object *)op)->op);
  }

  auto self = (Object *)self_pyobject;
  self->graph->SetOutputs(output_ops);

  Py_RETURN_NONE;
}

PyMemberDef HintGraph::Members[] = {
    {"name", T_OBJECT_EX, offsetof(HintGraph::Object, name), 0, NULL},
    {NULL}
};

PyMethodDef HintGraph::Methods[] = {
    {"create_size", (PyCFunction)HintGraph::_create_size, METH_VARARGS, "Create a size variable"},
    {"create_axis", (PyCFunction)HintGraph::_create_axis, METH_VARARGS, "Create an axis"},
    {"set_inputs", (PyCFunction)HintGraph::_set_inputs, METH_VARARGS, "Set graph inputs"},
    {"set_outputs", (PyCFunction)HintGraph::_set_outputs, METH_VARARGS, "Set graph outputs"},
    {NULL}
};

PyTypeObject HintGraph::Type = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "HintGraph",
    .tp_basicsize = sizeof(HintGraph::Object),
    .tp_itemsize = 0,
    .tp_dealloc = HintGraph::_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_doc = "HintGraph object",
    .tp_methods = HintGraph::Methods,
    .tp_members = HintGraph::Members,
    .tp_init = HintGraph::_init,
    .tp_new = HintGraph::_new,
    };
};  // namespace pyascir


static PyModuleDef GraphModule = {
    PyModuleDef_HEAD_INIT,
    .m_name = "graph",
    .m_doc = "Graph module",
    .m_size = -1,
};

PyMODINIT_FUNC PyInit_graph(void) {
    PyObject *m;
    m = PyModule_Create(&GraphModule);
    if (m == NULL) {
        return NULL;
    }
    return m;
};

static PyObject *UtilsDebugStr(PyObject *self_pyobject, PyObject *args) {
    PyObject *graph_object;
    if (!PyArg_ParseTuple(args, "O", &graph_object)) {
        return NULL;
    }

    auto graph = (pyascir::HintGraph::Object *)graph_object;
    auto debug_str = ascir::utils::DebugStr(*graph->graph);
    return PyUnicode_FromString(debug_str.c_str());
}

static PyObject *UtilsDumpGraph(PyObject *self_pyobject, PyObject *args) {
  Py_RETURN_NONE;
}

static PyMethodDef UtilsMethods[] = {
    {"debug_str", (PyCFunction)UtilsDebugStr, METH_VARARGS, "Get graph debug string"},
    {"dump", (PyCFunction)UtilsDumpGraph, METH_VARARGS, "Dump graph"},
    {NULL}
};

static PyModuleDef UtilsModule = {
    PyModuleDef_HEAD_INIT,
    .m_name = "utils",
    .m_doc = "Utils module",
    .m_size = -1,
    .m_methods = UtilsMethods,
};

static PyModuleDef OpsModule = {
    PyModuleDef_HEAD_INIT,
    .m_name = "ops",
    .m_doc = "Operators that ASCIR supports",
    .m_size = -1,
};

static PyModuleDef AscirModule = {
    PyModuleDef_HEAD_INIT,
    .m_name = "ascir",
    .m_doc = "AscendC IR",
    .m_size = -1,
};

static PyModuleDef DtypesModule = {
    PyModuleDef_HEAD_INIT,
    .m_name = "dtypes",
    .m_doc = "Data types",
    .m_size = -1,
};

PyMODINIT_FUNC PyInit_ascir(void) {
  PyObject *ascir_module = PyModule_Create(&AscirModule);
  if (ascir_module == NULL) {
    return nullptr;
  }

  PyObject *dtypes_module = PyModule_Create(&DtypesModule);
  if (dtypes_module == NULL) {
    return nullptr;
  }

  PyModule_AddObject(dtypes_module, "float32", PyLong_FromLong(ge::DT_FLOAT));
  PyModule_AddObject(dtypes_module, "float16", PyLong_FromLong(ge::DT_FLOAT16));
  PyModule_AddObject(ascir_module, "dtypes", dtypes_module);

  auto module_types = std::vector{
      std::pair{"SizeVar", &pyascir::SizeVar::Type},
      std::pair{"SizeExpr", &pyascir::SizeExpr::Type},
      std::pair{"Axis", &pyascir::Axis::Type},

      std::pair{"OperatorOutput", &pyascir::OpsOperatorOutput::Type},
      std::pair{"OpsOperatorAttr", &pyascir::OpsOperatorAttr::Type},
      std::pair{"OpsOperatorAttrSched", &pyascir::OpsOperatorAttrSched::Type},
      std::pair{"Operator", &pyascir::Operator::Type},

      std::pair{"HintGraph", &pyascir::HintGraph::Type},
  };
  for (auto [name, type] : module_types) {
    if (PyType_Ready(type) < 0) {
      return nullptr;
    }
    Py_INCREF(type);
    PyModule_AddObject(ascir_module, name, (PyObject*)type);
  }

  static auto utils_module = PyModule_Create(&UtilsModule);
  if (utils_module == nullptr) {
    return nullptr;
  }

  PyModule_AddObject(ascir_module, "utils", utils_module);

  static auto ops_module = PyModule_Create(&OpsModule);
  if (ops_module == nullptr) {
    return nullptr;
  }

  static PyTypeObject ops_operators[] = {
    pyascir::OpsOperator<ascir::ops::Data>::CreateTypeObject(),
    pyascir::OpsOperator<ascir::ops::Load>::CreateTypeObject(),
    pyascir::OpsOperator<ascir::ops::Abs>::CreateTypeObject(),
    pyascir::OpsOperator<ascir::ops::Store>::CreateTypeObject(),
  };
  for (auto &type : ops_operators) {
    if (PyType_Ready(&type) < 0) {
      return nullptr;
    }
    Py_INCREF(&type);
    PyModule_AddObject(ops_module, type.tp_name, (PyObject*)&type);
  }

  PyModule_AddObject(ascir_module, "ops", ops_module);
  return ascir_module;
}

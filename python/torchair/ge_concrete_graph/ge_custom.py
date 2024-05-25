from typing import Dict, Union, List, Optional, Tuple

_ListTypeMap = {
    "list.s": 0,
    "list.i": 2,
    "list.f": 3,
    "list.b": 4,
    "list.dt": 10
}


class _Attr:
    def __init__(self, value, field, cls, setter, getter):
        self.value = value
        self.field = field
        self.cls = cls
        self.setter = setter
        self.getter = getter
        self.list_type = None if self.field not in _ListTypeMap else _ListTypeMap[self.field]

    def _wrap(self, value):
        if isinstance(value, type(self)):
            if value.field != self.field:
                raise AssertionError(f"Type mismatch: {self.field} != {value.field}")
            return value
        value = self.value if value is None else value
        if value is None:
            raise AssertionError(f"Value cannot be None.")
        return _Attr(value, self.field, self.cls, self.setter, self.getter)

    def merge_to(self, obj):
        self.setter(obj, self.value)

    def get(self, obj):
        if self.list_type is None:
            if not obj.HasField(self.field):
                return None
        elif not obj.HasField('list') or obj.list.val_type != self.list_type:
            return None
        return self._wrap(self.getter(obj))

    def __call__(self, v):
        return self._wrap(v)

    def __repr__(self):
        return f"ge.attr.{self.cls}({repr(self.value)})"


def _make_attr_builder(field, setter=" = {}", getter="{}", list_type=None):
    set_command = f'obj.{field}{setter.format("value")}'
    if list_type is not None:
        set_command += f'\nobj.list.val_type = {list_type}'  # set list type
    attr_obj = f'obj.{field}'
    get_command = f'{getter.format(attr_obj)}'

    from torchair.ge_concrete_graph.ge_graph import trans_to_list_list_int
    from torchair.ge_concrete_graph.ge_graph import compat_as_bytes
    from torchair.ge_concrete_graph.ge_graph import compat_as_bytes_list

    used_function = {
        'trans_to_list_list_int': trans_to_list_list_int,
        'compat_as_bytes': compat_as_bytes,
        'compat_as_bytes_list': compat_as_bytes_list
    }

    def setter(obj, value):
        exec(set_command, used_function, locals())

    def getter(obj):
        return eval(get_command, used_function, locals())

    cls = None
    setter = setter

    return _Attr(None, field, cls, setter, getter)


def _make_list_attr_builder(field, setter=".extend({})", getter="{}"):
    list_type = None if field not in _ListTypeMap else _ListTypeMap[field]
    return _make_attr_builder(field, setter, getter, list_type=list_type)


class _AttrScope:
    Int = _make_attr_builder("i")
    Float = _make_attr_builder("f")
    Bool = _make_attr_builder("b")
    DataType = _make_attr_builder("dt")
    ListInt = _make_list_attr_builder("list.i")
    ListFloat = _make_list_attr_builder("list.f")
    ListBool = _make_list_attr_builder("list.b")
    ListDataType = _make_list_attr_builder("list.dt")

    Str = _make_attr_builder("s", " = compat_as_bytes({})", "{}.decode()")
    ListStr = _make_list_attr_builder("list.s", ".extend(compat_as_bytes_list({}))", "[s.decode() for s in {}]")

    ListListInt = _make_attr_builder("list_list_int", ".CopyFrom(trans_to_list_list_int({}))",
                                     "[[x for x in v.list_i] for v in {}.list_list_i]")
    ListListFloat = _make_attr_builder("list_list_float", ".CopyFrom(trans_to_list_list_float({}))",
                                       "[[x for x in v.list_f] for v in {}.list_list_f]")


for cls_name, builder in vars(_AttrScope).items():
    if isinstance(builder, _Attr):
        builder.cls = cls_name


def custom_op(op_type: str, *, inputs: Dict[str, Optional[Union['Tensor', List['Tensor']]]],
              outputs: List[Union[str, Tuple[str, int]]], attrs: Optional[Dict[str, _Attr]] = None,
              node_name: Optional[str] = None):
    from torchair.ge_concrete_graph.ge_graph import get_default_ge_graph, next_unique_name
    from torchair.ge_concrete_graph.ge_graph import Tensor
    from torchair.ge_concrete_graph.ge_graph import get_invalid_desc

    op = get_default_ge_graph().op.add()
    op.type = op_type
    op.name = next_unique_name(node_name, op_type)

    for name, tensor in inputs.items():
        if isinstance(tensor, Tensor):
            op.input.append(tensor.tensor)
            op.input_desc.append(tensor.desc)
            op.input_desc[-1].name = name
        elif isinstance(tensor, (list, tuple)):
            for i, t in enumerate(tensor):
                op.input.append(t.tensor)
                op.input_desc.append(t.desc)
                op.input_desc[-1].name = f"{name}{i}"
        elif tensor is None:
            op.input_desc.add().name = name
            op.input_desc[-1].CopyFrom(get_invalid_desc())
        else:
            raise AssertionError(f"Invalid input type:{type(tensor)} for custom op.")

    if attrs is not None:
        for k, v in attrs.items():
            if not isinstance(v, _Attr):
                raise AssertionError(f"Invalid attr type:{type(attr)} for custom op.")
            v.merge_to(op.attr[k])

    result = []
    index = 0
    for output in outputs:
        if isinstance(output, str):
            op.output_desc.add().name = output
            result.append(Tensor(op, index))
            index += 1
        elif isinstance(output, (tuple, list, set)):
            result.append([])
            for i in range(output[1]):
                op.output_desc.add().name = f"{output[0]}{i}"
                result[-1].append(Tensor(op, index))
                index += 1

    return tuple(result) if len(result) > 1 else result[0]


attr = _AttrScope()

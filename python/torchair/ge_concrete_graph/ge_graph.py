from torchair._ge_concrete_graph.ge_graph import Tensor as _Tenosr
from torchair._ge_concrete_graph.ge_graph import TensorSpec as _TensorSpec
from torchair._ge_concrete_graph.ge_graph import DataType as  _DataType
from torchair._ge_concrete_graph.ge_graph import TensorType as _TensorType
from torchair._ge_concrete_graph.ge_graph import get_default_ge_graph as _get_default_ge_graph
from torchair._ge_concrete_graph.ge_graph import next_unique_name as _next_unique_name
from torchair._ge_concrete_graph.ge_graph import compat_as_bytes as _compat_as_bytes
from torchair._ge_concrete_graph.ge_graph import compat_as_bytes_list as _compat_as_bytes_list
from torchair._ge_concrete_graph.ge_graph import auto_convert_to_tensor as _auto_convert_to_tensor
from torchair._ge_concrete_graph.ge_graph import trans_to_list_list_int as _trans_to_list_list_int
from torchair._ge_concrete_graph.ge_graph import trans_to_list_list_float as _trans_to_list_list_float
from torchair._ge_concrete_graph.ge_graph import get_invalid_desc as _get_invalid_desc

__all__ = ["Tensor", "TensorSpec", "DataType", "TensorType", "get_default_ge_graph", "next_unique_name",\
           "compat_as_bytes", "compat_as_bytes_list", "auto_convert_to_tensor", "trans_to_list_list_int",\
           "trans_to_list_list_float", "get_invalid_desc"]


class Tensor(_Tenosr):
    pass


class TensorSpec(_TensorSpec):
    pass


class DataType(_DataType):
    pass


class TensorType(_TensorType):
    pass


def get_default_ge_graph():
    return _get_default_ge_graph()


def next_unique_name(name: str, op: str):
    return _next_unique_name(name, op)


def compat_as_bytes(bytes_or_text, encoding='utf-8'):
    return _compat_as_bytes(bytes_or_text, encoding)


def compat_as_bytes_list(bytes_or_text, encoding='utf-8'):
    return _compat_as_bytes_list(bytes_or_text, encoding)


def auto_convert_to_tensor(inputs_dynamic, inputs_optional, *, inputs_tensor_type=None):
    return _auto_convert_to_tensor(inputs_dynamic, inputs_optional, inputs_tensor_type=inputs_tensor_type)


def trans_to_list_list_int(lli):
    return _trans_to_list_list_int(lli)


def trans_to_list_list_float(llf):
    return _trans_to_list_list_float(llf)


def get_invalid_desc():
    return _get_invalid_desc()

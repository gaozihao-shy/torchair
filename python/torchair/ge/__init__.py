from typing import Any
from enum import Enum
from abc import abstractmethod


from torchair.ge.ge_custom import custom_op
# from torchair.ge import  Tensor
# from . import base_class
from . import attr


__all__ = ["custom_op", "Const", "Cast", "DataType", "Format", "Tensor", "TensorSpec"]


class Tensor():
    @abstractmethod
    def __init__(self):
        ...

    @abstractmethod
    def index(self):
        ...

    @abstractmethod
    def dtype():
        ...

    @abstractmethod
    def rank():
        ...


class TensorSpec():
    @abstractmethod
    def __init__(self):
        ...

    @abstractmethod
    def dtype():
        ...

    @abstractmethod
    def rank():
        ...

    @abstractmethod
    def size():
        ...


class Format(Enum):
    FORMAT_UNDEFINED = -1
    FORMAT_NCHW = 0
    FORMAT_NHWC = 1
    FORMAT_ND = 2
    FORMAT_NC1HWC0 = 3
    FORMAT_FRACTAL_Z = 4
    FORMAT_NC1HWC0_C04 = 12
    FORMAT_HWCN = 16
    FORMAT_NDHWC = 27
    FORMAT_FRACTAL_NZ = 29
    FORMAT_NCDHW = 30
    FORMAT_NDC1HWC0 = 32
    FORMAT_FRACTAL_Z_3D = 33
    FORMAT_NC = 35
    FORMAT_NCL = 47


class DataType:
    DT_FLOAT = 0            # float type
    DT_FLOAT16 = 1          # fp16 type
    DT_INT8 = 2             # int8 type
    DT_INT16 = 6            # int16 type
    DT_UINT16 = 7           # uint16 type
    DT_UINT8 = 4            # uint8 type
    DT_INT32 = 3            #
    DT_INT64 = 9            # int64 type
    DT_UINT32 = 8           # unsigned int32
    DT_UINT64 = 10          # unsigned int64
    DT_BOOL = 12            # bool type
    DT_DOUBLE = 11          # double type
    DT_STRING = 13          # string type
    DT_DUAL_SUB_INT8 = 14   # dual output int8 type
    DT_DUAL_SUB_UINT8 = 15  # dual output uint8 type
    DT_COMPLEX64 = 16       # complex64 type
    DT_COMPLEX128 = 17      # complex128 type
    DT_QINT8 = 18           # qint8 type
    DT_QINT16 = 19          # qint16 type
    DT_QINT32 = 20          # qint32 type
    DT_QUINT8 = 21          # quint8 type
    DT_QUINT16 = 22         # quint16 type
    DT_RESOURCE = 23        # resource type
    DT_STRING_REF = 24      # string ref type
    DT_DUAL = 25            # dual output type
    DT_VARIANT = 26         # dt_variant type
    DT_BF16 = 27            # bf16 type
    # Used to indicate a DataType field has not been set.
    DT_UNDEFINED = 28
    DT_INT4 = 29            # int4 type
    DT_UINT1 = 30           # uint1 type
    DT_INT2 = 31            # int2 type
    DT_UINT2 = 32           # uint2 type
    DT_COMPLEX32 = 33       # complex64 type
    DT_MAX = 34             # Mark the boundaries of data types


def Const(v: Any, dtype: int = None, node_name=None, readable=True):
    from torchair._ge_concrete_graph.ge_graph import Const as _Const
    return _Const(v=v, dtype=dtype, node_name=node_name, readable=readable)


def Cast(x: Tensor, *, dst_type: int, dependencies=[], node_name=None):
    from torchair._ge_concrete_graph.ge_graph import Cast as _Cast
    return _Cast(x=x, dst_type=dst_type, dependencies=dependencies, node_name=node_name)



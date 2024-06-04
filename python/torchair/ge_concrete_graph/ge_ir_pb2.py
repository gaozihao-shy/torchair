from torchair._ge_concrete_graph.ge_ir_pb2 import GraphDef as _GraphDef
from torchair._ge_concrete_graph.ge_ir_pb2 import OpDef as _OpDef
from torchair._ge_concrete_graph.ge_ir_pb2 import TensorDescriptor as _TensorDescriptor
from torchair._ge_concrete_graph.ge_ir_pb2 import TensorDef as _TensorDef

__all__ = ["GraphDef", "OpDef", "TensorDescriptor", "TensorDef"]


GraphDef = _GraphDef
OpDef = _OpDef
TensorDescriptor = _TensorDescriptor
TensorDef = _TensorDef

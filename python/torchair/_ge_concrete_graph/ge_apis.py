from typing import Any, Dict, List, Tuple, Union, Callable, Optional

from torchair._ge_concrete_graph.ge_ir_pb2 import GraphDef, OpDef, TensorDescriptor, TensorDef
from torchair._ge_concrete_graph.ge_ir_pb2 import DataType as ProtoDataType
from torchair.ge.ge_graph import _get_default_ge_graph, _next_unique_name
from torchair.ge.ge_graph import _auto_convert_to_tensor as auto_convert_to_tensor
from torchair.ge.ge_graph import Const, Cast
from torchair.ge.ge_graph import _Tensor as Tensor
from torchair.ge.ge_graph import _Data as Data
from torchair._ge_concrete_graph.auto_generated_ge_raw_ops import *
from torchair._ge_concrete_graph.dynamic_output_ops import *


@auto_convert_to_tensor([], [])
def NetOutput(inputs: List[Tensor], name=None) -> Tensor:
    op = _get_default_ge_graph().op.add()
    op.type = "NetOutput"
    op.name = _next_unique_name(name, "NetOutput")
    for i, input in enumerate(inputs):
        op.input.append(input.tensor)
        op.input_desc.append(input.desc)
        op.input_desc[-1].name = f"input{i}"
    return

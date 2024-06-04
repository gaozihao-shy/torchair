from typing import Any, Union
import torch

from torchair._ge_concrete_graph.utils import dtype_promote as _dtype_promote
from torchair._ge_concrete_graph.ge_graph import DataType

__all__ = ["dtype_promote"]


def dtype_promote(*tensors: Any, target_dtype: Union[torch.dtype, DataType]) -> Any:
    return _dtype_promote(tensors, target_dtype)

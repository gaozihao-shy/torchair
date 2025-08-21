from typing import (
    Any,
    Callable,
    ContextManager,
    Iterator,
    List,
    Literal,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
    Union,
    overload,
)

import torch
from torchair._ge_concrete_graph import ge_apis as ge
from torchair._ge_concrete_graph.fx2ge_converter import declare_supported, register_fx_node_ge_converter
from torchair.ge._ge_graph import Tensor, TensorSpec
from torchair._ge_concrete_graph.supported_declaration import I8, Support


@declare_supported([
    Support(I8(1024),
            sync_group_size=1,
            execute_mode=1)
])

@register_fx_node_ge_converter(torch.ops.npu.ffn_worker_scheduler.default)
def conveter_npu_ffn_worker_scheduler(
    schedule_context: Tensor,
    *,
    sync_group_size: int = 1,
    execute_mode: int = 1,
    meta_outputs: TensorSpec = None,
):
    """NB: npu::ffn_worker_scheduler(Tensor schedule_context, *, sync_group_size=1,
    Texecute_mode=1) -> Tensor
    """
    # inplace op same with scatter_update.py
    # TODO now tensor move can't be optimized, so remove it temporarily
    # copy = ge.TensorMove(schedule_context)
    return ge.FfnWorkerScheduler(
        schedule_context,
        # copy,
        sync_group_size=sync_group_size, execute_mode=execute_mode
    )

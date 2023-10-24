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
from torch import Generator, contiguous_format, inf, strided
from torch.types import Device, Number, SymInt, _bool, _complex, _device, _dtype, _float, _int, _layout, _qscheme, _size
from torchair.ge_concrete_graph import ge_apis as ge
from torchair.ge_concrete_graph.fx2ge_converter import declare_supported, register_fx_node_ge_converter
from torchair.ge_concrete_graph.ge_graph import Tensor, TensorSpec
from torchair.ge_concrete_graph.supported_declaration import _TypedTensor, F32, F16, F64, I32, I16, I64, I8, U8, BOOL, \
    Support
from torchair.ge_concrete_graph.ge_converter.experimental.hcom_allreduce import normalize_optype

# 写不了UT， 只能ST看护
@register_fx_node_ge_converter(torch.ops.c10d_functional.all_reduce.default)
def convert_c10d_functional_all_reduce(
    self: Tensor,
    reduce_type: str,
    tag: str,
    ranklist: List,
    groupsize: int,
    *,
    out: Tensor = None,
    meta_outputs: Any = None,
):
    # 等torch_npu新接口上线，使用上面的分支
    if 1:
        rank = torch.distributed.get_rank()
        pg = torch.distributed.distributed_c10d._find_pg_by_ranks_and_tag(tag, ranklist)
        hcom_name = pg._get_backend(torch.device("npu")).get_hccl_comm_name(rank) # 新增接口
        y = ge.HcomAllReduce(self, reduction=normalize_optype(reduce_type), group=hcom_name, fusion=0)
        y._node.attr["ranklist"].list.i.extend(ranklist)
        return y
    else:
        from torch.distributed.distributed_c10d import _world
        rank = torch.distributed.get_rank()
        ranklist = torch.distributed.get_process_group_ranks(_world.default_pg)
        y = ge.HcomAllReduce(self, reduction=normalize_optype(reduce_type), group="hccl_world_group", fusion=0)
        y._node.attr["ranklist"].list.i.extend(ranklist)
        try:
            hcom_info = _world.default_pg._get_backend(torch.device("npu")).get_hccl_comm(rank)
        except:
            pass
        else:
            y._node.attr["comm"].i = hcom_info
        return y


@register_fx_node_ge_converter(torch.ops.c10d_functional.reduce_scatter_tensor.default)
def convert_c10d_functional_reduce_scatter_tensor(
    self: Tensor,
    reduce_type: str,
    tag: str,
    ranklist: List,
    groupsize: int,
    *,
    out: Tensor = None,
    meta_outputs: Any = None,
):

    if 1:
        rank = torch.distributed.get_rank()
        pg = torch.distributed.distributed_c10d._find_pg_by_ranks_and_tag(tag, ranklist)
        ranksize = len(ranklist)
        hcom_name = pg._get_backend(torch.device("npu")).get_hccl_comm_name(rank) # 新增接口
        return ge.HcomReduceScatter(self, reduction=normalize_optype(reduce_type), group=hcom_name, rank_size=ranksize)
    else:
        from torch.distributed.distributed_c10d import _world
        rank = torch.distributed.get_rank()
        ranklist = torch.distributed.get_process_group_ranks(_world.default_pg)
        ranksize = len(ranklist)
        y = ge.HcomReduceScatter(self, reduction=normalize_optype(reduce_type), group="hccl_world_group", rank_size=ranksize)
        y._node.attr["ranklist"].list.i.extend(ranklist)
        try:
            hcom_info = _world.default_pg._get_backend(torch.device("npu")).get_hccl_comm(rank)
        except:
            pass
        else:
            y._node.attr["comm"].i = hcom_info
        return y


@register_fx_node_ge_converter(torch.ops.c10d_functional.wait_tensor.default)
def convert_c10d_functional_wait_tensor(
    self: Tensor,
    *,
    out: Tensor = None,
    meta_outputs: Any = None,
):

    return ge.Identity(self)
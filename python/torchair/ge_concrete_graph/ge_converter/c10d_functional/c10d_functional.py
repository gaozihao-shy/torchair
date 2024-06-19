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
import torch.distributed._functional_collectives
from torchair.ge_concrete_graph import ge_apis as ge
from torchair.ge_concrete_graph.fx2ge_converter import declare_supported, register_fx_node_ge_converter
from torchair.ge_concrete_graph.ge_graph import Tensor, TensorSpec, DataType, get_default_ge_graph
from torchair.ge_concrete_graph.supported_declaration import _TypedTensor, F32, F16, F64, I32, I16, I64, I8, U8, BOOL, \
    Support
from torchair.core.utils import logger
from torchair.ge_concrete_graph.utils import normalize_reduceop_type, dtype_promote


try:
    ALL_TO_ALL_SINGLE = torch.ops.c10d_functional.all_to_all_single.default
except Exception:
    ALL_TO_ALL_SINGLE = None


@register_fx_node_ge_converter(torch.ops.c10d_functional.all_reduce.default)
def convert_c10d_functional_all_reduce(
    self: Tensor,
    reduce_type: str,
    tag: str,
    rank_list: List,
    group_size: int,
    *,
    out: Tensor = None,
    meta_outputs: Any = None,
):
    rank = torch.distributed.get_rank()
    pg = torch.distributed.distributed_c10d._find_or_create_pg_by_ranks_and_tag(tag, rank_list, group_size)
    device = torch.distributed.distributed_c10d._get_pg_default_device(pg)
    full_name_tag = torch.distributed.distributed_c10d._world.pg_to_tag[pg]
    if device.type == "cpu":
        group_name = f"tag:{full_name_tag};rank_list:{','.join(str(i) for i in rank_list)};group_size:{group_size}"
        y = ge.HcomAllReduce(self, reduction=normalize_reduceop_type(reduce_type),
                             group=group_name, fusion=0)
        get_default_ge_graph().record_process_group(group_name, (full_name_tag, rank_list, group_size))
    elif device.type == "npu":
        hcom_name = pg._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
        y = ge.HcomAllReduce(self, reduction=normalize_reduceop_type(reduce_type),
                             group=hcom_name, fusion=0)
    else:
        raise ValueError("The initialized aggregate communication backend is not a CPU or NPU.")
    return y


@register_fx_node_ge_converter(torch.ops.c10d_functional.reduce_scatter_tensor.default)
def convert_c10d_functional_reduce_scatter_tensor(
    self: Tensor,
    reduce_type: str,
    tag: str,
    rank_list: List,
    group_size: int,
    *,
    out: Tensor = None,
    meta_outputs: Any = None,
):
    rank = torch.distributed.get_rank()
    pg = torch.distributed.distributed_c10d._find_or_create_pg_by_ranks_and_tag(tag, rank_list, group_size)
    device = torch.distributed.distributed_c10d._get_pg_default_device(pg)
    full_name_tag = torch.distributed.distributed_c10d._world.pg_to_tag[pg]
    if device.type == "cpu":
        group_name = f"tag:{full_name_tag};rank_list:{','.join(str(i) for i in rank_list)};group_size:{group_size}"
        y = ge.HcomReduceScatter(self, reduction=normalize_reduceop_type(reduce_type),
                                 group=group_name, rank_size=group_size)
        get_default_ge_graph().record_process_group(group_name, (full_name_tag, rank_list, group_size))
    elif device.type == "npu":
        hcom_name = pg._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
        y = ge.HcomReduceScatter(self, reduction=normalize_reduceop_type(reduce_type),
                                 group=hcom_name, rank_size=group_size)
    else:
        raise ValueError("The initialized aggregate communication backend is not a CPU or NPU.")
    return y


@register_fx_node_ge_converter(torch.ops.c10d_functional.all_gather_into_tensor.default)
def convert_c10d_functional_all_gather_into_tensor(
    self: Tensor,
    tag: str,
    rank_list: List,
    group_size: int,
    *,
    out: Tensor = None,
    meta_outputs: Any = None,
):
    rank = torch.distributed.get_rank()
    pg = torch.distributed.distributed_c10d._find_or_create_pg_by_ranks_and_tag(tag, rank_list, group_size)
    device = torch.distributed.distributed_c10d._get_pg_default_device(pg)
    full_name_tag = torch.distributed.distributed_c10d._world.pg_to_tag[pg]
    if device.type == "cpu":
        group_name = f"tag:{full_name_tag};rank_list:{','.join(str(i) for i in rank_list)};group_size:{group_size}"
        y = ge.HcomAllGather(self, group=group_name, rank_size=group_size)
        get_default_ge_graph().record_process_group(group_name, (full_name_tag, rank_list, group_size))
    elif device.type == "npu":
        hcom_name = pg._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
        y = ge.HcomAllGather(self, group=hcom_name, rank_size=group_size)
    else:
        raise ValueError("The initialized aggregate communication backend is not a CPU or NPU.")
    return y


@register_fx_node_ge_converter(ALL_TO_ALL_SINGLE)
def convert_c10d_functional_all_to_all_single(
    input_tensor: Tensor,
    output_split_sizes: Optional[List[int]],
    input_split_sizes: Optional[List[int]],
    tag: str,
    rank_list: List,
    group_size: int,
    *,
    out: Tensor = None,
    meta_outputs: Any = None,
):
    rank = torch.distributed.get_rank()
    pg = torch.distributed.distributed_c10d._find_or_create_pg_by_ranks_and_tag(tag, rank_list, group_size)
    device = torch.distributed.distributed_c10d._get_pg_default_device(pg)
    full_name_tag = torch.distributed.distributed_c10d._world.pg_to_tag[pg]
    if input_split_sizes is None and output_split_sizes is None:
        input_split_sizes = []
        output_split_sizes = []
        spilt_size = input_tensor.get_numel() // group_size
        for i in range(group_size):
            input_split_sizes.append(spilt_size)
            output_split_sizes.append(spilt_size)

    send_counts = []
    recv_counts = []
    send_displacements = [0]
    recv_displacements = [0]
    if len(input_split_sizes) != len(output_split_sizes):
        raise AssertionError
    for i, split_size in enumerate(input_split_sizes):
        send_counts.append(split_size)
        if i > 0:
            send_displacements.append(send_displacements[i - 1] + send_counts[i - 1])

    for i, split_size in enumerate(output_split_sizes):
        recv_counts.append(split_size)
        if i > 0:
            recv_displacements.append(recv_displacements[i - 1] + recv_counts[i - 1])
        
    send_counts, send_displacements, recv_counts, recv_displacements = dtype_promote(send_counts, 
        send_displacements, recv_counts, recv_displacements, target_dtype=DataType.DT_INT64)
            
    if device.type == "cpu":
        group_name = f"tag:{full_name_tag};rank_list:{','.join(str(i) for i in rank_list)};group_size:{group_size}"
        y = ge.HcomAllToAllV(send_data=input_tensor, send_counts=send_counts, send_displacements=send_displacements,
                             recv_counts=recv_counts, recv_displacements=recv_displacements, group=group_name)
        get_default_ge_graph().record_process_group(group_name, (full_name_tag, rank_list, group_size))
    elif device.type == "npu":
        hcom_name = pg._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
        y = ge.HcomAllToAllV(send_data=input_tensor, send_counts=send_counts, send_displacements=send_displacements,
                             recv_counts=recv_counts, recv_displacements=recv_displacements, group=hcom_name)
    else:
        raise ValueError("The initialized aggregate communication backend is not a CPU or NPU.")
    output_tensor = ge.Reshape(y, shape=meta_outputs.size)
    return output_tensor
    

@register_fx_node_ge_converter(torch.ops.c10d_functional.wait_tensor.default)
def convert_c10d_functional_wait_tensor(
    self: Tensor,
    *,
    out: Tensor = None,
    meta_outputs: Any = None,
):
    return ge.Identity(self)

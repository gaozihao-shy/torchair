from typing import Any, Dict, Iterator, List, Optional, Tuple, Union, Callable
import torch
from torch.library import Library
import torch.distributed.distributed_c10d as c10d
from torchair.ge_concrete_graph.ge_graph import Tensor, DataType
from torchair.ge_concrete_graph import ge_apis as ge
from torchair.ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter
from torchair.ge_concrete_graph.utils import normalize_reduceop_type, dtype_promote
from torchair.core.utils import logger
from .hcom_allreduce import npu_define_lib

op_all_to_all_single = npu_define_lib.define(
    "all_to_all_single(Tensor input, SymInt[]? output_split_sizes, \
     SymInt[]? input_split_sizes, str tag, int[] ranks, int group_size) -> Tensor")

op_all_to_all = npu_define_lib.define(
    "all_to_all(Tensor[] input, str tag, int[] ranks, int group_size) -> Tensor[]")

def npu_all_to_all_single(
        input: torch.Tensor,
        output_split_sizes: Optional[List[int]],
        input_split_sizes: Optional[List[int]],
        tag: str,
        ranks: List[int],
        group_size: int,
):
    pg = c10d._find_or_create_pg_by_ranks_and_tag(tag, ranks, group_size)

    if output_split_sizes is not None:
        if input.dim() == 0:
            raise ValueError("Expected all_to_all_single input have at least 1 dim.")
        out_size = list(input.size())
        out_size[0] = sum(output_split_sizes)
        out_tensor = input.new_empty(out_size)
    else:
        out_tensor = input.new_empty(input.size())

    work = c10d.all_to_all_single(
        out_tensor, input, output_split_sizes=output_split_sizes,
        input_split_sizes=input_split_sizes, group=pg, async_op=False
    )
    return out_tensor

def npu_all_to_all_single_meta(
        input,
        output_split_sizes,
        input_split_sizes,
        tag,
        ranks,
        group_size
):
    if output_split_sizes is None:
        return input.new_empty(input.size())
    else:
        #TODO check 非负 2.3有接口，2.1暂未实现
        out_size = list(input.size())
        out_size[0] = sum(output_split_sizes)
        return input.new_empty(out_size)

def npu_all_to_all(
        input_tensor_list: List[torch.Tensor],
        tag: str,
        ranks: List[int],
        group_size: int,
):
    pg = c10d._find_or_create_pg_by_ranks_and_tag(tag, ranks, group_size)

    output_tensor_list = []
    for input_tensor in input_tensor_list:
        output_tensor_list.append(input_tensor.new_empty(input_tensor.size()))

    work = c10d.all_to_all(output_tensor_list, input_tensor_list, group=pg, async_op=False)

    return output_tensor_list

def npu_all_to_all_meta(
        input_tensor_list: List[torch.Tensor],
        tag: str,
        ranks: List[int],
        group_size: int,
):
    meta_output_list = []
    for input_tensor in input_tensor_list:
        meta_output_list.append(torch.empty_like(input_tensor))
    return meta_output_list

npu_define_lib.impl(op_all_to_all_single, npu_all_to_all_single, 'CPU')
npu_define_lib.impl(op_all_to_all_single, npu_all_to_all_single, 'PrivateUse1')
npu_define_lib.impl(op_all_to_all_single, npu_all_to_all_single_meta, 'Meta')

npu_define_lib.impl(op_all_to_all, npu_all_to_all, 'CPU')
npu_define_lib.impl(op_all_to_all, npu_all_to_all, 'PrivateUse1')
npu_define_lib.impl(op_all_to_all, npu_all_to_all_meta, 'Meta')

@register_fx_node_ge_converter(torch.ops.npu_define.all_to_all_single.default)
def convert_all_to_all_single(
    input: Tensor,
    output_split_sizes,
    input_split_sizes, # TODO标识类型
    tag: str,
    ranklist: List,
    group_size: int,
    *,
    out: Tensor = None,
    meta_outputs: Any = None,
):
    send_counts=[]
    send_displacements=[0]
    recv_counts=[]
    recv_displacements=[0]
    # TO DO:为了高性能等分场景使用hcomalltoall(约有10%的收益，待hccl补充hcomalltoall lowering)
    if input_split_sizes is None and output_split_sizes is None:
        input_split_sizes = []
        output_split_sizes = []
        # assert [0] % group_size == 0
        dims_0_tensor = ge.Gather(input_size, ge.Cast(0, dst_type=DataType.DT_INT64))
        spilt_size = ge.Div(dims_0_tensor, ge.Cast(group_size, dst_type=DataType.DT_INT64))
        for i in range(group_size):
            input_split_sizes.append(spilt_size)
            output_split_sizes.append(spilt_size)

    assert len(input_split_sizes) == len(output_split_sizes)
    input_size = len(input_split_sizes)
    for i in range(input_size):
        send_counts.append(input_split_sizes[i])
        if i > 0:
            send_displacements.append(send_displacements[i - 1] + send_counts[i - 1])
    
    output_size = len(output_split_sizes)
    for i in range(output_size):
        recv_counts.append(output_split_sizes[i])
        if i > 0:
            recv_displacements.append(recv_displacements[i - 1] + recv_counts[i - 1])

    send_counts, send_displacements, recv_counts, recv_displacements = dtype_promote(send_counts,
        send_displacements, recv_counts, recv_displacements, target_dtype=DataType.DT_INT64)
    
    rank = torch.distributed.get_rank()
    pg = c10d._find_or_create_pg_by_ranks_and_tag(tag, ranklist, group_size)
    device = torch.distributed.distributed_c10d._get_pg_default_device(pg)
    if device.type == "cpu":
        y = ge.HcomAllToAllV(send_data=input, send_counts=send_counts, send_displacements=send_displacements,
                             recv_counts=recv_counts, recv_displacements=recv_displacements, group=tag)
    elif device.type == "npu":
        hcom_name = pg._get_backend(device).get_hccl_comm_name(rank)
        y = ge.HcomAllToAllV(send_data=input, send_counts=send_counts, send_displacements=send_displacements,
                             recv_counts=recv_counts, recv_displacements=recv_displacements, group=hcom_name)
    else:
        raise ValueError("The initialized aggregate communication backend is not a CPU or NPU.")
    y._node.attr["ranklist"].list.i.extend(ranklist)
    return y

def npu_all_to_all_single_patch_dist(
        output,
        input,
        output_split_sizes=None,
        input_split_sizes=None,
        group=None,
        async_op=False,
):
    # TODO: split_size的check, 待确认check不能断图
    if group is None:
        group = c10d._world.default_pg
    ranklist = torch.distributed.get_process_group_ranks(group)
    tag = c10d._get_group_tag(group)
    npu_out = torch.ops.npu_define.all_to_all_single(input, output_split_sizes, input_split_sizes,
                                                     tag, ranklist, len(ranklist))
    output.copy_(npu_out)

def npu_all_to_all_patch_dist(
        output_tensor_list: List[torch.Tensor],
        input_tensor_list: List[torch.Tensor],
        group=None,
        async_op=False,
):
    if group is None:
        group = c10d._world.default_pg
    ranklist = torch.distributed.get_process_group_ranks(group)
    tag = c10d._get_group_tag(group)
    # TODO 校验所有input\output tensor在同一个device上？output_tensor_list和input_tensor_list len相同？
    npu_out_list = torch.ops.npu_define.all_to_all(input_tensor_list, tag, ranklist, len(ranklist))
    if len(npu_out_list) != len(output_tensor_list):
        raise ValueError(f'The expect npu_out_list len {len(output_tensor_list)}, but got {len(npu_out_list)}.')
    
    for i in range(len(output_tensor_list)):
        output_tensor_list[i].copy_(npu_out_list[i])


@register_fx_node_ge_converter(torch.ops.npu_define.all_to_all.default)
def convert_all_to_all(
    input_tensor_list: List[torch.Tensor],
    tag: str,
    ranklist: List,
    group_size: int,
    *,
    out: Tensor = None,
    meta_outputs: Any = None,
):
    send_counts=[]
    send_displacements=[0]
    recv_counts=[]
    recv_displacements=[0]
    # TODO:不传split_size的校验、生成，以及为了高性能使用hcomalltoall IR

    input_shape_list = []
    output_split_sizes = []
    input_split_sizes = []
    for i in range(len(input_tensor_list)):
        # input_split_sizes.append(input_tensor_list[i].numel()) # 动态shape无法实现
        # output_split_sizes.append(input_tensor_list[i].numel())
        input_shape_list.append(ge.Shape(input_tensor_list[i]))
        input_split_sizes.append(1) # 动态shape无法实现
        output_split_sizes.append(1)

    input_size = len(input_split_sizes)
    for i in range(input_size):
        send_counts.append(input_split_sizes[i])
        if i > 0:
            send_displacements.append(send_displacements[i - 1] + send_counts[i - 1])
    
    output_size = len(output_split_sizes)
    for i in range(output_size):
        recv_counts.append(output_split_sizes[i])
        if i > 0:
            recv_displacements.append(recv_displacements[i - 1] + recv_counts[i - 1])

    send_counts, send_displacements, recv_counts, recv_displacements = dtype_promote(send_counts,
        send_displacements, recv_counts, recv_displacements, target_dtype=DataType.DT_INT64)

    flattened_input_list = []
    for input_tensor in input_tensor_list:
        # flattened_input_list.append(ge.Reshape(input_tensor, {ge.Size(input_tensor), 1}))
        # flattened_input_list.append(ge.Reshape(input_tensor, -1))
        flattened_input_list.append(ge.Flatten(input_tensor))
    
    input = ge.ConcatV2(flattened_input_list, concat_dim=0, N=len(flattened_input_list))

    rank = torch.distributed.get_rank()
    pg = c10d._find_or_create_pg_by_ranks_and_tag(tag, ranklist, group_size)
    device = torch.distributed.distributed_c10d._get_pg_default_device(pg)
    if device.type == "cpu":
        y = ge.HcomAllToAllV(send_data=input, send_counts=send_counts, send_displacements=send_displacements,
                             recv_counts=recv_counts, recv_displacements=recv_displacements, group=tag)
    elif device.type == "npu":
        hcom_name = pg._get_backend(device).get_hccl_comm_name(rank)
        y = ge.HcomAllToAllV(send_data=input, send_counts=send_counts, send_displacements=send_displacements,
                             recv_counts=recv_counts, recv_displacements=recv_displacements, group=hcom_name)
    else:
        raise ValueError("The initialized aggregate communication backend is not a CPU or NPU.")
    y._node.attr["ranklist"].list.i.extend(ranklist)
    output_results = ge.SplitV(y, recv_counts, split_dim=0, num_split=len(input_tensor_list))
    # TODO: reshape 回来
    return output_results


torch.distributed.all_to_all_single = npu_all_to_all_single_patch_dist
torch.distributed.all_to_all = npu_all_to_all_patch_dist

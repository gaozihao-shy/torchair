from typing import Any, Dict, Iterator, List, Optional, Tuple, Union, Callable
import torch
from torch.library import Library
from torch._decomp import register_decomposition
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

op_all_to_all_single_npu_affine = npu_define_lib.define(
    "all_to_all_single_npu_affine(Tensor input, SymInt[] output_split_sizes, \
     SymInt[] input_split_sizes, SymInt[] send_counts, SymInt[] send_displacements, SymInt[] recv_counts,\
     SymInt[] recv_displacements, str tag, int[] ranks, int group_size) -> Tensor")


@register_decomposition(torch.ops.npu_define.all_to_all_single)
def all_to_all_single_decomposition(
    input: torch.Tensor,
    output_split_sizes: Optional[List[int]],
    input_split_sizes: Optional[List[int]],
    tag: str,
    ranks: List[int],
    group_size: int,
):
    if input_split_sizes is None and output_split_sizes is None:
        input_split_sizes = []
        output_split_sizes = []
        spilt_size = input.numel() // group_size
        for i in range(group_size):
            input_split_sizes.append(spilt_size)
            output_split_sizes.append(spilt_size)

    send_counts = []
    recv_counts = []
    send_displacements = [0]
    recv_displacements = [0]
    assert len(input_split_sizes) == len(output_split_sizes)
    for i in range(len(input_split_sizes)):
        send_counts.append(input_split_sizes[i])
        if i > 0:
            send_displacements.append(send_displacements[i - 1] + send_counts[i - 1])

    for i in range(len(output_split_sizes)):
        recv_counts.append(output_split_sizes[i])
        if i > 0:
            recv_displacements.append(recv_displacements[i - 1] + recv_counts[i - 1])

    return torch.ops.npu_define.all_to_all_single_npu_affine(input, output_split_sizes, input_split_sizes,
        send_counts, send_displacements, recv_counts, recv_displacements, tag, ranks, group_size)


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
        # TO DO check 非负,且不能影响符号化 2.3有接口，2.1暂未实现 后期对接官方算子 临时方案先不实现了
        out_size = list(input.size())
        out_size[0] = sum(output_split_sizes)
        return input.new_empty(out_size)


npu_define_lib.impl(op_all_to_all_single, npu_all_to_all_single, 'CPU')
npu_define_lib.impl(op_all_to_all_single, npu_all_to_all_single, 'PrivateUse1')
npu_define_lib.impl(op_all_to_all_single, npu_all_to_all_single_meta, 'Meta')


def npu_all_to_all_single_npu_affine_meta(
    input: Tensor,
    output_split_sizes: List[int],
    input_split_sizes: List[int],
    send_counts: List[int],
    send_displacements: List[int],
    recv_counts: List[int],
    recv_displacements: List[int],
    tag: str,
    ranklist: List,
    group_size: int,
):
    out_size = list(input.size())
    out_size[0] = sum(output_split_sizes)
    return input.new_empty(out_size)


npu_define_lib.impl(op_all_to_all_single_npu_affine, npu_all_to_all_single_npu_affine_meta, 'Meta')


@register_fx_node_ge_converter(torch.ops.npu_define.all_to_all_single_npu_affine.default)
def convert_all_to_all_single_npu_affine(
    input: Tensor,
    output_split_sizes,
    input_split_sizes,
    send_counts: Union[Tensor, List[int]],
    send_displacements: Union[Tensor, List[int]],
    recv_counts: Union[Tensor, List[int]],
    recv_displacements: Union[Tensor, List[int]],
    tag: str,
    ranklist: List,
    group_size: int,
    *,
    out: Tensor = None,
    meta_outputs: Any = None,
):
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
    c10d._check_single_tensor(output, "output")
    c10d._check_single_tensor(input, "input")
    c10d._ensure_all_tensors_same_dtype(output, input)

    if input.is_complex():
        input = torch.view_as_real(input)
    if output.is_complex():
        output = torch.view_as_real(output)

    if group is None:
        group = c10d._world.default_pg
    ranklist = torch.distributed.get_process_group_ranks(group)
    tag = c10d._get_group_tag(group)
    npu_out = torch.ops.npu_define.all_to_all_single(input, output_split_sizes, input_split_sizes,
                                                     tag, ranklist, len(ranklist))
    output.copy_(npu_out)


torch.distributed.all_to_all_single = npu_all_to_all_single_patch_dist

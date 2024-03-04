from typing import Any, Dict, Iterator, List, Optional, Tuple, Union, Callable
import warnings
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
import torchair.ge_concrete_graph.ge_converter.experimental.hcom_broadcast

op_allgather = npu_define_lib.define(
    "allgather(Tensor[] tensor_list,Tensor input, str tag, int[] ranks, int group_size) -> Tensor[]")

op_allgather_in_tensor = npu_define_lib.define(
    "allgather_in_tensor(Tensor out, Tensor input, str tag, int[] ranks, int group_size) -> Tensor")


def allgather_in_tensor_npu(
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        tag: str,
        ranks: List[int],
        group_size: int, ):
    pg = c10d._find_or_create_pg_by_ranks_and_tag(tag, ranks, group_size)
    work = c10d.all_gather_into_tensor(output_tensor, input_tensor, group=pg, async_op=False)
    return output_tensor


def allgather_in_tensor_meta(
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        tag: str,
        ranks: List[int],
        group_size: int, ):
    return output_tensor.new_empty(output_tensor.size())


def npu_allgather_in_tensor_patch_dist(output_tensor, input_tensor, group=None, async_op=False):
    if group is None:
        group = c10d._world.default_pg
    ranklist = torch.distributed.get_process_group_ranks(group)
    tag = c10d._get_group_tag(group)
    # 获取output的shape，把shape记录
    # output_tensor_size = output_tensor.size()
    size_ = len(ranklist)
    assert input_tensor.numel() * size_ == output_tensor.numel(), f'output tensor size must be equal to world_size times input tensor size.'
    output_tensor_tmp = output_tensor.new_empty(output_tensor.size())
    ops_output_tensor = torch.ops.npu_define.allgather_in_tensor(output_tensor_tmp, input_tensor, tag, ranklist, size_)
    # 最根据shape把返回值进行reshape成原输出格式
    output_tensor.copy_(ops_output_tensor)


npu_define_lib.impl(op_allgather_in_tensor, allgather_in_tensor_meta, 'Meta')
npu_define_lib.impl(op_allgather_in_tensor, allgather_in_tensor_npu, 'PrivateUse1')
torch.distributed.all_gather_into_tensor = npu_allgather_in_tensor_patch_dist


@register_fx_node_ge_converter(torch.ops.npu_define.allgather_in_tensor.default)
def conveter_allgather_in_tensor(
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        tag: str,
        ranklist,
        group_size: int,
        meta_outputs: Any = None,
):
    from torch.distributed.distributed_c10d import _world
    ranklist = torch.distributed.get_process_group_ranks(_world.default_pg)
    device = torch.distributed.distributed_c10d._get_pg_default_device(_world.default_pg)
    if device.type == "cpu":
        y = ge.HcomAllGather(input_tensor, rank_size=group_size, group="hccl_world_group", fusion=0)
        logger.debug(f'npu_define.allreduce convert in cpu export')
    elif device.type == "npu":
        rank = torch.distributed.get_rank()
        hcom_name = _world.default_pg._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
        y = ge.HcomAllGather(input_tensor, rank_size=group_size, group=hcom_name, fusion=0)
        logger.debug(f'npu_define.allreduce convert in npu export')
    else:
        raise ValueError("The initialized aggregate communication backend is not a CPU or NPU.")
    y._node.attr["ranklist"].list.i.extend(ranklist)
    return y


def allgather_npu(
        output_tensor_list: List[Tensor],
        intput: Tensor,
        tag: str,
        ranks: List[int],
        group_size: int, ):
    pg = c10d._find_or_create_pg_by_ranks_and_tag(tag, ranks, group_size)

    # npu_output_tensor_list = []
    # for i, output_tensor in enumerate(output_tensor_list):
    #     npu_output_tensor_list.append(torch.empty_like(output_tensor))

    work = c10d.all_gather(output_tensor_list, intput, group=pg, async_op=False)
    return output_tensor_list


# 图模式的返回结果
def allgather_meta(
        output_tensor_list: List[torch.Tensor],
        intput: Tensor,
        tag: str,
        ranks: List[int],
        group_size: int, ):
    npu_output_tensor_list = []
    for i, output_tensor in enumerate(output_tensor_list):
        npu_output_tensor_list.append(torch.empty_like(output_tensor))
    return npu_output_tensor_list


npu_define_lib.impl(op_allgather, allgather_meta, 'Meta')
npu_define_lib.impl(op_allgather, allgather_npu, 'PrivateUse1')


def check_same_size(output_tensor_list):
    for i, t in enumerate(output_tensor_list):
        if t.size() != output_tensor_list[0].size():
            return False
    return True


def allgather_in_same_size(output_tensor_list, input_tensor, tag, ranks, group_size):
    # 要求output_tensor_list和group_size一直校验
    output_shape_size = []
    # 获取返回的的shape,每个list可能不同
    for i, output_tensor in enumerate(output_tensor_list):
        output_shape_size.append(list(output_tensor.size()))

    output_tensor_tmp = []
    recv_out_counts = []
    for i in range(group_size):
        output_tensor_tmp.append(input_tensor)
        # 必须same相同
        recv_out_counts.append(input_tensor.shape[0])

    output_tensor_tmp = torch.cat(output_tensor_tmp, dim=0)
    ops_output_tensor = torch.ops.npu_define.allgather_in_tensor(output_tensor_tmp, input_tensor, tag, ranks,
                                                                 group_size)

    npu_output_tensor_list = list(torch.split(ops_output_tensor, recv_out_counts, dim=0))
    for i, output_tensor in enumerate(npu_output_tensor_list):
        output_tensor_list[i] = torch.reshape(output_tensor, output_shape_size[i])
    return output_tensor_list


def allgather_in_no_same_size(output_tensor_list, input_tensor, tag, ranks, group_size):
    # torch.ops.npu_define.broadcast(input_tensor,tensor, tag, ranklist, size_)
    # 需要根据output_tensor_list返回进行调用
    # 如果 i=rank_ 就src=0, tensor也取input_tensor
    # 如果i!=rank_ 1!=0 src=1,tensor就取output_tensor
    # 进行List循环i=多少src就是多少需要到对应的卡上去取数据，
    # 对每张卡的集合中每个tensor进行处理
    rank = torch.distributed.get_rank()
    output_tensor_list_tmp = []
    # for i in range(len(output_tensor_list)):
    #     #1、如果当前i=rankid,那么不需要broadcast就取当前的值即可，如果不是则需要置0，来进行broadcast获取值
    #     #2、对src的选择:如果i=rankid，那么src就是自己，如果不是就需要取当前i对应的rankid
    #     if i == rank_:
    #     #    ops_input_tensor = output_tensor_list[i]
    #     #    ops_input_tensor = torch.empty_like(input_tensor)
    #     #    ops_input_tensor.copy_(input_tensor)
    #     #    ops_output_tensor = torch.ops.npu_define.broadcast(input_tensor, i, tag, ranks, group_size)
    #        output_tensor_list_tmp.append(input_tensor)
    #     else :
    #        ops_input_tensor = output_tensor_list[i]
    #        ops_output_tensor = torch.ops.npu_define.broadcast(ops_input_tensor, i, tag, ranks, group_size)
    #        output_tensor_list_tmp.append(ops_output_tensor)
    #        # output_tensor_list[i].copy_(ops_output_tensor)
    for i, output_tensor in enumerate(output_tensor_list):
        ops_input_tensor = output_tensor
        if i == rank:
            ops_input_tensor = input_tensor
        y = torch.ops.npu_define.broadcast(ops_input_tensor, rank, tag, ranks, group_size)
        output_tensor_list_tmp.append(y)

    # output_tensor_list_tmp= []
    # output_tensor_list_tmp.append(ops_output_tensor)
    # output_tensor_list_tmp.append(ops_output_tensor)
    return output_tensor_list_tmp


@register_decomposition(torch.ops.npu_define.allgather)
def allgather_decomposition(
        output_tensor_list: List[torch.Tensor],
        input_tensor: Tensor,
        tag: str,
        ranks: List[int],
        group_size: int,
):
    same_size = check_same_size(output_tensor_list)
    if same_size:
        return allgather_in_same_size(output_tensor_list, input_tensor, tag, ranks, group_size)
    else:
        return allgather_in_no_same_size(output_tensor_list, input_tensor, tag, ranks, group_size)


def npu_all_gather_patch_dist(output_tensor_list, tensor, group=None, async_op=False):
    if group is None:
        group = c10d._world.default_pg
    ranklist = torch.distributed.get_process_group_ranks(group)
    tag = c10d._get_group_tag(group)
    # 判断2个shape是否相同
    # 判断返回output_tensor_list2个shape是否相同
    size_ = len(ranklist)

    assert len(output_tensor_list) == size_, f'Tensor list input to gather must match number of collective participants,\
    The expect output_tensor_list len {len(output_tensor_list)}, \
        but got rank size:{size_}.'
    npu_out_list = torch.ops.npu_define.allgather(output_tensor_list, tensor, tag, ranklist, size_)
    for i, _ in enumerate(output_tensor_list):
        output_tensor_list[i].copy_(npu_out_list[i])


torch.distributed.all_gather = npu_all_gather_patch_dist

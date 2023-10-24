from typing import Any, Dict, Iterator, List, Optional, Tuple, Union, Callable
import torch
from torch.library import Library
from torchair.ge_concrete_graph.ge_graph import Tensor
from torchair.ge_concrete_graph import ge_apis as ge
from torchair.ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter

_lib = Library("npu_define", "DEF")
op_name = _lib.define(
    "allreduce(Tensor input, str reduce_type, int[] ranks, float? timeout=None) -> Tensor")

def normalize_optype(op):
    if not isinstance(op, str):
        raise "op should be a string, but got a " + type(op)
    return op.lower()

def allreduce_cpu(inputs, reduce_type, ranks, timeout=None):
    if custom_all_reduce is None:
        torch_all_reduce(inputs)
    else:
        custom_all_reduce(inputs)
    return inputs


def allreduce_npu(inputs, reduce_type, ranks, timeout=None):
    if custom_all_reduce is None:
        torch_all_reduce(inputs)
    else:
        custom_all_reduce(inputs)
    return inputs


def allreduce_meta(inputs, reduce_type, ranks, timeout=None):
    return inputs


_lib.impl(op_name, allreduce_cpu, 'CPU')
_lib.impl(op_name, allreduce_meta, 'Meta')
_lib.impl(op_name, allreduce_npu, 'PrivateUse1')


def npu_all_reduce(tensor, op="sum", group=None, async_op=False):
    tensor.copy_(torch.ops.npu_define.allreduce(tensor, op, []))


torch_all_reduce = torch.distributed.all_reduce
torch.distributed.all_reduce = npu_all_reduce
custom_all_reduce = None


def get_npu_all_reduce():
    return npu_all_reduce


def backup_custom_all_reduce(func: None):
    if func is not None:
        custom_all_reduce = func


@register_fx_node_ge_converter(torch.ops.npu_define.allreduce.default)
def conveter_allreduce(
        self: Tensor,
        reduce_type,
        ranklist,
        *,
        out: Tensor = None,
        meta_outputs: Any = None):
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


def adapter_functional_collectives_all_reduce(tensor, op="sum", group=None, async_op=False):
    if group is None:
        from torch.distributed.distributed_c10d import _world
        tensor.copy_(torch.distributed._functional_collectives.all_reduce(tensor, op, _world.default_pg))
    else:
        tensor.copy_(torch.distributed._functional_collectives.all_reduce(tensor, op, group))

def adapter_functional_collectives_reduce_scatter_tensor(output, input, op="sum", group=None, async_op=False):
    if group is None:
        from torch.distributed.distributed_c10d import _world
        output.copy_(torch.distributed._functional_collectives.reduce_scatter_tensor(input, op, scatter_dim=-1, group=_world.default_pg))
    else:
        output.copy_(torch.distributed._functional_collectives.reduce_scatter_tensor(input, op, scatter_dim=-1, group=group))

class functional_collectives_context:
    '''
    functional_collectives_context支持在作用域内将torch.distributed.all_reduce 与 reduce_scatter_tensorpatch到torch.distributed._functional_collectives中的对应api中使用
    目的： 用户不用修改脚本，使用torch.distributed相关api也能torch.compile入图
    使用方式：
    with functional_collectives_context():
        opt_mod = torch.compile(mod, ...)
        compile_result = opt_mod(x)
    注意：该上下文管理器只能支持有限场景下的自动转化入图，如torch.distributed api不能使用如dist.ReduceOp.SUM这种数据类型，
    如使用上述相关入参将compile失败，此时用户需要手动修改脚本将torch.distributed api替换为 torch.distributed._functional_collectives中的api
    '''
    def __init__(self) -> None:
        self.torch_all_reduce = None
        self.torch_reduce_scatter_tensor = None

    def __enter__(self):
        self.torch_all_reduce = torch.distributed.all_reduce
        self.torch_reduce_scatter_tensor = torch.distributed.reduce_scatter_tensor
        torch.distributed.all_reduce = adapter_functional_collectives_all_reduce
        torch.distributed.reduce_scatter_tensor = adapter_functional_collectives_reduce_scatter_tensor

    def __exit__(self, *args, **kwargs):
        torch.distributed.all_reduce = self.torch_all_reduce
        torch.distributed.reduce_scatter_tensor = self.torch_reduce_scatter_tensor


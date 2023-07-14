import torch
from torch.library import Library, impl
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union, Callable
from torchair.ge_concrete_graph.ge_graph import get_default_ge_graph, next_unique_name, auto_convert_to_tensor
from torchair.ge_concrete_graph.ge_graph import compat_as_bytes, Tensor
from torchair.ge_concrete_graph import ge_apis as ge
from torchair.ge_concrete_graph import auto_generated_ge_raw_ops as raw_ops
from torchair.ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter

def get_reduce_type_config():
   return "sum"

def get_ranklists_config():
   return [0,1,2,3]

def get_run_graph_model_config():
   return "online"

_lib = Library("npu_define", "DEF")
op_name = _lib.define("allreduce(Tensor input, str reduce_type, int[] ranks, float? timeout=None) -> Tensor")

def allreduce_cpu(input, reduce_type, ranks, timeout=None):
    return input

def allreduce_npu(input, reduce_type, ranks, timeout=None):
    backup_all_reduce(input)
    return input

def allreduce_meta(input, reduce_type, ranks, timeout=None):
    return input

_lib.impl(op_name, allreduce_cpu, 'CPU')
_lib.impl(op_name, allreduce_meta, 'Meta')
_lib.impl(op_name, allreduce_npu, 'PrivateUse1')

def monkey_all_reduce(tensor, op="sum", group=None, async_op=False):
    reduce_type = get_reduce_type_config()
    ranklist = get_ranklists_config()
    tensor.copy_(torch.ops.npu_define.allreduce(tensor, reduce_type, ranklist))

backup_all_reduce = torch.distributed.all_reduce
torch.distributed.all_reduce = monkey_all_reduce

@register_fx_node_ge_converter(torch.ops.npu_define.allreduce.default)
def conveter_allreduce(
        self: Tensor,
        reduce_type,
        ranklist,
        *,
        out: Tensor = None,
        meta_outputs: Any = None):
    if get_run_graph_model_config() == "online":
       # 在线推理
       rank = torch.distributed.get_rank()
       from torch.distributed.distributed_c10d import _world
       hcom_info = _world.default_pg._get_backend(torch.device("npu")).get_hccl_comm(rank)
       y = raw_ops.HcomAllReduce(self, reduction=reduce_type, group="hccl_world_group")
       y._node.attr["comm"].i = hcom_info
       # as same as recapture
       y._node.op.attr["alpha"].f = 1
       y._node.op.attr["beta"].f = 0
       return y
    else:
       # 离线推理
       y = raw_ops.HcomAllReduce(self, reduction=reduce_type, group="hccl_world_group")
       y._node.attr["ranklist"].s = compat_as_bytes(ranklist)
       return y

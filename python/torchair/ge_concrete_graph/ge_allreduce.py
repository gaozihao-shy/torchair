# import torch
# from torch.library import Library, impl
# from typing import Any, Dict, Iterator, List, Optional, Tuple, Union, Callable
# from torchair.ge_concrete_graph.ge_graph import get_default_ge_graph, next_unique_name, auto_convert_to_tensor
# from torchair.ge_concrete_graph.ge_graph import compat_as_bytes, Tensor
# from torchair.ge_concrete_graph import ge_apis as ge
# from torchair.ge_concrete_graph import auto_generated_ge_raw_ops as raw_ops
# from torchair.ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter
# # 未来从配置文件中获取以下信息
# def get_reduce_type_config():
#    return "sum"

# def get_ranklists_config():
#    return [0,1,2,3]

# def get_run_graph_model_config():
#    return "online"

# #step1:自定義算子allreduce
# _lib = Library("npu_define", "DEF")
# op_name = _lib.define("allreduce(Tensor input, str reduce_type, int[] ranks, float? timeout=None) -> Tensor")

# def allreduce_cpu(input, reduce_type, ranks, timeout=None):
#     return input

# def allreduce_npu(input, reduce_type, ranks, timeout=None):
#     backup_all_reduce(input)
#     return input

# def allreduce_meta(input, reduce_type, ranks, timeout=None):
#     return input

# _lib.impl(op_name, allreduce_cpu, 'CPU')
# _lib.impl(op_name, allreduce_meta, 'Meta')
# _lib.impl(op_name, allreduce_npu, 'PrivateUse1')

# def backup_all_reduce(input, op=torch.distributed.ReduceOp.SUM, group=None, async_op=False):
#    pass

# def monkey_all_reduce(tensor, op="sum", group=None, async_op=False):
#     reduce_type = get_reduce_type_config()
#     ranklist = get_ranklists_config()
#     tensor.copy_(torch.ops.npu_define.allreduce(tensor, reduce_type, ranklist))

# backup_all_reduce = torch.distributed.all_reduce
# torch.distributed.all_reduce = monkey_all_reduce

# @register_fx_node_ge_converter(torch.ops.npu_define.allreduce.default)
# def conveter_allreduce(
#         self: Tensor,
#         reduce_type,
#         ranklist,
#         *,
#         out: Tensor = None,
#         meta_outputs: Any = None):
#     if get_run_graph_model_config() == "online":
#        # 在线推理
#        rank = torch.distributed.get_rank()
#        from torch.distributed.distributed_c10d import _world
#        hcom_info = _world.default_pg._get_backend(torch.device("npu")).get_hccl_comm(rank)
#        return HcomAllReduceNpu(self, reduction=reduce_type, group="hccl_world_group", hcom=hcom_info)
#     else:
#        # 离线推理
#        return HcomAllReduceNpu(self, reduction=reduce_type, group="hccl_world_group", ranklist=ranklist)

# @register_fx_node_ge_converter(torch.ops.aten.copy.default)
# def conveter_aten_copy_default(
#    self: Tensor,
#    src: Tensor,
#    *,
#    non_blocking: bool = False,
#    out: Tensor = None,
#    meta_outputs: Any = None):
#    # TOBO: IR原型
#    return raw_ops.Identity(self)

# @auto_convert_to_tensor([False], [False])
# def HcomAllReduceNpu(x: Tensor, *, reduction: str, group: str, fusion: int=0, fusion_id: int=-1, dependencies=[], hcom: int=-1, ranklist=None, node_name=None):
#   """REG_OP(HcomAllReduce)\n
# .INPUT(x, TensorType({DT_FLOAT, DT_INT32, DT_INT8, DT_INT16, DT_FLOAT16}))\n
# .OUTPUT(y, TensorType({DT_FLOAT, DT_INT32, DT_INT8, DT_INT16, DT_FLOAT16}))\n
# .REQUIRED_ATTR(reduction, String)\n
# .REQUIRED_ATTR(group, String)\n
# .ATTR(fusion, Int, 1)\n
# .ATTR(fusion_id, Int, -1)\n
# """

#   op = get_default_ge_graph().op.add()
#   op.type = "HcomAllReduce"
#   op.name = next_unique_name(node_name, "HcomAllReduce")

#   # process dependices
#   for dependency in dependencies:
#     op.input.append(dependency.controller)

#   # process inputs
#   op.input.append(x.tensor)
#   op.input_desc.add().CopyFrom(x.desc)
#   op.input_desc[-1].name = "x"

#   # process attrs
#   op.attr["reduction"].s = compat_as_bytes(reduction)
#   op.attr["group"].s = compat_as_bytes(group)
#   op.attr["fusion"].i = fusion
#   op.attr["fusion_id"].i = fusion_id
#   if hcom != -1:
#      op.attr["comm"].i = hcom
#      # as same as recapture
#      op.attr["alpha"].f = 1
#      op.attr["beta"].f = 0
#   if ranklist != None:
#      op.attr["ranklist"].s = compat_as_bytes(ranklist)

#   # process outputs
#   output_index = 0
#   op.output_desc.add().name = "y"
#   y = Tensor(op, output_index)
#   output_index += 1

#   # return outputs
#   return y


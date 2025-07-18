import torch
from torchair._ge_concrete_graph import ge_apis as ge
from torchair._ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter
from torchair.ge._ge_graph import Tensor, TensorSpec


@register_fx_node_ge_converter(torch.ops.npu.npu_moe_distribute_dispatch_teardown.default)
def convert_npu_distribute_dispatch_teardown(
    x: Tensor, 
    y: Tensor, 
    expert_ids: Tensor, 
    comm_cmd_info: Tensor, 
    group_ep: str, 
    ep_world_size: int, 
    ep_rank_id: int, 
    moe_expert_num: int, 
    *, 
    expert_shard_type: int = 0, 
    shared_expert_num: int = 1, 
    shared_expert_rank_num: int = 0, 
    quant_mode: int = 0, 
    global_bs: int = 0, 
    expert_token_nums_type: int = 1, 
    comm_type: int = 0, 
    comm_alg: str = "", 
    meta_outputs: TensorSpec = None
):
    return ge.MoeDistributeDispatchTeardown(
        x=x, 
        y=y, 
        expert_ids=expert_ids, 
        comm_cmd_info=comm_cmd_info, 
        group_ep=group_ep, 
        ep_world_size=ep_world_size, 
        ep_rank_id=ep_rank_id, 
        moe_expert_num=moe_expert_num, 
        expert_shard_type=expert_shard_type, 
        shared_expert_num=shared_expert_num, 
        shared_expert_rank_num=shared_expert_rank_num, 
        quant_mode=quant_mode, 
        global_bs=global_bs, 
        expert_token_nums_type=expert_token_nums_type, 
        comm_type=comm_type, 
        comm_alg=comm_alg)
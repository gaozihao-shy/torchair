import torch
from torchair._ge_concrete_graph import ge_apis as ge
from torchair._ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter
from torchair.ge._ge_graph import Tensor, TensorSpec


@register_fx_node_ge_converter(torch.ops.npu.npu_moe_distribute_combine_setup.default)
def convert_npu_distribute_combine_setup(
    expand_x: Tensor, 
    expert_ids: Tensor, 
    assist_info_for_combine: Tensor, 
    group_ep: str, 
    ep_world_size: int, 
    ep_rank_id: int, 
    moe_expert_num: int, 
    *, 
    expert_shard_type: int = 0, 
    shared_expert_num: int = 1, 
    shared_expert_rank_num: int = 0, 
    global_bs: int = 0, 
    comm_quant_mode: int = 0, 
    comm_type: int = 0, 
    comm_alg: str = "", 
    meta_outputs: TensorSpec = None
):
    return ge.MoeDistributeCombineSetup(
        expand_x=expand_x, 
        expert_ids=expert_ids, 
        assist_info_for_combine=assist_info_for_combine, 
        group_ep=group_ep, 
        ep_world_size=ep_world_size, 
        ep_rank_id=ep_rank_id, 
        moe_expert_num=moe_expert_num, 
        expert_shard_type=expert_shard_type, 
        shared_expert_num=shared_expert_num, 
        shared_expert_rank_num=shared_expert_rank_num, 
        global_bs=global_bs, 
        comm_quant_mode=comm_quant_mode, 
        comm_type=comm_type, 
        comm_alg=comm_alg)
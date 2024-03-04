import os
import logging
import shutil
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union
import torch
import torch.distributed as dist
import torch_npu
import torchair as tng
import torchair.ge_concrete_graph.ge_converter.experimental.hcom_allgather
from torchair.core.utils import logger
from torchair.configs.compiler_config import CompilerConfig
config = CompilerConfig()
npu_backend = tng.get_npu_backend(compiler_config=config)

class allgather(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self,tensor_list,x):
        torch.distributed.all_gather(tensor_list,x)
        return tensor_list

class allgather_in_tensor(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self,out_tensor,x):
        torch.distributed.all_gather_into_tensor(out_tensor,x)
        return out_tensor


def test_allgather_dynamic(rank, world_size):
    torch.npu.set_device("npu:" + str(rank))
    dist.init_process_group("hccl", rank=rank, world_size=world_size)
    x= torch.ones(2,2 ,dtype=torch.int64).to("npu:" + str(rank)) + 1 + 2 * rank
    tensor_list = [torch.zeros(2,2, dtype=torch.int64).to("npu:" + str(rank)) for _ in range(2)]
    mod = allgather()
    mod = mod.to("npu:" + str(rank))
    ori_result = mod(tensor_list,x)
    print("ori_result:",ori_result)
    torch._dynamo.reset()
    opt_mod = torch.compile(mod, dynamic=True, fullgraph=True, backend=npu_backend)
    compile_result = opt_mod(tensor_list,x)
    print("compile_result:",compile_result)
    for i, t in enumerate(compile_result):
        assert t.equal(ori_result[i])

def test_allgather_static(rank, world_size):
    torch.npu.set_device("npu:" + str(rank))
    dist.init_process_group("hccl", rank=rank, world_size=world_size)
    x= torch.ones(2,2 ,dtype=torch.int64).to("npu:" + str(rank)) + 1 + 2 * rank
    tensor_list = [torch.zeros(2,2, dtype=torch.int64).to("npu:" + str(rank)) for _ in range(2)]
    mod = allgather()
    mod = mod.to("npu:" + str(rank))
    ori_result = mod(tensor_list,x)
    print("ori_result:",ori_result)
    torch._dynamo.reset()
    opt_mod = torch.compile(mod, dynamic=False, fullgraph=True, backend=npu_backend)
    compile_result = opt_mod(tensor_list,x)
    print("compile_result:",compile_result)
    for i, t in enumerate(compile_result):
        assert t.equal(ori_result[i])

def test_allgather_reshape(rank, world_size):
    torch.npu.set_device("npu:" + str(rank))
    dist.init_process_group("hccl", rank=rank, world_size=world_size)
    x= torch.ones(2,2 ,dtype=torch.int64).to("npu:" + str(rank)) + 1 + 2 * rank
    tensor_list = [torch.zeros(4,1, dtype=torch.int64).to("npu:" + str(rank)) for _ in range(2)]
    mod = allgather()
    mod = mod.to("npu:" + str(rank))
    ori_result = mod(tensor_list,x)
    print("ori_result:",ori_result)
    torch._dynamo.reset()
    opt_mod = torch.compile(mod, dynamic=False, fullgraph=True, backend=npu_backend)
    compile_result = opt_mod(tensor_list,x)
    print("compile_result:",compile_result)
    for i, t in enumerate(compile_result):
        assert t.equal(ori_result[i])

def test_allgather_reshape_1_4(rank, world_size):
    torch.npu.set_device("npu:" + str(rank))
    dist.init_process_group("hccl", rank=rank, world_size=world_size)
    x= torch.ones(2,2 ,dtype=torch.int64).to("npu:" + str(rank)) + 1 + 2 * rank
    tensor_list = [torch.zeros(1,4, dtype=torch.int64).to("npu:" + str(rank)) for _ in range(2)]
    mod = allgather()
    mod = mod.to("npu:" + str(rank))
    ori_result = mod(tensor_list,x)
    print("ori_result:",ori_result)
    torch._dynamo.reset()
    opt_mod = torch.compile(mod, dynamic=False, fullgraph=True, backend=npu_backend)
    compile_result = opt_mod(tensor_list,x)
    print("compile_result:",compile_result)
    for i, t in enumerate(compile_result):
        assert t.equal(ori_result[i])

def test_allgather_no_same_size(rank, world_size):
    torch.npu.set_device("npu:" + str(rank))
    dist.init_process_group("hccl", rank=rank, world_size=world_size)
    if rank==0 :
        x= torch.ones(2,2 ,dtype=torch.int64).to("npu:" + str(rank)) + 1 + 2 * rank
    else:
        x= torch.ones(1,4 ,dtype=torch.int64).to("npu:" + str(rank)) + 1 + 2 * rank
    tensor_list = []
    y=torch.zeros(2,2, dtype=torch.int64).to("npu:" + str(rank))
    y2=torch.zeros(2,2, dtype=torch.int64).to("npu:" + str(rank))
    tensor_list.append(y)
    tensor_list.append(y2)
    mod = allgather()
    mod = mod.to("npu:" + str(rank))
    ori_result = mod(tensor_list,x)
    print("ori_result:",ori_result)
    torch._dynamo.reset()
    opt_mod = torch.compile(mod, dynamic=False, fullgraph=True, backend=npu_backend)
    compile_result = opt_mod(tensor_list,x)
    print("compile_result:",compile_result)
    for i, t in enumerate(compile_result):
        assert t.equal(ori_result[i])

def test_allgather_in_tensor_dynamic(rank, world_size):
    torch.npu.set_device("npu:" + str(rank))
    dist.init_process_group("hccl", rank=rank, world_size=world_size)
    x= torch.ones(2,2 ,dtype=torch.int64).to("npu:" + str(rank)) + 1 + 2 * rank
    print("x-----===:",x)
    tensor_list = torch.zeros(4,2, dtype=torch.int64).to("npu:" + str(rank))
    print("tensor_list-----===:",tensor_list)
    mod = allgather_in_tensor()
    mod = mod.to("npu:" + str(rank))
    ori_result = mod(tensor_list,x)
    print("ori_result:",ori_result)
    torch._dynamo.reset()
    opt_mod = torch.compile(mod, dynamic=False, fullgraph=True, backend=npu_backend)
    compile_result = opt_mod(tensor_list,x)
    print("compile_result:",compile_result)
    assert ori_result.equal(compile_result)

def test_allgather_in_tensor_static(rank, world_size):
    torch.npu.set_device("npu:" + str(rank))
    dist.init_process_group("hccl", rank=rank, world_size=world_size)
    x= torch.ones(2,2 ,dtype=torch.int64).to("npu:" + str(rank)) + 1 + 2 * rank
    print("x-----===:",x)
    tensor_list = torch.zeros(4,2, dtype=torch.int64).to("npu:" + str(rank))
    print("tensor_list-----===:",tensor_list)
    mod = allgather_in_tensor()
    mod = mod.to("npu:" + str(rank))
    ori_result = mod(tensor_list,x)
    print("ori_result:",ori_result)
    torch._dynamo.reset()
    opt_mod = torch.compile(mod, dynamic=False, fullgraph=True, backend=npu_backend)
    compile_result = opt_mod(tensor_list,x)
    print("compile_result:",compile_result)
    assert ori_result.equal(compile_result)

def test_allgather_in_tensor_reshape_8_1(rank, world_size):
    torch.npu.set_device("npu:" + str(rank))
    dist.init_process_group("hccl", rank=rank, world_size=world_size)
    x= torch.ones(2,2 ,dtype=torch.int64).to("npu:" + str(rank)) + 1 + 2 * rank
    print("x-----===:",x)
    tensor_list = torch.zeros(8,1, dtype=torch.int64).to("npu:" + str(rank))
    print("tensor_list-----===:",tensor_list)
    mod = allgather_in_tensor()
    mod = mod.to("npu:" + str(rank))
    ori_result = mod(tensor_list,x)
    print("ori_result:",ori_result)
    torch._dynamo.reset()
    opt_mod = torch.compile(mod, dynamic=False, fullgraph=True, backend=npu_backend)
    compile_result = opt_mod(tensor_list,x)
    print("compile_result:",compile_result)
    assert ori_result.equal(compile_result)

def test_allgather_in_tensor_no_same_size(rank, world_size):
    torch.npu.set_device("npu:" + str(rank))
    dist.init_process_group("hccl", rank=rank, world_size=world_size)
    if rank==0 :
        x= torch.ones(2,2 ,dtype=torch.int64).to("npu:" + str(rank)) + 1 + 2 * rank
    else:
        x= torch.ones(1,4 ,dtype=torch.int64).to("npu:" + str(rank)) + 1 + 2 * rank
    tensor_list = torch.zeros(8,1, dtype=torch.int64).to("npu:" + str(rank))
    mod = allgather_in_tensor()
    mod = mod.to("npu:" + str(rank))
    ori_result = mod(tensor_list,x)
    print("ori_result:",ori_result)
    torch._dynamo.reset()
    opt_mod = torch.compile(mod, dynamic=False, fullgraph=True, backend=npu_backend)
    compile_result = opt_mod(tensor_list,x)
    print("compile_result:",compile_result)
    assert ori_result.equal(compile_result)


def test_broadcast_static(rank, world_size):
    torch.npu.set_device(rank)
    dist.init_process_group(backend='hccl', rank=rank, world_size=world_size)
    if rank == 0:
        x = torch.ones(2, 2, dtype=torch.int64, rank=rank, world_size=world_size)
    else:
        x = torch.ones(1, 4, dtype=torch.int64, rank=rank, world_size=world_size)
    tensor_list = []
    y = torch.zeros(2, 2, dtype=torch.int64).to("npu:" + str(rank))
    y1 = torch.zeros(1, 4, dtype=torch.int64).to("npu:" + str(rank))
    tensor_list.append(y)
    tensor_list.append(y1)
    mod = Broadcast()
    model = mod.to("npu:" + str(rank))
    for i, out_put in enumerate(tensor_list):
        op_input_tensor = out_put
        if i == rank:
            op_input_tensor = x
        ori_result = mod(op_input_tensor, i)
        torch._dynamo.reset()
        config = CompilerConfig()
        npu_backend = torchair.get_npu_backend(compiler_config=config)
        opt_mod = torch.compile(model, backend=npu_backend, dynamic=False, fullgraph=True)
        compile_result = opt_mod(op_input_tensor, i)
        for j, t in enumerate(compile_result):
            assert t.equal(ori_result[j])
    dist.destroy_process_group()


def test_broadcast_dynamic(rank, world_size):
    torch.npu.set_device(rank)
    dist.init_process_group(backend='hccl', rank=rank, world_size=world_size)
    if rank == 0:
        x = torch.ones(2, 2, dtype=torch.int64, rank=rank, world_size=world_size)
    else:
        x = torch.ones(1, 4, dtype=torch.int64, rank=rank, world_size=world_size)
    tensor_list = []
    y = torch.zeros(2, 2, dtype=torch.int64).to("npu:" + str(rank))
    y1 = torch.zeros(1, 4, dtype=torch.int64).to("npu:" + str(rank))
    tensor_list.append(y)
    tensor_list.append(y1)
    mod = Broadcast()
    model = mod.to("npu:" + str(rank))
    for i, out_put in enumerate(tensor_list):
        op_input_tensor = out_put
        if i == rank:
            op_input_tensor = x
        ori_result = mod(op_input_tensor, i)
        torch._dynamo.reset()
        config = CompilerConfig()
        npu_backend = torchair.get_npu_backend(compiler_config=config)
        opt_mod = torch.compile(model, backend=npu_backend, dynamic=True, fullgraph=True)
        compile_result = opt_mod(op_input_tensor, i)
        for j, t in enumerate(compile_result):
            assert t.equal(ori_result[j])
    dist.destroy_process_group()

def mp():
    world_size = 2
    =================  case 1 基本入图场景 动态图 + 单算子混跑 + split_sizes入参==================
    torch.multiprocessing.spawn(test_allgather_dynamic, args=(world_size, ), nprocs=world_size, join=True)
    print("==================case 1 pass =============================", flush=True)
    # =================  case 2 基本入图场景 静态图 + 单算子混跑 + split_sizes入参==================
    torch.multiprocessing.spawn(test_allgather_static, args=(world_size, ), nprocs=world_size, join=True)
    print("==================case 2 pass =============================", flush=True)
    # =================  case 4 基本入图场景 静态图 + 单算子混跑 + 无split_sizes入参==================
    torch.multiprocessing.spawn(test_allgather_reshape, args=(world_size, ),nprocs=world_size, join=True)
    print("==================case 4 pass =============================", flush=True)
    # =================  case 5 基本入图场景 静态图 + 单算子混跑 + 无split_sizes入参，不直连输入输入输出============
    torch.multiprocessing.spawn(test_allgather_reshape_1_4,args=(world_size, ), nprocs=world_size, join=True)
    print("==================case 5 pass =============================", flush=True)
    # =================  case 6 基本入图场景 静态图 + 单算子混跑 + 无split_sizes入参，不直连输入输入输出 export======
    torch.multiprocessing.spawn(test_allgather_no_same_size, args=(world_size, ), nprocs=world_size, join=True)

    print("==================case 6 pass =============================", flush=True)
    # =================  case 7 动态图 + split_sizes入参不等分==================
    torch.multiprocessing.spawn(test_allgather_in_tensor_dynamic, args=(world_size, ),nprocs=world_size, join=True)
    print("==================case 7 pass =============================", flush=True)
    # =================  case 8 静态图 + split_sizes入参不等分==================
    torch.multiprocessing.spawn(test_allgather_in_tensor_static, args=(world_size, ), nprocs=world_size, join=True)
    print("==================case 8 pass =============================", flush=True)
    # =================  case 9 动态图 + all2all基本用例==================
    torch.multiprocessing.spawn(test_allgather_in_tensor_reshape_8_1, args=(world_size, ), nprocs=world_size, join=True)
    print("==================case 9 pass =============================", flush=True)

    torch.multiprocessing.spawn(test_allgather_in_tensor_no_same_size, args=(world_size, ), nprocs=world_size, join=True)
    print("==================case 9 pass =============================", flush=True)

    # print("==================case 12 pass =============================", flush=True)
    # print("==================all case all_to_all pass =================", flush=True)


if __name__ == '__main__':
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29506"
    mp()

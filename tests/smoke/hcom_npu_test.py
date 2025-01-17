import os
import logging
import shutil
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union
import torch
import torch.distributed._functional_collectives as funcol
import torch.distributed as dist
from torch.distributed import distributed_c10d
import torch.distributed.distributed_c10d as c10d
import torch_npu
import torchair
from torchair.core.utils import logger
from torchair.configs.compiler_config import CompilerConfig
import torchair.inference

config = CompilerConfig()
npu_backend = torchair.get_npu_backend(compiler_config=config)

# 本文件用例在2.1以上版本时看护接入原生通信算子convert的实现，2.1版本则看护patch实现
if torch.__version__ < '2.3.1':
    torchair.patch_for_hcom()


class All2allsinge(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input1, output1):
        dist.all_to_all_single(output1, input1, output_split_sizes=[1, 1, 1, 1], input_split_sizes=[1, 1, 1, 1])
        return output1


def test_alltoall_single_dynamic(rank, world_size):
    torch.npu.set_device(rank)
    dist.init_process_group(backend='hccl', rank=rank, world_size=world_size)
    tensor_input = torch.arange(4) + rank * 4
    tensor_input = tensor_input.npu()
    tensor_output = torch.empty([4], dtype=torch.int64).npu()
    tensor_output_single = torch.empty([4], dtype=torch.int64).npu()

    model = All2allsinge().npu()
    dist.all_to_all_single(tensor_output_single, tensor_input,
                           output_split_sizes=[1, 1, 1, 1], input_split_sizes=[1, 1, 1, 1])
    model = torch.compile(model, backend=npu_backend, dynamic=True, fullgraph=True)
    with torch.no_grad():
        tensor_output = model(tensor_input, tensor_output)
    assert tensor_output.equal(tensor_output_single)
    dist.destroy_process_group()


class AllToAllSingeSplitSize(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input1, output1, input_split_sizes, output_split_sizes):
        dist.all_to_all_single(output1, input1, output_split_sizes=output_split_sizes,
                               input_split_sizes=input_split_sizes)
        return output1


def test_alltoall_single_dynamic_split_size(rank, world_size):
    torch.npu.set_device(rank)
    dist.init_process_group(backend='hccl', rank=rank, world_size=world_size)
    if rank == 0:
        input1 = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int64).npu()
        output1 = torch.empty([9], dtype=torch.int64).npu()
        output1_single = torch.empty([9], dtype=torch.int64).npu()
        input_split_sizes = [2, 2, 1, 1]
        output_split_sizes = [2, 3, 2, 2]
    elif rank == 1:
        input1 = torch.tensor([10, 11, 12, 13, 14, 15, 16, 17, 18], dtype=torch.int64).npu()
        output1 = torch.empty([7], dtype=torch.int64).npu()
        output1_single = torch.empty([7], dtype=torch.int64).npu()
        input_split_sizes = [3, 2, 2, 2]
        output_split_sizes = [2, 2, 1, 2]
    elif rank == 2:
        input1 = torch.tensor([20, 21, 22, 23, 24], dtype=torch.int64).npu()
        output1 = torch.empty([6], dtype=torch.int64).npu()
        output1_single = torch.empty([6], dtype=torch.int64).npu()
        input_split_sizes = [2, 1, 1, 1]  
        output_split_sizes = [1, 2, 1, 2]
    elif rank == 3:
        input1 = torch.tensor([30, 31, 32, 33, 34, 35, 36], dtype=torch.int64).npu()
        output1 = torch.empty([5], dtype=torch.int64).npu()
        output1_single = torch.empty([5], dtype=torch.int64).npu()
        input_split_sizes = [2, 2, 2, 1]
        output_split_sizes = [1, 2, 1, 1]

    model = AllToAllSingeSplitSize().npu()
    output1_single = model(input1, output1_single, input_split_sizes, output_split_sizes)
    model = torch.compile(model, backend=npu_backend, dynamic=True, fullgraph=True)
    with torch.no_grad():
        output1 = model(input1, output1, input_split_sizes, output_split_sizes)

    assert output1.equal(output1_single)
    dist.destroy_process_group()


def test_alltoall_single_static_split_size(rank, world_size):
    torch.npu.set_device(rank)
    dist.init_process_group(backend='hccl', rank=rank, world_size=world_size)
    if rank == 0:
        input1 = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int64).npu()
        output1 = torch.empty([9], dtype=torch.int64).npu()
        output1_single = torch.empty([9], dtype=torch.int64).npu()
        input_split_sizes = [2, 2, 1, 1]
        output_split_sizes = [2, 3, 2, 2]
    elif rank == 1:
        input1 = torch.tensor([10, 11, 12, 13, 14, 15, 16, 17, 18], dtype=torch.int64).npu()
        output1 = torch.empty([7], dtype=torch.int64).npu()
        output1_single = torch.empty([7], dtype=torch.int64).npu()
        input_split_sizes = [3, 2, 2, 2]
        output_split_sizes = [2, 2, 1, 2]
    elif rank == 2:
        input1 = torch.tensor([20, 21, 22, 23, 24], dtype=torch.int64).npu()
        output1 = torch.empty([6], dtype=torch.int64).npu()
        output1_single = torch.empty([6], dtype=torch.int64).npu()
        input_split_sizes = [2, 1, 1, 1]  
        output_split_sizes = [1, 2, 1, 2]
    elif rank == 3:
        input1 = torch.tensor([30, 31, 32, 33, 34, 35, 36], dtype=torch.int64).npu()
        output1 = torch.empty([5], dtype=torch.int64).npu()
        output1_single = torch.empty([5], dtype=torch.int64).npu()
        input_split_sizes = [2, 2, 2, 1]
        output_split_sizes = [1, 2, 1, 1]

    model = AllToAllSingeSplitSize().npu()
    output1_single = model(input1, output1_single, input_split_sizes, output_split_sizes)
    model = torch.compile(model, backend=npu_backend, dynamic=False, fullgraph=True)
    with torch.no_grad():
        output1 = model(input1, output1, input_split_sizes, output_split_sizes)
    assert output1.equal(output1_single)
    dist.destroy_process_group()


def test_alltoall_single_static(rank, world_size):
    torch.npu.set_device(rank)
    dist.init_process_group(backend='hccl', rank=rank, world_size=world_size)
    input1 = torch.arange(4) + rank * 4
    input1 = input1.npu()
    output1 = torch.empty([4], dtype=torch.int64).npu()
    output1_single = torch.empty([4], dtype=torch.int64).npu()

    model = All2allsinge().npu()
    output1_single = model(input1, output1_single)
    model = torch.compile(model, backend=npu_backend, dynamic=False, fullgraph=True)
    with torch.no_grad():
        output1 = model(input1, output1)
    assert output1.equal(output1_single)
    dist.destroy_process_group()


class AllToAllASingeNoSplit(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input1, output1):
        dist.all_to_all_single(output1, input1)
        return output1


def test_alltoall_single_nosplit(rank, world_size):
    torch.npu.set_device(rank)
    dist.init_process_group(backend='hccl', rank=rank, world_size=world_size)
    input1 = torch.arange(4) + rank * 4
    input1 = input1.npu()
    output1 = torch.empty([4], dtype=torch.int64).npu()
    output1_single = torch.empty([4], dtype=torch.int64).npu()

    model = AllToAllASingeNoSplit().npu()
    output1_single = model(input1, output1_single)
    model = torch.compile(model, backend=npu_backend, dynamic=True, fullgraph=True)
    with torch.no_grad():
        output1 = model(input1, output1)
    assert output1.equal(output1_single)
    dist.destroy_process_group()


def test_alltoall_single_dims_dynamic(rank, world_size):
    torch.npu.set_device(rank)
    dist.init_process_group(backend='hccl', rank=rank, world_size=world_size)
    input1 = torch.randn(768, 2048).npu()
    input1 = input1.npu()
    output1 = torch.randn(768, 2048).npu().npu()
    output1_single = torch.randn(768, 2048).npu().npu()

    model = AllToAllASingeNoSplit().npu()
    output1_single = model(input1, output1_single)
    model = torch.compile(model, backend=npu_backend, dynamic=True, fullgraph=True)
    with torch.no_grad():
        output1 = model(input1, output1)
    assert output1.equal(output1_single)
    dist.destroy_process_group()


def test_alltoall_single_dims_static(rank, world_size):
    torch.npu.set_device(rank)
    dist.init_process_group(backend='hccl', rank=rank, world_size=world_size)
    input1 = torch.randn(768, 2048).npu()
    input1 = input1.npu()
    output1 = torch.randn(768, 2048).npu().npu()
    output1_single = torch.randn(768, 2048).npu().npu()

    model = AllToAllASingeNoSplit().npu()
    output1_single = model(input1, output1_single)
    model = torch.compile(model, backend=npu_backend, dynamic=False, fullgraph=True)
    with torch.no_grad():
        output1 = model(input1, output1)
    assert output1.equal(output1_single)
    dist.destroy_process_group()


def test_alltoall_single_nosplit_static(rank, world_size):
    torch.npu.set_device(rank)
    dist.init_process_group(backend='hccl', rank=rank, world_size=world_size)
    input1 = torch.arange(4) + rank * 4
    input1 = input1.npu()
    output1 = torch.empty([4], dtype=torch.int64).npu()
    output1_single = torch.empty([4], dtype=torch.int64).npu()

    model = AllToAllASingeNoSplit().npu()
    output1_single = model(input1, output1_single)
    model = torch.compile(model, backend=npu_backend, dynamic=False, fullgraph=True)
    with torch.no_grad():
        output1 = model(input1, output1)
    assert output1.equal(output1_single)
    dist.destroy_process_group()


class AllToAllSingeNoSplitInputOutput(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input1, output1):
        input1 = input1 + 1
        dist.all_to_all_single(output1, input1)
        return output1 + 1


def test_alltoall_single_nosplit_static_inoutput(rank, world_size):
    torch.npu.set_device(rank)
    dist.init_process_group(backend='hccl', rank=rank, world_size=world_size)
    input1 = torch.arange(4) + rank * 4
    input1 = input1.npu()
    output1 = torch.empty([4], dtype=torch.int64).npu()
    output1_single = torch.empty([4], dtype=torch.int64).npu()

    model = AllToAllSingeNoSplitInputOutput().npu()
    output1_single = model(input1, output1_single)
    model = torch.compile(model, backend=npu_backend, dynamic=False, fullgraph=True)
    with torch.no_grad():
        output1 = model(input1, output1)
    assert output1.equal(output1_single)
    dist.destroy_process_group()


def test_alltoall_single_export(rank, world_size):
    torch.npu.set_device(rank)
    dist.init_process_group(backend='hccl', rank=rank, world_size=world_size)
    input1 = torch.arange(4) + rank * 4
    input1 = input1.npu()
    output1 = torch.empty([4], dtype=torch.int64).npu()

    model = AllToAllSingeNoSplitInputOutput().npu()
    torchair.dynamo_export(input1, output1, model=model, dynamic=True)
    dist.destroy_process_group()


class AllToAll(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input1, output1):
        dist.all_to_all(output1, input1)
        return output1


def test_alltoall(rank, world_size):
    torch.npu.set_device(rank)
    dist.init_process_group(backend='hccl', rank=rank, world_size=world_size)
    input1 = torch.arange(4) + rank * 4
    input1 = input1.npu()
    input1 = list(input1.chunk(4))
    output1 = torch.empty([4], dtype=torch.int64).npu()
    output1 = list(output1.chunk(4))
    output1_single = torch.empty([4], dtype=torch.int64).npu()
    output1_single = list(output1_single.chunk(4))
    model = AllToAll().npu()
    output1_single = model(input1, output1_single)
    model = torch.compile(model, backend=npu_backend, dynamic=True, fullgraph=True)
    with torch.no_grad():
        output1 = model(input1, output1)
    for i, output_tensor in enumerate(output1):
        assert output_tensor.equal(output1_single[i])
    dist.destroy_process_group()


def test_alltoall2(rank, world_size):
    torch.npu.set_device(rank)
    dist.init_process_group(backend='hccl', rank=rank, world_size=world_size)
    input1 = torch.arange(4) + rank * 4
    input1 = input1.npu()
    input1 = list(input1.chunk(4))

    output1 = torch.empty([4], dtype=torch.int64).npu()
    output1 = list(output1.chunk(4))
    output1_single = torch.empty([4], dtype=torch.int64).npu()
    output1_single = list(output1_single.chunk(4))
    model = AllToAll().npu()
    
    output1_single = model(input1, output1_single)
    model = torch.compile(model, backend=npu_backend, dynamic=False, fullgraph=True)
    with torch.no_grad():
        output1 = model(input1, output1)
    for i, output_tensor in enumerate(output1):
        assert output_tensor.equal(output1_single[i])
    dist.destroy_process_group()


def test_alltoall3(rank, world_size):
    torch.npu.set_device(rank)
    dist.init_process_group(backend='hccl', rank=rank, world_size=world_size)
    input1 = torch.arange(4) + rank * 4
    input1 = input1.npu()
    input1 = list(input1.chunk(4))

    output1 = torch.empty([4], dtype=torch.int64).npu()
    output1 = list(output1.chunk(4))

    model = AllToAll().npu()
    torchair.dynamo_export(input1, output1, model=model, dynamic=True)
    dist.destroy_process_group()


def test_alltoall4(rank, world_size):
    torch.npu.set_device(rank)
    dist.init_process_group(backend='hccl', rank=rank, world_size=world_size)
    input_list = [(torch.zeros(rank + 1, 1) + rank).float().npu() for i in range(world_size)]
    output_list = [torch.empty(i + 1, 1).float().npu() for i in range(world_size)]
    output_list_single = [torch.empty(i + 1, 1).float().npu() for i in range(world_size)]

    model = AllToAll().npu()
    output_list_single = model(input_list, output_list_single)
    model = torch.compile(model, backend=npu_backend, dynamic=False, fullgraph=True)
    with torch.no_grad():
        output_list = model(input_list, output_list)
    for i, output_tensor in enumerate(output_list):
        assert output_tensor.equal(output_list_single[i])
    dist.destroy_process_group()


def check_export_file_and_clean_env():
    assert os.path.exists("export_file")
    with open('export_file/rank_0/dynamo.pbtxt', 'r') as f:
        src = f.read()
    assert src.count("op: \"HcomAllToAllV\"") == 1
    shutil.rmtree("export_file")


# class CacheHcomModel(torch.nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.cached_module = torchair.inference.cache_compile(self.prompt, dynamic=False)

#     def inner_forward(self, x, y):
#         ret = x + y
#         torch.distributed.all_reduce(ret)
#         return ret

#     def forward(self, x, y):
#         return self.cached_module(x, y)

#     def prompt(self, x, y):
#         return self.inner_forward(x, y)


# def test_cache_allreduce(rank, world_size):
#     torch.npu.set_device(rank)
#     dist.init_process_group(backend='hccl', rank=rank, world_size=world_size)
#     model = CacheHcomModel().npu()
#     x = torch.ones(2, 2).npu()
#     y = torch.ones(2, 2).npu()
#     out = torch.ones(2, 2).npu() * 2 * world_size
#     ret = model(x, y)
#     assert out.equal(ret)
#     dist.destroy_process_group()
#     return


# def check_cache_file_and_clean_env(path: str = ''):
#     if not path:
#         path = ".torchair_cache"
#     assert os.path.exists(path)
#     shutil.rmtree(path)


class AllReduceSingeGroup(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        handle = torch.distributed.all_reduce(x, op=torch.distributed.ReduceOp.SUM, async_op=True)
        handle.wait()
        x = x + y
        return x


def test_patch_allreduce_async_op(rank, world_size):
    torch.npu.set_device(rank)
    torch.distributed.init_process_group("hccl", rank=rank, world_size=world_size)
    x = torch.ones([2, 2], dtype=torch.int32).to("npu:" + str(rank))
    y = torch.ones([2, 2], dtype=torch.int32).to("npu:" + str(rank))
    model = AllReduceSingeGroup().to("npu:" + str(rank))
    out = torch.ones([2, 2], dtype=torch.int32).to("npu:" + str(rank)) * world_size + y
    ret = model(x, y)
    assert out.equal(ret)
    torch.distributed.destroy_process_group()


class AllGather(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, tensor_list, x):
        torch.distributed.all_gather(tensor_list, x)
        return tensor_list


class AllGatherInTensor(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, out_tensor, x):
        torch.distributed.all_gather_into_tensor(out_tensor, x, dist.group.WORLD)
        return out_tensor


class AllGatherInTensorNoGroup(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, out_tensor, x):
        torch.distributed.all_gather_into_tensor(out_tensor, x)
        return out_tensor


class AllReduce(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x + y
        torch.distributed.all_reduce(x, op=torch.distributed.ReduceOp.SUM)
        return x


class ReduceScatterTensor(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, out_tensor, input_tensor):
        if torch.__version__ >= '2.3.1':
            torch.distributed.reduce_scatter_tensor(out_tensor, input_tensor)
        else:
            # 2.1版本原生有bug, 且plugin修复成本过高，因此放弃修复，选择资料提示用户
            torch.distributed.reduce_scatter_tensor(out_tensor, input_tensor, group=dist.group.WORLD)
        return out_tensor


def test_allreduce(rank, world_size):
    torch.npu.set_device(rank)
    torch.distributed.init_process_group("hccl", rank=rank, world_size=world_size)
    x = torch.ones([2, 2], dtype=torch.int32).to("npu:" + str(rank))
    y = torch.ones([2, 2], dtype=torch.int32).to("npu:" + str(rank))
    model = torch.compile(AllReduce().to("npu:" + str(rank)), backend=npu_backend, dynamic=False)
    out = torch.ones([2, 2], dtype=torch.int32).npu() * 2 * world_size
    ret = model(x, y)
    assert out.equal(ret)
    torch.distributed.destroy_process_group()


def test_allgather_dynamic(rank, world_size):
    torch.npu.set_device("npu:" + str(rank))
    dist.init_process_group("hccl", rank=rank, world_size=world_size)
    x = torch.ones(2, 2, dtype=torch.int64).to("npu:" + str(rank)) + 1 + 2 * rank
    tensor_list = [torch.zeros(2, 2, dtype=torch.int64).to("npu:" + str(rank)) for _ in range(2)]
    mod = AllGather()
    mod = mod.to("npu:" + str(rank))
    ori_result = mod(tensor_list, x)
    torch._dynamo.reset()
    opt_mod = torch.compile(mod, dynamic=True, fullgraph=True, backend=npu_backend)
    compile_result = opt_mod(tensor_list, x)
    for i, t in enumerate(compile_result):
        assert t.equal(ori_result[i])


def test_allgather_static(rank, world_size):
    torch.npu.set_device("npu:" + str(rank))
    dist.init_process_group("hccl", rank=rank, world_size=world_size)
    x = torch.ones(2, 2, dtype=torch.int64).to("npu:" + str(rank)) + 1 + 2 * rank
    tensor_list = [torch.zeros(2, 2, dtype=torch.int64).to("npu:" + str(rank)) for _ in range(2)]
    mod = AllGather()
    mod = mod.to("npu:" + str(rank))
    ori_result = mod(tensor_list, x)
    torch._dynamo.reset()
    opt_mod = torch.compile(mod, dynamic=False, fullgraph=True, backend=npu_backend)
    compile_result = opt_mod(tensor_list, x)
    for i, t in enumerate(compile_result):
        assert t.equal(ori_result[i])


def test_allgather_in_tensor_dynamic(rank, world_size):
    torch.npu.set_device("npu:" + str(rank))
    dist.init_process_group("hccl", rank=rank, world_size=world_size)
    x = torch.ones(2, 2, dtype=torch.int64).to("npu:" + str(rank)) + 1 + 2 * rank
    tensor_list = torch.zeros(4, 2, dtype=torch.int64).to("npu:" + str(rank))
    mod = AllGatherInTensor()
    mod = mod.to("npu:" + str(rank))
    ori_result = mod(tensor_list, x)
    torch._dynamo.reset()
    opt_mod = torch.compile(mod, dynamic=True, fullgraph=True, backend=npu_backend)
    compile_result = opt_mod(tensor_list, x)
    assert ori_result.equal(compile_result)


def test_allgather_in_tensor_static(rank, world_size):
    torch.npu.set_device("npu:" + str(rank))
    dist.init_process_group("hccl", rank=rank, world_size=world_size)
    x = torch.ones(2, 2, dtype=torch.int64).to("npu:" + str(rank)) + 1 + 2 * rank
    tensor_list = torch.zeros(4, 2, dtype=torch.int64).to("npu:" + str(rank))
    mod = AllGatherInTensor()
    mod = mod.to("npu:" + str(rank))
    ori_result = mod(tensor_list, x)
    torch._dynamo.reset()
    opt_mod = torch.compile(mod, dynamic=False, fullgraph=True, backend=npu_backend)
    compile_result = opt_mod(tensor_list, x)
    assert ori_result.equal(compile_result)


def test_reduce_scatter_tensor_static(rank, world_size):
    torch.npu.set_device("npu:" + str(rank))
    dist.init_process_group("hccl", rank=rank, world_size=world_size)
    input_tensor = torch.arange(world_size * 2, dtype=torch.int64).to("npu:" + str(rank)) + 1 + 2 * rank
    output_tensor = torch.zeros(2, dtype=torch.int64).to("npu:" + str(rank))
    mod = ReduceScatterTensor()
    mod = mod.to("npu:" + str(rank))
    ori_result = mod(output_tensor, input_tensor)
    torch._dynamo.reset()
    opt_mod = torch.compile(mod, dynamic=False, fullgraph=True, backend=npu_backend)
    compile_result = opt_mod(output_tensor, input_tensor)
    assert ori_result.equal(compile_result)


def test_allgather_in_tensor_no_group(rank, world_size):
    torch.npu.set_device("npu:" + str(rank))
    dist.init_process_group("hccl", rank=rank, world_size=world_size)
    x = torch.ones(2, 2, dtype=torch.int64).to("npu:" + str(rank)) + 1 + 2 * rank
    tensor_list = torch.zeros(4, 2, dtype=torch.int64).to("npu:" + str(rank))
    mod = AllGatherInTensorNoGroup()
    mod = mod.to("npu:" + str(rank))
    ori_result = mod(tensor_list, x)
    torch._dynamo.reset()
    opt_mod = torch.compile(mod, dynamic=False, fullgraph=True, backend=npu_backend)
    compile_result = opt_mod(tensor_list, x)
    assert ori_result.equal(compile_result)


def mp():
    world_size = 4
    torch.multiprocessing.spawn(test_alltoall_single_dynamic, args=(world_size, ), nprocs=world_size, join=True)
    print("================== 基本入图场景 动态图 + 单算子混跑 + split_sizes入参 pass =============================", flush=True)
    torch.multiprocessing.spawn(test_alltoall_single_static, args=(world_size, ), nprocs=world_size, join=True)
    print("================== 基本入图场景 静态图 + 单算子混跑 + split_sizes入参 pass =============================", flush=True)
    torch.multiprocessing.spawn(test_alltoall_single_nosplit, args=(world_size, ), nprocs=world_size, join=True)
    print("================== 基本入图场景 动态图 + 单算子混跑 + 无split_sizes入参 =============================", flush=True)
    torch.multiprocessing.spawn(test_alltoall_single_nosplit_static, args=(world_size, ),
                                nprocs=world_size, join=True)
    print("================== 基本入图场景 静态图 + 单算子混跑 + 无split_sizes入参 pass ========================", flush=True)
    torch.multiprocessing.spawn(test_alltoall_single_nosplit_static_inoutput,
                                args=(world_size, ), nprocs=world_size, join=True)
    print("================== 基本入图场景 静态图 + 单算子混跑 + 无split_sizes入参, 不直连输入输入输出 pass ===========", flush=True)
    torch.multiprocessing.spawn(test_alltoall_single_export, args=(world_size, ), nprocs=world_size, join=True)
    check_export_file_and_clean_env()
    print("================== 基本入图场景 静态图 + 单算子混跑 + 无split_sizes入参,不直连输入输入输出 export pass ======", flush=True)
    torch.multiprocessing.spawn(test_alltoall_single_dynamic_split_size, args=(world_size, ),
                                nprocs=world_size, join=True)
    print("================== 动态图 + split_sizes入参不等分 pass =============================", flush=True)
    torch.multiprocessing.spawn(test_alltoall_single_static_split_size, args=(world_size, ),
                                nprocs=world_size, join=True)
    print("================== 静态图 + split_sizes入参不等分 pass =============================", flush=True)
    # 当前cann+torchair不支持的多维输入
    # torch.multiprocessing.spawn(test_alltoall_single_dims_dynamic, args=(world_size, ), nprocs=world_size, join=True)
    # print("================== 动态图 + alltoall_single 多维输入 pass =============================", flush=True)
    # torch.multiprocessing.spawn(test_alltoall_single_dims_static, args=(world_size, ), nprocs=world_size, join=True)
    # print("================== 静态图 + alltoall_single 多维输入 pass =============================", flush=True)
    torch.multiprocessing.spawn(test_alltoall, args=(world_size, ), nprocs=world_size, join=True)
    print("================== 动态图 + all2all基本用例 pass =============================", flush=True)
    torch.multiprocessing.spawn(test_alltoall2, args=(world_size, ), nprocs=world_size, join=True)
    print("================== 动态图 + all2all 单算子图混跑 pass =============================", flush=True)
    torch.multiprocessing.spawn(test_alltoall4, args=(world_size, ), nprocs=world_size, join=True)
    print("================== 动态图 + all2all tensor不等分 pass =============================", flush=True)
    torch.multiprocessing.spawn(test_alltoall3, args=(world_size, ), nprocs=world_size, join=True)
    check_export_file_and_clean_env()
    print("================== 动态图 + all2all export pass =============================", flush=True)
  
    torch.multiprocessing.spawn(test_cache_allreduce, args=(world_size, ), nprocs=world_size, join=True)
    print("================== creat cache + hcom pass =============================", flush=True)
    torch.multiprocessing.spawn(test_cache_allreduce, args=(world_size, ), nprocs=world_size, join=True)
    print("================== use cache + hcom pass =============================", flush=True)
    check_cache_file_and_clean_env()
    torch.multiprocessing.spawn(test_patch_allreduce_async_op, args=(world_size, ), nprocs=world_size, join=True)
    print("================== use patch eager aync_op = True pass =============================", flush=True)

    world_size = 2
    torch.multiprocessing.spawn(test_allgather_dynamic, args=(world_size,), nprocs=world_size, join=True)
    print("================== allgather动态入图 pass =============================", flush=True)
    torch.multiprocessing.spawn(test_allgather_static, args=(world_size,), nprocs=world_size, join=True)
    print("================== allgather静态入图 pass =============================", flush=True)
    torch.multiprocessing.spawn(test_allgather_in_tensor_dynamic, args=(world_size,), nprocs=world_size, join=True)
    print("================== allgather_in_tensor动态入图 pass =============================", flush=True)
    torch.multiprocessing.spawn(test_allgather_in_tensor_static, args=(world_size,), nprocs=world_size, join=True)
    print("================== allgather_in_tensor静态入图 pass =============================", flush=True)
    torch.multiprocessing.spawn(test_allreduce, args=(world_size,), nprocs=world_size, join=True)
    print("================== allreduce静态入图 pass =============================", flush=True)
    torch.multiprocessing.spawn(test_reduce_scatter_tensor_static, args=(world_size,), nprocs=world_size, join=True)
    print("================== reduce_scatter_tensor静态入图 pass =============================", flush=True)
    torch.multiprocessing.spawn(test_allgather_in_tensor_no_group, args=(world_size,), nprocs=world_size, join=True)
    print("================== 修复社区不能不带group入参入图的bug pass =============================", flush=True)

if __name__ == '__main__':
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29506"
    mp()

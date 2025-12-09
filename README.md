# 编译

./build.sh -i

> 编译并安装

./build.sh -c

> 仅编译，生成的whl包位于output目录

# 环境说明
基于torch2.9版本

# CPU验证

### 源码

```
import os
os.environ["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "0" # 关闭FX图缓存，确保每次都重新生成图
os.environ["TORCHINDUCTOR_AUTOGRAD_CACHE"] = "0" # 关闭Autograd缓存，确保每次都重新生成梯度图
os.environ["TORCH_COMPILE_DEBUG"] = "1" # 启用调试模式，生成更多调试信息
os.environ["ASCIR_NOT_READY"] = "1" # 设置为0就会走到实际的AscIR流程

import torch
import npu_extension_for_inductor

@torch.compile(dynamic=True)
def test_fuse(x, y, z):
    r = torch.sum(torch.add(x, y) * z, dim=1)
    return r


x = torch.randn(128, 128, dtype=torch.float16)
y = torch.randn(128, 128)
z = torch.randn(128)

out = test_fuse(x, y, z)
print(out)

```

### 输出说明

#### 打屏
  ```
  [STUB]Tiling for asc0000_autofused_add_mul_sum s77 = 128
  [WRAPPER] block_dim: 24
  [WRAPPER] stream: 0x123
  [WRAPPER] workspace_size: 1048576
  [WRAPPER] workspace: 0x456
  [WRAPPER] arg1_1: 0x29113840
  [WRAPPER] arg2_1: 0x2911b880
  [WRAPPER] arg3_1: 0x290e6080
  [WRAPPER] buf0: 0x2910a9c0
  [STUB]Launch for asc0000_autofused_add_mul_sum input0 = 0x29113840
  [STUB]Launch for asc0000_autofused_add_mul_sum input1 = 0x2911b880
  [STUB]Launch for asc0000_autofused_add_mul_sum input2 = 0x290e6080
  [STUB]Launch for asc0000_autofused_add_mul_sum output0 = 0x2910a9c0
  [STUB]Launch for asc0000_autofused_add_mul_sum workspace = 0x456
  [STUB]Launch for asc0000_autofused_add_mul_sum block_dim = 24
  [STUB]Launch for asc0000_autofused_add_mul_sum stream = 0x123
  ```
#### Dump文件
位于执行目录下的torch_compile_debug目录中，结构如下：
  ```bash

  .
  ├── torchdynamo
  │   └── debug.log
  └── torchinductor
      ├── aot_model___0_debug.log
      └── model__0_inference_0.0
          ├── asc0000_autofused_add_mul_sum # ascir相关文件
          │   ├── asc_graph.py # ascir构图代码
          │   ├── asc_kernel.py # ascir生成的kernel代码
          │   ├── benchmark.py # 性能测试代码
          │   ├── fuse_summary.csv # 融合统计
          │   ├── graph.svg # ascir计算图可视化
          │   ├── inductor_wrapper.cpp # npu调用封装代码
          │   └── pgo.py # 自动调优相关代码
          ├── fx_graph_readable.py
          ├── fx_graph_runnable.py
          ├── fx_graph_transformed.py
          ├── inductor_provenance_tracking_node_mappings.json
          ├── ir_post_fusion.txt
          ├── ir_pre_fusion.txt
          └── output_code.py
  ```

# 环境变量说明

### ASCIR_NOT_READY

默认为0，设置为1，则对ascir、codegen、compiler打桩，不调用任何除了patten匹配和asc构图代码生成外的真实逻辑，用于分析网络patten。

### NPU_INDUCTOR_DEBUG_SINGLE_KERNEL

默认0，设置为1，会在最后生成kernel调用代码时，在前面加入输入tensor信息的打印，并在调用后添加npu同步操作。

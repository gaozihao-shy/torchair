# SuperKernel优化

## 功能简介

SuperKernel是一种算子二进制融合技术，与源码融合不同，它聚焦于内核函数（Kernel）的二进制调度方案优化，在已编译的二进制代码基础上融合创建一个超级Kernel函数（简称SuperKernel），以调用子函数的方式调用多个其它内核函数，达到优化计算任务、提升性能和资源利用率的目的。

与单算子下发相比，SuperKernel技术可以优化任务调度的等待时间和调度开销，还可以利用task间隙资源进一步优化算子头开销。

实现SuperKernel的原理如下：

1.  通过SuperKernel融合策略识别可被融合的子图。
2.  将子图内的算子按SuperKernel融合规则合并为一个大Kernel，在新Kernel内通过生成一段子Kernel调用代码将子图上所有Kernel入口函数完成一次调用，并基于图的依赖完成同步插入。

开启SuperKernel融合后，系统自动识别图内可被融合的算子，并生成SuperKernel进行计算。同时提供标定SuperKernel范围的能力，支持用户根据实际业务需求对融合范围内的算子进行标记和优化配置。

## 使用约束

-   本功能支持的产品型号参见[使用说明](../../overview.md#使用说明)。

    > [!NOTE]说明
    >-  当前版本该特性为**试用特性**，不支持应用于商用产品中。

-   需要注意的是，SuperKernel融合会按网络中算子顺序依次识别能否被融合，**若识别到不可融合的算子**，生成第一段SuperKernel，同时自动跳过该算子进行第二段SuperKernel融合。
-   目前支持SuperKernel融合的通信类算子包括AllReduce、ReduceScatter、AllGather、AlltoAll。

## 使用方法

1. （可选）标定SuperKernel范围。

    使用如下语句块（[super_kernel_scope_begin\super_kernel_scope_end](../../api/scope/super_kernel.md)），语句块内算子均被融合为一个超级Kernel进行计算。

    ```python
    torch.npu.super_kernel_scope_begin(scope_name: str)
   
    torch.npu.super_kernel_scope_end(scope_name: str)
    ```

    -   scope_name：表示上下文算子被融合的SuperKernel名，相同的scope代表相同的范围，由用户控制。若传入None，表示该范围内的算子不进行SuperKernel融合。

2. 通过npugraph\_ex的options配置开启SuperKernel融合。示例如下，仅供参考不支持直接拷贝运行，参数说明参见下表。

    ```python
    import torch
    import torch_npu
    
    opt_model = torch.compile(model, backend="npugraph_ex", options={"static_kernel_compile": True, "super_kernel_optimize": True, "super_kernel_optimize_options": dict, "super_kernel_debug_options": dict}, dynamic=False, fullgraph=True)
    ```

**表 1**  参数说明

|**参数名**| **参数说明**                                                                                     |
|--|----------------------------------------------------------------------------------------------|
|static_kernel_compile| 布尔类型，是否开启静态Kernel编译 。False（默认值）：默认关闭。True：开启静态Kernel编译 。aclnn算子SuperKernel融合需要先开启静态Kernel编译。 |
|super_kernel_optimize| 布尔类型，是否开启SuperKernel融合 。False（默认值）：默认关闭。True：开启SuperKernel融合 。                               |
|super_kernel_optimize_options| 字典类型，SuperKernel融合参数。参数说明见表2。                                                                |
|super_kernel_debug_options| 字典类型，SuperKernel调试参数。参数说明见表3。                                                                |

**表 2**  super_kernel_optimize_options参数说明

| **参数名**                    | **参数说明**                                                                                                                                                                                                                                                                       |
|----------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| preload_code               | 用于配置代码段icache预加载功能，预加载可提升Kernel执行性能。选项取值如下：<br>0：按最大可能的预取size进行加载。<br>1（默认值）：按函数体大小进行加载。<br>2：不进行预加载。                                                                                                                                                                          |
| stream_fusion              | 配置本选项后，可在SuperKernel内配置多流，从而提升算子运行效率，选项取值如下：<br>0（默认值）：表示SuperKernel内算子在单条流上执行。<br>1：表示SuperKernel内算子可在多条流上执行。<br>SuperKernel场景下标定的范围内算子资源共用，即不同流上的Cube和Vector算子并行执行，提高了运行效率。<br>MicroBatch场景下，stream与核绑定且资源完全独立，建议用户使用[多流表达功能](multi_stream.md)配置多流，此时不推荐同时配置stream-fusion=1。 |
| split_mode                 | 代码拆分的分数，可选值：[1, 2, 3, 4]。                                                                                                                                                                                                                                                      |


**表 3**  super_kernel_debug_options参数说明

| **参数名**                       | **参数说明**                                                                                                                                                                                                           |
|-------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| debug_dcci_disbale_on_kernel  | 通过本选项指定的算子，其内部调用GlobalTensor的GetValue/SetValue时不会自动插入缓存刷新指令，**而在SuperKernel调用该算子前后**，不会插入任何DataCacheCleanAndInvalid指令。<br>配置格式形如：dcci-disable-on-kernel=<op1_type>,<op2_type>。<br>其他要求与dcci-before-kernel-start一样。 |
| debug_sync_all                | 配置本选项后，SuperKernel内每个算子调用时会自动插入SyncAll全核同步指令，可辅助定界SuperKernel内算子间同步问题。 选项取值如下：<br>0（默认值）：SuperKernel子算子调用后不插入SyncAll全核同步。<br>1：开启本功能。                                                                              | |


## 使用示例

```python
import torch
import numpy as np
import torch_npu

if __name__ == "__main__":   
    
    # 定义模型model
    class ModelOrigin(torch.nn.Module):
        def __init__(self):
            super().__init__()
        def forward(self, x1, x2, scale, offset, bias, pertoken_scale, weight_scale):
            quant_matmul_res_origin = torch_npu.npu_quant_matmul(x1, x2, scale, offset=offset, bias=bias, pertoken_scale=pertoken_scale, output_dtype=torch.bfloat16)
            swiglu_res_origin = torch_npu.npu_dequant_swiglu_quant(quant_matmul_res_origin, weight_scale=weight_scale) 
            return swiglu_res_origin, quant_matmul_res_origin
    class ModelSuperKernel(torch.nn.Module):
        def __init__(self):
            super().__init__()
        def forward(self, x1, x2, scale, offset, bias, pertoken_scale, weight_scale):
            # 将 npu_quant_matmul和npu_dequant_swiglu_quant融合为superKernel，标记为sp1
            torch.npu.super_kernel_scope_begin("sk1")
            quant_matmul_res_origin = torch_npu.npu_quant_matmul(x1, x2, scale, offset=offset, bias=bias, pertoken_scale=pertoken_scale, output_dtype=torch.bfloat16)
            swiglu_res_origin = torch_npu.npu_dequant_swiglu_quant(quant_matmul_res_origin, weight_scale=weight_scale) 
            torch.npu.super_kernel_scope_begin("sk2")
            return swiglu_res_origin, quant_matmul_res_origin
    
    m = 864
    k = 7168
    n = 4096
    bias_flag = False
    cpu_x1 = torch.randint(-10, 10, (m, k), dtype=torch.int8)
    cpu_x2 = torch.randint(-10, 10, (n, k), dtype=torch.int8)
    cpu_x2 = torch_npu.npu_format_cast(cpu_x2.npu().transpose(1,0).contiguous(), 29)
    scale = torch.randn((n,), dtype=torch.float32)
    # print("scale:", scale)
    pertoken_scale = torch.randn((m,), dtype=torch.float32)
    # print("pertoken_scale:", pertoken_scale)
    bias = torch.randint(-1,1, (n,), dtype=torch.bfloat16)
    weight_scale = torch.randn((m, n), dtype=torch.float32).npu()
    # 使用图模式后端编译模型
    model_no_sk = torch.compile(ModelOrigin(), backend="npugraph_ex", dynamic=False)
    print("-------------------- run no sk -----------------------------------")
    swiglu_res_origin,quant_matmul_res_origin = model_no_sk(cpu_x1.npu(), cpu_x2, scale.npu(), None, None, pertoken_scale.npu(), weight_scale)
    model_sk = torch.compile(ModelSuperKernel(), backend="npugraph_ex", options={"static_kernel_compile": True, "super_kernel_optimize": True}, dynamic=False)
    print("-------------------- run sk -----------------------------------")
    swiglu_res_sk,quant_matmul_res_sk = model_sk(cpu_x1.npu(), cpu_x2, scale.npu(), None, None, pertoken_scale.npu(), weight_scale)
    res = np.array_equal(swiglu_res_origin[0].cpu().numpy(), swiglu_res_sk[0].cpu().numpy())
    res = res and np.array_equal(swiglu_res_origin[1].cpu().numpy(), swiglu_res_sk[1].cpu().numpy())
    if res:
        print("Precision ====== Success!!!")
    else:
        print("Precision ====== Failed.")
```


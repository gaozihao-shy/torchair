# Cat算子优化功能

## 功能简介

图模式场景下，当计算图中存在 [torch.cat](https://pytorch.org/docs/stable/generated/torch.cat.html)（对应 `torch.ops.aten.cat.default`）时，TorchAir 内部会通过 Cat 算子优化 Pass（remove_cat_ops）将其替换为「预分配输出张量 + slice + 原地写入」的模式，以减少内存拷贝和临时张量分配，提升执行性能。默认情况下，本功能处于开启状态。

优化思路：将 `cat([op1_out, op2_out, op3_out], dim=0)` 转换为先预分配完整输出张量，再通过 slice 切出各段子视图，并利用各输入算子的 `.out` 变体进行原地写入，从而避免 cat 算子产生的额外内存分配与拷贝。

## 使用约束

-   本功能仅针对 `torch.ops.aten.cat.default` 进行优化。
-   **拼接维度**：当前仅支持 `dim=0` 的 cat，其他拼接维度不会触发本优化。
-   **输入算子约束**：cat 的每个输入必须来自带 `.out` 变体（原地变体）的算子，否则该 cat 节点会被跳过。
-   **Shape 约束**：参与 cat 的各输入张量在非拼接维度上的 shape 必须一致。
-   若用户需要进行精度比对或问题排查，可关闭本功能以避免优化影响分析结果。

## 使用方法

该功能通过 [torchair.get\_npu\_backend](get_npu_backend.md) 中 compiler\_config 配置，示例如下，仅供参考不支持直接拷贝运行，参数说明如下表。

```python
import torch_npu
import torchair
config = torchair.CompilerConfig()
# Cat 算子优化配置默认开启，如需关闭可增加以下配置
config.debug.aclgraph.remove_cat_ops = False
npu_backend = torchair.get_npu_backend(compiler_config=config)
opt_model = torch.compile(model, backend=npu_backend)
```

**表 1**  参数说明


| 参数名 | 说明 |
| --- | --- |
| remove_cat_ops | 是否开启 Cat 算子优化 Pass。<br>- True（默认值）：开启优化。<br>- False：关闭优化。 |

开启 Debug 日志后（参见 [TorchAir Python层日志](TorchAir-Python层日志.md)），可看到类似提示信息：

```
[DEBUG] [remove_cat_ops] Found 1 cat node(s)
[DEBUG] Optimizing cat_1 (3 inputs)
[DEBUG] remove_cat_ops: Optimized 1 cat node(s)
```

当配置 `config.debug.graph_dump.type` 为有效格式时，优化后的 FX 图会以 `graph_after_remove_cat_ops` 为名进行 dump，便于排查与验证。

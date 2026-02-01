# 说明

本示例展示如何使用 inductor 图模式后端 inductor-npu-ext 加速运行于昇腾 NPU 上的 DeepSeek 模型。
我们会介绍如何安装环境、准备模型权重、改造模型脚本以支持 inductor 编译，并展示如何运行验证。

示例基于的硬件型号及软件版本如下：
- 硬件型号：Ascend A3
- torch_npu: 2.8.0
- CANN: 8.5.0（含补丁包）

# 软件安装

## 安装 torch 与 torch_npu

> inductor-npu-ext 依赖 torch 2.8+ 版本，示例以 torch 2.8.0 为例

```bash
pip3 install torch_npu==2.8 # 通过pip安装torch_npu时会自动安装依赖的torch版本
```

## 安装 CANN-8.5.0

以 `ARM + A3` 环境离线安装方式为例（不含固件和驱动），从 [CANN-8.5.0](https://www.hiascend.com/developer/download/community/result?module=pt+cann&model=26) 下载 run 包：
> 如果您使用x86_64架构的操作系统，则应下载以 x86_64.run 结尾的 run 包。

- Ascend-cann-A3-ops_8.5.0_linux-aarch64.run
- Ascend-cann-toolkit_8.5.0_linux-aarch64.run

执行以下命令安装：

> 默认安装在 `/usr/local/Ascend/` 目录下，可通过 `--install_path` 指定安装路径，示例使用默认路径。

```bash
bash ./Ascend-cann-toolkit_8.5.0_linux-aarch64.run --install
bash ./Ascend-cann-A3-ops_8.5.0_linux-aarch64.run --install
```

如安装遇到任何问题，请参考安装指南：

- [CANN安装指南（不含驱动和固件）](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850/quickstart/instg_quick.html)
- [CANN安装指南（含驱动和固件）](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850/softwareinst/instg/instg_0000.html?Mode=PmIns&InstallType=netconda&OS=openEuler)

## 安装 CANN-8.5.0 补丁包

截止文档编写时，inductor-npu-ext 依赖部分 CANN-8.5.0 未包含的 dev 分支特性。需要您手动安装补丁包，补丁包下载链接：

- compiler补丁包下载地址：[[aarch64](https://ascend-ci.obs.cn-north-4.myhuaweicloud.com/ge/package/253/cann-ge-compiler_linux-aarch64.run)] [[x86_64](https://ascend-ci.obs.cn-north-4.myhuaweicloud.com/ge/package/253/cann-ge-compiler_linux-x86_64.run)]
- executor补丁包下载地址：[[aarch64](https://ascend-ci.obs.cn-north-4.myhuaweicloud.com/ge/package/253/cann-ge-executor_linux-aarch64.run)] [[x86_64](https://ascend-ci.obs.cn-north-4.myhuaweicloud.com/ge/package/253/cann-ge-executor_linux-x86_64.run)]

以 `ARM` 环境为例，下载完成后您将得到两个补丁包：

- cann-ge-compiler_linux-aarch64.run
- cann-ge-executor_linux-aarch64.run

执行以下命令安装补丁包：

> 注意，必须将补丁包安装在 CANN 包安装时的相同目录下，示例为默认路径 `/usr/local/Ascend/`。

```bash
bash ./cann-ge-compiler_linux-aarch64.run --full --install-path=/usr/local/Ascend/
bash ./cann-ge-executor_linux-aarch64.run --full --install-path=/usr/local/Ascend/
```

## 安装 inductor-npu-ext

```bash
git clone https://gitcode.com/Ascend/torchair.git
cd torchair/experimental/_inductor_npu_ext/
pip3 install -e ./python/
```

## 安装 python 依赖项

```
pip3 install -r ds_examples/requirements.txt
```


## 其他环境依赖

- CMake >= 3.16.0
- GCC >= 7.3.0

在 openEuler 系统上，您可以通过以下命令安装：
```
sudo yum install cmake gcc
```

在 Ubuntu 系统上，您可以通过以下命令安装：
```
sudo apt-get install cmake gcc
```

---

# 验证安装

> 执行前，需要执行 CANN 安装目录下的 set_env.sh 设置 CANN 相关环境变量

```bash
source /usr/local/Ascend/cann/set_env.sh
```

运行以下代码验证安装：

```python
import torch
import inductor_npu_ext

@torch.compile
def test_add_sum(x, y):
    return torch.add(x, y).sum()

x = torch.randn(32, 1024, dtype=torch.bfloat16).npu()
y = torch.randn(1, 1024, dtype=torch.bfloat16).npu()

out = test_add_sum(x, y)
golden = (x + y).sum()

max_diff = torch.max(torch.abs(out - golden))
assert max_diff < 1e-3, max_diff
```

# DeepSeek模型验证

后续示例命令均在 `ds_examples` 目录下执行。

## 模型权重下载与切分

示例模型在昇腾 A3 使用 bf16 格式权重，采用 MoE(MP=16) + Attn(MP=4) 方式部署。

### 下载模型权重
您需要先下载 DeepSeek 模型权重，下载链接为：[DeepSeek 模型权重](我是权重下载链接)。
请将下载得到的权重文件解压至 `./weights_hf8` 目录下。**如果您使用的是其他路径，请在后续命令中替换为对应路径**。

### 权重转换为bf16格式
使用[fp8_cast_bf16.py](./fp8_cast_bf16.py)执行如下命令将权重转换为 bf16 格式：

```bash
python3 fp8_cast_bf16.py --input_fp8_hf_path=./weights_hf8 --output_hf_path=./weights_bf16
```

### 切分模型权重文件
执行如下命令将 bf16 权重切分为 MoE(MP=16) + Attn(MP=4) 格式：

```bash
python3 convert.py --hf-ckpt-path=./weights_bf16 --save-path=./weights_bf16_moe16_attn4 --n-expert=256 --model-parallel=16
```

## 模型改动说明

### NPU 适配的改动

我们对模型进行了少量改动以使其能在昇腾 NPU 上运行。包括：
- 导入了 torch_npu 包以启用 NPU 设备支持。
- 模型中所有涉及设备指定的地方均改为使用 NPU 设备。
- 使用 torch 原生算子替换了原始模型中 Tilelang 实现的算子。
    > 也可以通过安装 NPU 上的 Tilelang 适配插件来支持 Tilelang 算子，但出于简化环境安装的考虑，我们选择使用 torch 原生算子替换。

### 适配 inductor 编译的改动
在脚本开头，我们导入了 inductor_npu_ext 以启用 inductor-ascendc 后端：

```python
import inductor_npu_ext
```

我们没有对模型进行过多改造来支持 fullgraph 编译，而是基于以下规则选择 inductor 编译范围：

1. 编译范围内图结构稳定，不包含执行时分支选择、.item()内存同步等行为，避免过多的断图（Graph Break）。
2. 避免编译范围过大，过大的编译范围由于 Guard 叠加，更容易触发重新编译。
3. 选择包含较多 Pintwise/Reduce 计算的范围进行编译，inductor 对该类计算的融合效果较好，能以较小的编译代价获取性能收益。

基于以上规则，我们对模型以下部分添加 @torch.compile 装饰以进行 inductor 编译：

- Expert.forward
- RMSNorm.forward
- Transformer.hc_head
- apply_rotary_emb
- hc_pre
- hc_post
- hc_split_sinkhorn

此外，我们对脚本进行了部分修改以避免触发 dynamo 在 torch 2.8 版本上的已知 bug ：

- [[dynamo] Fix tensor factory functions ignoring default device in torch.compile](https://github.com/pytorch/pytorch/pull/165473)
  Tracing torch.arange 等 tensor 创建操作时，dynamo tracing 未使用默认 device 导致错误。将其纳入编译范围时，需要修改为指定 device 参数的形式。

- [[dynamo] 8*s72 is not tracked with proxy for torch.fx.experimental.proxy_tensor](https://github.com/pytorch/pytorch/issues/163713)
  当从 tensor 发起 unflatten 操作时，dynamo tracing 会失败。将其纳入编译范围时，需要修改为使用 torch.unflatten 接口。

注意，我们没有对模型输入 padding 以避免 shape 变化，示例模型在输入长度变化时，可能会触发 dyanmo 重新编译。

### 适配模型部署的改动

我们对 Attn 层进行了少量修改以适配 MoE(MP=16) + Attn(MP=4) 混合切分方式，详情可以参考示例模型文件。
> 注意，示例主要用于展示 inductor-npu-ext 在昇腾 NPU 上的加速效果，切分方式以及脚本实现并非最佳实践。

## 运行验证

执行以下命令启动 DeepSeek 模型：

```bash
torchrun --nproc_per_node=16 generate.py --ckpt-path=./weights_bf16_moe16_attn4 --config=config_285B.json --input-file=./prompts.txt
```

首次启动耗时较长，包含模型权重加载、dynamo tracing、inductor 编译等耗时环节，整个过程约 30min。后续启动将显著加快。


## 性能收益说明

在选择编译范围内，inductor-npu-ext 均带来了显著的性能提升。

以hc_post函数为例：
| 模型部分 | 未编译耗时 | 编译后耗时 | 性能提升 |
| -------- | ---------- | ---------- | -------- |
| hc_post  |  30 us   |  6.5 us   | 4.5x     |

局部性能收益复现脚本：

```python
import pandas
import numpy
import torch
import torch_npu
import inductor_npu_ext

def hc_post(x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb:torch.Tensor) -> torch.Tensor:
    y = post.unsqueeze(-1) * x.unsqueeze(-2) + torch.sum(comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2)
    return y.type_as(x)

@torch.compile
def hc_post_compiled(x, residual, post, comb):
    return hc_post(x, residual, post, comb)

x = torch.randn(1, 1, 4096, dtype=torch.bfloat16, device='npu')
residual = torch.randn(1, 1, 4, 4096, dtype=torch.bfloat16, device='npu')
post = torch.randn(1, 1, 4, dtype=torch.bfloat16, device='npu')
comb = torch.randn(1, 1, 4, 4, dtype=torch.bfloat16, device='npu')

golden = hc_post(x, residual, post, comb)
out = hc_post_compiled(x, residual, post, comb)

max_diff = torch.max(torch.abs(out - golden))
assert max_diff < 1e-3, max_diff

experimental_config = torch_npu.profiler._ExperimentalConfig(
	export_type=torch_npu.profiler.ExportType.Text,
	profiler_level=torch_npu.profiler.ProfilerLevel.Level2,
	msprof_tx=False,
	aic_metrics=torch_npu.profiler.AiCMetrics.AiCoreNone,
	l2_cache=False,
	op_attr=False,
	data_simplification=False,
	record_op_args=False
)

for func in [hc_post_compiled, hc_post]:
    test_datas = []
    for i in range(10):
        test_datas.append([v.clone() for v in (x, residual, post, comb)]) # minimal cache hint

    with torch_npu.profiler.profile(
            activities=[
                    torch_npu.profiler.ProfilerActivity.CPU,
                    torch_npu.profiler.ProfilerActivity.NPU
                    ],
            schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=100, repeat=1, skip_first=0),
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(f"./prof_{func.__name__}"),
            record_shapes=False,
            profile_memory=False,
            with_stack=False,
            with_modules=False,
            with_flops=False,
            experimental_config=experimental_config) as prof:
                for data in test_datas:
                    func(*data)
```
## 介绍

inductor-npu-ext 正在为 NPU 设备添加一个新的 Inductor 后端，该后端定位于使用 NPU 上的 SOTA DSL 生成 Inductor 融合 Kernel。

inductor-npu-ext 当前基于 AscendC 生成融合Kernel。

<img src="image/README/framework.png" width="30%" />

已支持与未来的主要工作：

* [X] 支持 Pointwise/Reduction 融合
* [ ] 支持水平融合与垂直融合（基于可靠的性能评估）
* [X] 支持动态 Shape
* [ ] 支持MM尾声&序幕融合
* [ ] SuperKernel融合（一种降低 Device 上 Kernel 调度间隙的技术）
* [X] 支持需要 Workspace 内存的 Kernel
* [ ] 支持PGO（Profiling Guide Optimize）性能寻优
* [X] 基于硬件性能建模的模板&Tiling寻优
* [ ] 提供亲和NPU的FX图优化Pass
* [ ] 支持非融合部分的静态化编译（一种静态shape场景下降低算子头开销的技术）
* [ ] 稳健地扩充支持融合的算子白名单
* [ ] 支持未来的 SOTA DSL 适配
* [ ] 工程与DFX优化以提升用户体验和调试效率

---

## 软件安装

### 获取 docker 镜像

点击 [镜像下载连接](https://ascend-cann.obs.cn-north-4.myhuaweicloud.com/cann8.5/ds_cann_nightly_aarch_pta2.8_image_v1_0.tar)下载镜像，下载完成后执行如下命令导入镜像：

```
docker load -i ds_cann_nightly_aarch_pta2.8_image_v1_0.tar
```

> inductor + autofuse 目前依赖 CANN 社区 nightly 版本，所需依赖已打包至镜像。


### 拉起 docker 容器

执行如下命令拉起 docker 容器，示例使用的容器名为 `inductor_autofusion`。
```
docker run -u root -itd --name inductor_autofusion --ulimit nproc=65535:65535 --ipc=host \
    --device=/dev/davinci0     --device=/dev/davinci1 \
    --device=/dev/davinci2     --device=/dev/davinci3 \
    --device=/dev/davinci4     --device=/dev/davinci5 \
    --device=/dev/davinci6     --device=/dev/davinci7 \
    --device=/dev/davinci8     --device=/dev/davinci9 \
    --device=/dev/davinci10    --device=/dev/davinci11 \
    --device=/dev/davinci12    --device=/dev/davinci13 \
    --device=/dev/davinci14    --device=/dev/davinci15 \
    --device=/dev/davinci_manager --device=/dev/devmm_svm \
    --device=/dev/hisi_hdc \
    -v /home/:/home \
    -v /data:/data \
    -v /etc/localtime:/etc/localtime \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /etc/ascend_install.info:/etc/ascend_install.info -v /var/log/npu/:/usr/slog \
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi -v /sys/fs/cgroup:/sys/fs/cgroup:ro \
    -v /usr/local/dcmi:/usr/local/dcmi -v /usr/local/sbin:/usr/local/sbin \
    -v /etc/hccn.conf:/etc/hccn.conf -v /root/.pip:/root/.pip -v /etc/hosts:/etc/hosts \
    -v /usr/bin/hostname:/usr/bin/hostname \
    --net=host \
    --shm-size=128g \
    --privileged \
    ds_cann_nightly_aarch_pta2.8_image_v1_0:v1.0 /bin/bash
```
### 进入容器

```
docker attach inductor_autofusion
```

### 安装 inductor-npu-ext

> docker 镜像中已预装了 inductor-npu-ext。可以通过如下命令从源码安装最新版本.

```bash
git clone https://gitcode.com/Ascend/torchair.git
cd torchair/experimental/_inductor_npu_ext/
pip3 install -e ./python/
```

## 加速效果

```python
import torch
import torch_npu
import inductor_npu_ext # 导入 inductor_npu_ext 以注册基于 ascendc 的 inductor 后端扩展

def hc_post(x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb:torch.Tensor) -> torch.Tensor:
    y = post.unsqueeze(-1) * x.unsqueeze(-2) + torch.sum(comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2)
    return y.type_as(x)

@torch.compile
def hc_post_compiled(x, residual, post, comb):
    return hc_post(x, residual, post, comb)

@torch.compile(dynamic=True)
def hc_post_compiled_dynamic(x, residual, post, comb):
    return hc_post(x, residual, post, comb)

x = torch.randn(1, 1, 4096, dtype=torch.bfloat16, device='npu')
residual = torch.randn(1, 1, 4, 4096, dtype=torch.bfloat16, device='npu')
post = torch.randn(1, 1, 4, dtype=torch.float32, device='npu')
comb = torch.randn(1, 1, 4, 4, dtype=torch.float32, device='npu')

hc_post(x, residual, post, comb)
hc_post_compiled(x, residual, post, comb)
hc_post_compiled_dynamic(x, residual, post, comb)

experimental_config = torch_npu.profiler._ExperimentalConfig(
	export_type=torch_npu.profiler.ExportType.Text,
	profiler_level=torch_npu.profiler.ProfilerLevel.Level2,
	aic_metrics=torch_npu.profiler.AiCMetrics.AiCoreNone,
)

for func in [hc_post_compiled, hc_post, hc_post_compiled_dynamic]:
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
            experimental_config=experimental_config) as prof:
                for data in test_datas:
                    func(*data)
```

运行以上脚本后，会采集 profiling 到以下目录：
- prof_hc_post：单算子执行的 profiling
- prof_hc_post_compiled：以静态 shape 编译后的执行 profiling
- prof_hc_post_compiled_dynamic：以动态 shape 编译后的执行 profiling

在 Ascend A3 上，上述片段的编译性能表现如下。
| 模型部分 | 未编译耗时 | 编译后耗时(dynamic=False) | 性能提升 | 编译后耗时(dynamic=True) | 性能提升 |
| -------- | ---------- | ---------- | -------- | ---------- | -------- |
| hc_post  | 30 us      | 7.5 us     | 4x     | 10 us     | 3x     |

您可以查看目录下的 profiler 结果，了解 kernel 耗时的细节数据.

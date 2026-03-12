# inductor-npu-ext 使用手册

本文档提供 [inductor-npu-ext](../README.md) 的使用指南和常见问题排查方法。

## 目录

- [脚本使能方式](#1-脚本使能方式)
- [调测相关环境变量](#2-调测相关环境变量)
- [调测输出说明](#3-调测输出说明)

## 1. 脚本使能方式
通过在 Python 脚本中导入 inductor-npu-ext 以启用功能。

> 必须在 @torch.compile 装饰的函数或模块被调用之前导入 inductor-npu-ext，否则相关功能将无法启用。

```python
import torch
import torch_npu
import inductor_npu_ext
```

## 2. 调测相关环境变量

### TORCH_COMPILE_DEBUG
**作用：** 启用详细调试日志，以及编译中间产物保存等，参见 [DEBUG 信息说明](#3-DEBUG信息说明)。

**使用方法：**
```bash
export TORCH_COMPILE_DEBUG=1
```

**注意：**
多次执行相同脚本，会因为缓存存在而跳过编译，可以配合 TORCHINDUCTOR_FORCE_DISABLE_CACHES 使用，强制每次执行都重新编译。

---

### TORCHINDUCTOR_FORCE_DISABLE_CACHES
**作用：** 禁用 Inductor 缓存，每次执行都会重新编译。

**使用方法：**
```bash
export TORCHINDUCTOR_FORCE_DISABLE_CACHES=1
```

**注意：**
会显著增加图启动耗时，实际部署时请勿使用该环境变量。

---

### ASCEND_LAUNCH_BLOCKING
**作用：** 启用 Ascend 内核同步执行，每次kernel下发都会等待完成，便于确定首个报错的 kernel。

**使用方法：**
```bash
export ASCEND_LAUNCH_BLOCKING=1
```
**注意：**
会显著降低下发性能，实际部署时请勿使用该环境变量。

## 3. 调测输出说明
# 软件需求规格说明书（SRS）

## 控核和静态Kernel同时开启功能设计文档

| 版本 | 日期 | 作者 | 描述 |
|------|------|------|------|
| 1.0 | 2026-02-05 | TorchAir Team | 初始版本 |
| 1.1 | 2026-02-05 | TorchAir Team | 优化原理说明 |

---

## 1. 引言

### 1.1 目的

本文档描述在 TorchAir 的 npugraph_ex（aclgraph）模式下，实现控核（Core Limit）和静态Kernel编译功能同时开启的软件需求规格。

### 1.2 范围

本功能涉及以下模块：
- `torchair._acl_concrete_graph.graph_pass` - 图优化 Pass
- `torchair._acl_concrete_graph.static_kernel` - 静态Kernel编译
- `torchair.scope.limit_core_num` - 控核 API

### 1.3 术语定义

| 术语 | 定义 |
|------|------|
| **控核（Core Limit）** | 配置算子使用的 AI Core 和 Vector Core 数量 |
| **静态Kernel** | 针对固定 Shape 预编译的算子 Kernel，运行时直接加载执行 |
| **动态Kernel** | 运行时 JIT 编译的 Kernel，性能相对较低 |
| **op_compiler** | CANN 提供的算子编译工具，将算子描述编译为可执行 Kernel |
| **FX Graph** | PyTorch 的函数式计算图表示 |
| **CoreConfig** | 核数配置数据结构，包含 aicore_num 和 vectorcore_num |
| **CANN** | Compute Architecture for Neural Networks，华为 NPU 计算架构 |

---

## 2. 需求概述

### 2.1 背景

在 npugraph_ex 模式下，用户可以通过 `torchair.scope.limit_core_num` 指定算子使用的核数。同时，静态Kernel编译功能可以针对固定 Shape 的算子进行预编译以提升性能。

**原有限制**：控核和静态Kernel不能同时开启，当两者同时配置时，优先保证控核功能生效，静态Kernel功能被禁用。

### 2.2 需求目标

实现控核和静态Kernel同时开启，具体要求：

1. **分组编译**：根据算子的核数配置对算子进行分组
2. **多次调用 op_compiler**：为每个分组传递对应的核数参数
3. **增量安装**：支持多次安装不相互覆盖
4. **向后兼容**：未使用控核时保持原有行为

---

## 3. 核心原理

### 3.1 为什么需要分组编译？

**关键理解**：CANN 运行时选择 Kernel 时，**核数配置是索引的一部分**。

```
Kernel 索引 Key = (算子类型, Shape, Dtype, AICore数, VectorCore数)
                   ↑         ↑      ↑       ↑          ↑
                  Add     [1024]   fp16     12         24
```

**场景示例**：
```python
with limit_core_num(24, 48):
    y = torch.add(x, 1)  # add_1: 需要 (Add, shape, 24, 48) 的 Kernel

with limit_core_num(12, 24):
    z = torch.add(y, 2)  # add_2: 需要 (Add, shape, 12, 24) 的 Kernel
```

如果只编译一个核数配置的 Kernel，运行时另一个配置会找不到匹配的静态 Kernel，被迫 fallback 到动态编译。

### 3.2 整体架构

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              编译时 (TorchAir)                               │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  1. graph_pass.py: replace_core_limit_nodes()                               │
│     ├── 遍历 FX Graph，记录每个算子的核数配置                                  │
│     ├── 生成 set_stream_limit() 调用（运行时设置核数）                         │
│     └── 存储配置到 gm.meta['_op_core_config_map']                            │
│                                                                              │
│  2. static_kernel.py: compile_static_kernel()                               │
│     ├── 提取核数配置 map                                                     │
│     ├── 执行算子生成 JSON 描述文件                                            │
│     ├── 按核数配置分组 JSON 文件                                              │
│     ├── 为每个分组调用 op_compiler（传入 --aicore-num, --vectorcore-num）     │
│     └── 安装生成的 .run 包                                                   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                              运行时 (CANN)                                   │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  1. 静态 Kernel 加载                                                         │
│     ├── 扫描 $ASCEND_OPP_PATH/static_kernel/ai_core/ 目录                    │
│     └── 建立 Kernel 索引表: (算子, shape, dtype, aicore, vectorcore) → 文件   │
│                                                                              │
│  2. 算子执行                                                                 │
│     ├── 读取当前 stream 的核数配置 (由 set_stream_limit 设置)                 │
│     ├── 构造查询 Key: (算子类型, shape, dtype, aicore_num, vectorcore_num)    │
│     ├── 查找匹配的静态 Kernel                                                │
│     │   ├── 找到 → 使用静态 Kernel（高性能）                                  │
│     │   └── 未找到 → Fallback 到动态编译（低性能）                            │
│     └── 执行 Kernel                                                          │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 3.3 运行时 Kernel 选择原理

```
用户代码:
┌─────────────────────────────────────────────────────────────┐
│  with limit_core_num(12, 24):                               │
│      y = torch.add(x, 1)                                    │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
FX Graph 执行时生成的代码:
┌─────────────────────────────────────────────────────────────┐
│  # 1. 设置 stream 核数限制                                   │
│  stream = torch.npu.current_stream()                        │
│  original_config = torch.npu.get_stream_limit(stream)       │
│  torch.npu.set_stream_limit(stream, 12, 24)                 │
│                                                              │
│  # 2. 执行算子                                               │
│  y = torch.add(x, 1)  ← CANN 读取 stream 配置 (12, 24)       │
│                                                              │
│  # 3. 恢复原配置                                             │
│  torch.npu.set_stream_limit(stream, *original_config)       │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
CANN 内部 Kernel 查找:
┌─────────────────────────────────────────────────────────────┐
│  query_key = (op="Add", shape=[1024], dtype=fp16,           │
│               aicore=12, vectorcore=24)                      │
│                                                              │
│  kernel_index = {                                            │
│      (Add, [1024], fp16, 24, 48): "pkg_24_48/Add.o",        │
│      (Add, [1024], fp16, 12, 24): "pkg_12_24/Add.o",  ← 匹配!│
│      ...                                                     │
│  }                                                           │
│                                                              │
│  return kernel_index[query_key]  # 返回静态 Kernel           │
└─────────────────────────────────────────────────────────────┘
```

### 3.4 同名算子不同核数配置的处理

**问题**：多个同名算子使用不同核数配置时，JSON 文件可能只有一份。

```python
# 用户代码
with limit_core_num(24, 48):
    y = torch.add(x, 1)  # add_1

with limit_core_num(12, 24):
    z = torch.add(y, 2)  # add_2
```

**JSON 生成**：底层只生成一个 `Add_xxx.json`（因为 shape 相同）

**解决方案**：将同一个 JSON 复制到多个分组目录

```
分组结果:
├── group_aicore24_vectorcore48/
│   └── Add_xxx.json  ← 复制
│
└── group_aicore12_vectorcore24/
    └── Add_xxx.json  ← 复制（同一个文件）

编译结果:
├── pkg_aicore24_vectorcore48/
│   └── Add.o  ← 用 (24, 48) 编译
│
└── pkg_aicore12_vectorcore24/
    └── Add.o  ← 用 (12, 24) 编译

运行时:
- add_1 执行时，stream 配置为 (24, 48)，使用 pkg_24_48/Add.o
- add_2 执行时，stream 配置为 (12, 24)，使用 pkg_12_24/Add.o
```

---

## 4. 功能需求

### 4.1 核数配置记录（FR-001）

**需求描述**：在图优化阶段记录每个算子的核数配置。

**实现位置**：`graph_pass.py` - `replace_core_limit_nodes()`

**处理流程**：
1. 遍历 FX Graph 的所有节点
2. 当遇到 `air.scope_enter.default` 且为 core_limit 类型时：
   - 记录当前核数配置 `(aicore_num, vectorcore_num)`
   - 生成 `set_stream_limit()` 调用节点
3. 将当前核数配置记录到后续算子节点对应的 map 中
4. 当遇到 `air.scope_exit.default` 时：
   - 生成恢复原配置的 `set_stream_limit()` 调用
   - 恢复上一层配置或重置为 None
5. 将完整的 map 存储到 `gm.meta['_op_core_config_map']`

**数据结构**：
```python
# 存储格式
gm.meta['_op_core_config_map'] = {
    "add_1": (24, 48),      # (aicore_num, vectorcore_num)
    "matmul_2": (12, 24),
    "mul_3": (24, 48),
    ...
}
```

### 4.2 核数配置提取（FR-002）

**需求描述**：在静态Kernel编译时提取核数配置。

**实现位置**：`static_kernel.py` - `_extract_core_config_map()`

**接口定义**：
```python
def _extract_core_config_map(fx_func: torch.fx.GraphModule) -> Dict[str, CoreConfig]:
    """
    从 FX Graph 元数据中提取核数配置映射。
    
    Args:
        fx_func: FX GraphModule
    
    Returns:
        Dict[str, CoreConfig]: 节点名称到核数配置的映射
    """
```

### 4.3 算子分组（FR-003）

**需求描述**：根据核数配置对算子 JSON 文件进行分组。

**实现位置**：`static_kernel.py` - `_group_json_files_by_config()`

**处理流程**：
1. 遍历所有算子 JSON 文件
2. 从 JSON 内容中提取算子名称（op_name/name/op_type）
3. 使用 `_find_all_matching_configs()` 找出该算子类型的所有核数配置
4. 将 JSON 文件添加到所有匹配的分组中（允许同一 JSON 出现在多个分组）

**匹配策略**：
- **精确匹配**：JSON 中的 op_name 直接匹配到配置 map 的 key
- **单词边界匹配**：使用正则 `(?:^|_){op_name}(?:_|\d|$)` 避免误匹配
  - ✅ "add" 匹配 "add_1", "add_pool"
  - ❌ "max" 不匹配 "softmax"（避免误匹配）
- **默认配置**：无法匹配时使用默认核数配置 (24, 48)

### 4.4 分组目录创建（FR-004）

**需求描述**：为每个核数配置创建独立的编译目录。

**实现位置**：`static_kernel.py` - `_create_group_directories()`

**目录结构**：
```
result_root/
├── core_config_aicore24_vectorcore48/
│   └── {pid}_opcompile_aicore24_vectorcore48/
│       ├── Add.json
│       └── Mul.json
├── core_config_aicore12_vectorcore24/
│   └── {pid}_opcompile_aicore12_vectorcore24/
│       ├── Add.json      ← 同一个 Add.json 出现在两个分组
│       └── MatMul.json
├── output_aicore24_vectorcore48/
│   └── static_kernel_aicore24_vectorcore48.run
└── output_aicore12_vectorcore24/
    └── static_kernel_aicore12_vectorcore24.run
```

### 4.5 多次调用 op_compiler（FR-005）

**需求描述**：为每个核数配置分组调用 op_compiler。

**实现位置**：`static_kernel.py` - `_run_op_compiler()`

**命令格式**：
```bash
op_compiler \
    -p {input_dir} \
    -v {soc_name} \
    -l info \
    -j {jobs} \
    -o {output_dir} \
    --aicore-num {aicore_num} \
    --vectorcore-num {vectorcore_num}
```

**错误处理**：
- 某个分组编译失败不影响其他分组
- 记录失败信息到日志
- 所有分组都失败时输出警告

### 4.6 增量安装（FR-006）

**需求描述**：支持增量安装，避免覆盖已安装的包。

**实现位置**：`static_kernel.py` - `_install_run_packages()`

**处理流程**：
1. 递归查找所有 `.run` 安装包
2. 检查是否已安装（安装目录存在且非空）
3. 已安装则跳过，未安装则执行安装
4. 记录卸载信息

**安装路径**：
```python
install_base = Path(ASCEND_HOME_PATH).parent / "opp" / "static_kernel" / "ai_core"
# 例如: /usr/local/Ascend/opp/static_kernel/ai_core/
```

### 4.7 多卡安装同步（FR-007）

**需求描述**：多卡场景下避免竞态条件。

**实现位置**：`static_kernel.py` - `install_and_sync_run_pkgs()`

**处理流程**：
1. 只有每个节点的 `local_rank 0` 执行安装
2. 其他 rank 等待安装完成
3. 所有 rank 执行 `_reselect_static_kernel()` 重新加载 Kernel
4. 同步等待所有 rank 完成重新加载

```python
local_rank = rank % local_world_size
if local_rank == 0:
    _install_run_packages(result_root, rank)  # 只有 local leader 安装
dist.barrier(group=gloo_group)  # 等待安装完成
_reselect_static_kernel(rank)   # 所有 rank 重新加载
dist.barrier(group=gloo_group)  # 等待重新加载完成
```

### 4.8 Kernel 重新加载（FR-008）

**需求描述**：安装后通知 CANN 运行时重新扫描 Kernel 目录。

**实现位置**：`static_kernel.py` - `_reselect_static_kernel()`

**原理**：
- NPU 运行时在启动时会扫描并缓存可用的静态 Kernel
- 安装新的 `.run` 包后，需要通知运行时重新扫描
- `torch_npu.npu._aclnn_reselect_static_kernel()` 触发重新加载

---

## 5. 数据结构设计

### 5.1 CoreConfig

```python
@dataclass(frozen=True)
class CoreConfig:
    """核数配置（不可变，可哈希）"""
    aicore_num: int
    vectorcore_num: int
    
    def __str__(self) -> str:
        return f"aicore{self.aicore_num}_vectorcore{self.vectorcore_num}"
```

**设计考虑**：
- 使用 `@dataclass(frozen=True)` 保证不可变性
- 自动实现 `__hash__` 以支持作为字典键
- 实现 `__str__` 便于目录命名

### 5.2 配置映射

| 存储位置 | 格式 | 用途 |
|----------|------|------|
| `gm.meta['_op_core_config_map']` | `Dict[str, Tuple[int, int]]` | 图优化阶段存储 |
| `op_core_config_map` | `Dict[str, CoreConfig]` | 静态编译阶段使用 |

---

## 6. 接口设计

### 6.1 用户接口

```python
import torch
import torchair

# 定义模型，使用控核功能
class Model(torch.nn.Module):
    def forward(self, x):
        # 默认核数
        y = torch.add(x, 1)
        
        # 指定核数
        with torchair.scope.limit_core_num(aicore_num=12, vectorcore_num=24):
            z = torch.matmul(y, y.T)
        
        return z

# 配置静态Kernel编译
config = torchair.CompilerConfig()
config.experimental_config.aclgraph._aclnn_static_shape_kernel = True

# 编译模型
model = Model()
compiled_model = torch.compile(model, backend="npu", options=config)

# 运行（首次运行会触发静态Kernel编译）
x = torch.randn(128, 256, device="npu")
output = compiled_model(x)
```

### 6.2 内部接口

| 函数 | 模块 | 描述 |
|------|------|------|
| `replace_core_limit_nodes(gm, config)` | graph_pass | 处理控核节点，记录配置 |
| `compile_static_kernel(fx_func, *args)` | static_kernel | 静态Kernel编译入口 |
| `_extract_core_config_map(fx_func)` | static_kernel | 提取核数配置 |
| `_find_all_matching_configs(op_name, map)` | static_kernel | 查找匹配的核数配置 |
| `_group_json_files_by_config(files, map)` | static_kernel | 文件分组 |
| `_create_group_directories(groups, root)` | static_kernel | 创建分组目录 |
| `_run_op_compiler(in_dir, out_dir, config)` | static_kernel | 调用编译器 |
| `install_and_sync_run_pkgs(result_root)` | static_kernel | 安装并同步 |

---

## 7. 处理流程

### 7.1 整体流程图

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           编译阶段                                       │
├─────────────────────────────────────────────────────────────────────────┤
│  torch.compile(model, backend="npu")                                    │
│         │                                                               │
│         ▼                                                               │
│  AclConcreteGraph.optimize_graph_without_runtime()                      │
│         │                                                               │
│         ▼                                                               │
│  replace_core_limit_nodes(gm, config)                                   │
│         │                                                               │
│         ├── 遍历 FX Graph 节点                                           │
│         ├── 遇到 scope_enter(core_limit) → 记录核数，生成 set_stream_limit│
│         ├── 遇到算子节点 → 关联当前核数配置                                │
│         ├── 遇到 scope_exit → 生成恢复配置，恢复上层配置                   │
│         └── 存储到 gm.meta['_op_core_config_map']                        │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                           首次执行阶段                                   │
├─────────────────────────────────────────────────────────────────────────┤
│  _StaticKernelRunner.__call__()                                         │
│         │                                                               │
│         ▼                                                               │
│  compile_static_kernel(fx_graph, *args)                                 │
│         │                                                               │
│         ├── Step 1: _extract_core_config_map()                          │
│         │      └── 从 gm.meta 提取核数配置                               │
│         │                                                               │
│         ├── Step 2: _fx_func_run()                                      │
│         │      └── 执行算子，生成 JSON 描述文件                           │
│         │                                                               │
│         ├── Step 3: _find_json_directory()                              │
│         │      └── 查找 JSON 文件目录                                    │
│         │                                                               │
│         ├── Step 4: 编译                                                 │
│         │      ├── 有核数配置:                                           │
│         │      │   ├── _group_json_files_by_config() → 按核数分组        │
│         │      │   ├── _create_group_directories() → 创建目录，复制文件   │
│         │      │   └── _run_op_compiler() × N 次 → 每组单独编译          │
│         │      │                                                        │
│         │      └── 无核数配置:                                           │
│         │          └── _run_op_compiler() × 1 次 → 默认编译              │
│         │                                                               │
│         └── Step 5: install_and_sync_run_pkgs()                         │
│                ├── 多卡: 只有 local_rank 0 安装                          │
│                ├── 安装 .run 包到 ASCEND_OPP_PATH                        │
│                └── _reselect_static_kernel() → 通知 CANN 重新加载        │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                           后续执行阶段                                   │
├─────────────────────────────────────────────────────────────────────────┤
│  FX Graph 执行                                                          │
│         │                                                               │
│         ├── set_stream_limit(stream, 24, 48)  ← 设置核数                 │
│         ├── torch.add(x, 1)                   ← CANN 查找 (24,48) Kernel │
│         ├── set_stream_limit(stream, 原配置)  ← 恢复核数                 │
│         │                                                               │
│         ├── set_stream_limit(stream, 12, 24)  ← 设置核数                 │
│         ├── torch.matmul(y, y.T)              ← CANN 查找 (12,24) Kernel │
│         └── set_stream_limit(stream, 原配置)  ← 恢复核数                 │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

### 7.2 核数配置记录流程

```
FX Graph 节点遍历:

  scope_enter(core_limit, [24, 48])     ← 进入控核作用域
       │
       ├── current_config = (24, 48)
       ├── 生成: set_stream_limit(stream, 24, 48)
       │
       ▼
    add_1                               ← 记录: add_1 → (24, 48)
       │
       ▼
  scope_enter(core_limit, [12, 24])     ← 嵌套作用域
       │
       ├── current_config = (12, 24)
       ├── 生成: set_stream_limit(stream, 12, 24)
       │
       ▼
    matmul_2                            ← 记录: matmul_2 → (12, 24)
       │
       ▼
  scope_exit                            ← 退出嵌套作用域
       │
       ├── 生成: set_stream_limit(stream, 原配置)
       ├── current_config = (24, 48)    ← 恢复上层配置
       │
       ▼
    mul_3                               ← 记录: mul_3 → (24, 48)
       │
       ▼
  scope_exit                            ← 退出最外层作用域
       │
       ├── 生成: set_stream_limit(stream, 原配置)
       └── current_config = None
```

### 7.3 分组编译流程

```
输入:
  JSON 文件: [Add.json, MatMul.json, Mul.json]
  核数配置: {add_1: (24,48), matmul_2: (12,24), mul_3: (24,48)}

Step 1: 匹配和分组
  Add.json → 匹配 add_1 → (24,48)
           → 匹配 (无其他 add) → 只属于 (24,48) 组
  
  MatMul.json → 匹配 matmul_2 → (12,24)
              → 只属于 (12,24) 组
  
  Mul.json → 匹配 mul_3 → (24,48)
           → 只属于 (24,48) 组

Step 2: 分组结果
  groups = {
      CoreConfig(24, 48): [Add.json, Mul.json],
      CoreConfig(12, 24): [MatMul.json]
  }

Step 3: 创建目录并复制
  core_config_aicore24_vectorcore48/
      └── {pid}_opcompile_aicore24_vectorcore48/
          ├── Add.json
          └── Mul.json
  
  core_config_aicore12_vectorcore24/
      └── {pid}_opcompile_aicore12_vectorcore24/
          └── MatMul.json

Step 4: 编译
  op_compiler ... --aicore-num 24 --vectorcore-num 48 → .run 包 1
  op_compiler ... --aicore-num 12 --vectorcore-num 24 → .run 包 2

Step 5: 安装
  安装到 /usr/local/Ascend/opp/static_kernel/ai_core/
```

---

## 8. 非功能需求

### 8.1 性能要求

| 指标 | 要求 |
|------|------|
| 分组开销 | JSON 解析和文件复制时间 < 1s（100个算子） |
| 编译并行度 | 支持多分组顺序编译，单分组内并行 |
| 内存占用 | 配置 map 大小与算子数量线性相关 |

### 8.2 兼容性要求

| 场景 | 兼容性 |
|------|--------|
| 无控核配置 | 保持原有单次 op_compiler 调用行为 |
| PyTorch 版本 | 支持 PyTorch 2.0+ |
| CANN 版本 | 依赖 op_compiler 支持 `--aicore-num` 和 `--vectorcore-num` 参数 |

### 8.3 可靠性要求

| 场景 | 处理方式 |
|------|----------|
| 单分组编译失败 | 继续编译其他分组，记录警告 |
| 所有分组失败 | 输出警告，跳过安装步骤 |
| 安装失败 | 记录警告，继续其他包安装 |
| JSON 解析失败 | 使用默认核数配置 |
| 多卡竞态 | 只有 local_rank 0 安装，barrier 同步 |

---

## 9. 测试需求

### 9.1 单元测试

| 测试项 | 描述 |
|--------|------|
| UT-001 | CoreConfig 创建和哈希功能 |
| UT-002 | _extract_core_config_map 正确提取配置 |
| UT-003 | _find_all_matching_configs 单词边界匹配 |
| UT-004 | _group_json_files_by_config 正确分组 |
| UT-005 | 同一 JSON 出现在多个分组 |

### 9.2 集成测试

| 测试项 | 描述 |
|--------|------|
| IT-001 | 单核数配置：所有算子使用相同配置 |
| IT-002 | 多核数配置：不同算子使用不同配置 |
| IT-003 | 嵌套配置：嵌套 limit_core_num scope |
| IT-004 | 向后兼容：未使用控核时的原有行为 |
| IT-005 | 增量安装：多次编译安装不覆盖 |
| IT-006 | 同名算子不同核数：正确生成多个 Kernel |

### 9.3 多卡测试

| 测试项 | 描述 |
|--------|------|
| MT-001 | 单机多卡：local_rank 0 安装，其他等待 |
| MT-002 | 多机多卡：每个节点的 local_rank 0 安装 |
| MT-003 | 安装同步：所有 rank 成功重新加载 Kernel |

---

## 10. 修改文件清单

| 文件 | 修改内容 |
|------|----------|
| `python/torchair/_acl_concrete_graph/graph_pass.py` | 移除禁用逻辑，添加配置记录到 gm.meta |
| `python/torchair/_acl_concrete_graph/static_kernel.py` | 添加分组编译、增量安装、多卡同步逻辑 |

---

## 11. 风险与限制

### 11.1 已知限制

1. **匹配准确性**：JSON 算子名与 FX 节点名的匹配使用单词边界策略，极端情况可能存在误匹配
2. **编译时间**：多分组编译会增加总编译时间（与分组数成正比）
3. **磁盘空间**：同一 JSON 可能被复制到多个分组目录

### 11.2 依赖条件

1. `op_compiler` 需要支持 `--aicore-num` 和 `--vectorcore-num` 参数
2. `.run` 安装包需要支持增量安装能力
3. `torch_npu.npu._aclnn_reselect_static_kernel()` API 可用

---

## 12. 附录

### A. 示例代码

```python
import torch
import torchair

# 定义模型
class Model(torch.nn.Module):
    def forward(self, x):
        # 默认核数
        y = torch.add(x, 1)
        
        # 使用 24 AI Core + 48 Vector Core
        with torchair.scope.limit_core_num(24, 48):
            z = torch.mul(y, 2)
        
        # 使用 12 AI Core + 24 Vector Core
        with torchair.scope.limit_core_num(12, 24):
            w = torch.matmul(z, z.T)
        
        return w

# 配置
config = torchair.CompilerConfig()
config.experimental_config.aclgraph._aclnn_static_shape_kernel = True

# 编译
model = Model()
compiled_model = torch.compile(model, backend="npu", options=config)

# 运行（首次运行会触发静态Kernel编译）
x = torch.randn(128, 256, device="npu")
output = compiled_model(x)
```

### B. 目录结构示例

```
aclnn_static_shape_kernel_outputs/
└── ts20260205120000000000_pid12345_outputs/
    │
    ├── 12345_opcompile/                         # 原始 JSON 目录
    │   ├── Add.json
    │   ├── Mul.json
    │   └── MatMul.json
    │
    ├── core_config_aicore24_vectorcore48/       # 分组 1: (24, 48)
    │   └── 12345_opcompile_aicore24_vectorcore48/
    │       ├── Add.json                         # 默认核数的 add
    │       └── Mul.json                         # limit_core_num(24, 48) 内的 mul
    │
    ├── core_config_aicore12_vectorcore24/       # 分组 2: (12, 24)
    │   └── 12345_opcompile_aicore12_vectorcore24/
    │       └── MatMul.json                      # limit_core_num(12, 24) 内的 matmul
    │
    ├── output_aicore24_vectorcore48/            # 分组 1 编译输出
    │   └── static_kernel_aicore24_vectorcore48.run
    │
    └── output_aicore12_vectorcore24/            # 分组 2 编译输出
        └── static_kernel_aicore12_vectorcore24.run
```

### C. 安装后的 Kernel 目录

```
/usr/local/Ascend/opp/static_kernel/ai_core/
│
├── static_kernel_aicore24_vectorcore48/         # (24, 48) 配置的 Kernel
│   ├── Add_[shape]_fp16.o
│   └── Mul_[shape]_fp16.o
│
└── static_kernel_aicore12_vectorcore24/         # (12, 24) 配置的 Kernel
    └── MatMul_[shape]_fp16.o
```

### D. 运行时 Kernel 选择示例

```
执行: with limit_core_num(12, 24): torch.matmul(z, z.T)

1. FX Graph 生成的代码执行:
   set_stream_limit(stream, 12, 24)

2. torch.matmul 调用 CANN aclnn 接口

3. CANN 查询当前 stream 配置:
   aicore_num = 12, vectorcore_num = 24

4. CANN 构造查询 Key:
   (MatMul, [128, 128], fp16, 12, 24)

5. CANN 在 Kernel 索引中查找:
   找到: static_kernel_aicore12_vectorcore24/MatMul_[128,128]_fp16.o

6. 执行静态 Kernel（高性能）

7. 执行完成后:
   set_stream_limit(stream, 原配置)
```

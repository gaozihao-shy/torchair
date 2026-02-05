# 软件需求规格说明书（SRS）

## 控核和静态Kernel同时开启功能设计文档

| 版本 | 日期 | 作者 | 描述 |
|------|------|------|------|
| 1.0 | 2026-02-05 | TorchAir Team | 初始版本 |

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
| **静态Kernel** | 针对固定 Shape 预编译的算子 Kernel |
| **op_compiler** | CANN 提供的算子编译工具 |
| **FX Graph** | PyTorch 的函数式计算图表示 |
| **CoreConfig** | 核数配置数据结构，包含 aicore_num 和 vectorcore_num |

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

## 3. 功能需求

### 3.1 核数配置记录（FR-001）

**需求描述**：在图优化阶段记录每个算子的核数配置。

**实现位置**：`graph_pass.py` - `replace_core_limit_nodes()`

**详细设计**：

```
输入：FX GraphModule，包含 limit_core_num scope 节点
输出：gm.meta['_op_core_config_map'] = {node_name: (aicore_num, vectorcore_num)}
```

**处理流程**：
1. 遍历 FX Graph 的所有节点
2. 当遇到 `air.scope_enter.default` 且为 core_limit 类型时，记录当前核数配置
3. 将当前核数配置记录到后续算子节点对应的 map 中
4. 当遇到 `air.scope_exit.default` 时，恢复上一层配置或重置
5. 将完整的 map 存储到 `gm.meta['_op_core_config_map']`

**数据结构**：
```python
# 存储格式
gm.meta['_op_core_config_map'] = {
    "add_1": (24, 48),      # (aicore_num, vectorcore_num)
    "matmul_2": (12, 24),
    ...
}
```

### 3.2 核数配置提取（FR-002）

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

### 3.3 算子分组（FR-003）

**需求描述**：根据核数配置对算子 JSON 文件进行分组。

**实现位置**：`static_kernel.py` - `_group_json_files_by_config()`

**处理流程**：
1. 遍历所有算子 JSON 文件
2. 从 JSON 内容中提取算子名称
3. 将算子名称与核数配置映射进行匹配
4. 按核数配置分组

**匹配策略**：
- 直接匹配：JSON 中的 op_name 直接匹配到配置 map 的 key
- 模糊匹配：大小写不敏感的部分匹配
- 默认配置：无法匹配时使用默认核数配置 (24, 48)

### 3.4 分组目录创建（FR-004）

**需求描述**：为每个核数配置创建独立的编译目录。

**实现位置**：`static_kernel.py` - `_create_group_directories()`

**目录结构**：
```
result_root/
├── core_config_aicore24_vectorcore48/
│   └── {pid}_opcompile_aicore24_vectorcore48/
│       ├── add.json
│       └── mul.json
├── core_config_aicore12_vectorcore24/
│   └── {pid}_opcompile_aicore12_vectorcore24/
│       └── matmul.json
├── output_aicore24_vectorcore48/
│   └── xxx.run
└── output_aicore12_vectorcore24/
    └── yyy.run
```

### 3.5 多次调用 op_compiler（FR-005）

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

### 3.6 增量安装（FR-006）

**需求描述**：支持增量安装，避免覆盖已安装的包。

**实现位置**：`static_kernel.py` - `_install_run_packages()`

**处理流程**：
1. 递归查找所有 `.run` 安装包
2. 检查是否已安装（安装目录存在且非空）
3. 已安装则跳过，未安装则执行安装
4. 记录卸载信息

**安装路径检测**：
```python
install_base = Path(ASCEND_HOME_PATH).parent / "opp" / "static_kernel" / "ai_core"
install_dir = install_base / package_name
```

---

## 4. 数据结构设计

### 4.1 CoreConfig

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
- 实现 `__hash__` 以支持作为字典键
- 实现 `__str__` 便于目录命名

### 4.2 配置映射

| 存储位置 | 格式 | 用途 |
|----------|------|------|
| `gm.meta['_op_core_config_map']` | `Dict[str, Tuple[int, int]]` | 图优化阶段存储 |
| `op_core_config_map` | `Dict[str, CoreConfig]` | 静态编译阶段使用 |

---

## 5. 接口设计

### 5.1 用户接口

```python
import torchair

# 使用控核功能
with torchair.scope.limit_core_num(aicore_num=12, vectorcore_num=24):
    y = model(x)  # 此范围内的算子使用指定核数

# 配置静态Kernel编译
config = torchair.CompilerConfig()
config.experimental_config.aclgraph._aclnn_static_shape_kernel = True

# 编译模型
compiled_model = torch.compile(model, backend="npu", options=config)
```

### 5.2 内部接口

| 函数 | 模块 | 描述 |
|------|------|------|
| `replace_core_limit_nodes(gm, config)` | graph_pass | 处理控核节点，记录配置 |
| `compile_static_kernel(fx_func, *args)` | static_kernel | 静态Kernel编译入口 |
| `_extract_core_config_map(fx_func)` | static_kernel | 提取核数配置 |
| `_group_json_files_by_config(files, map)` | static_kernel | 文件分组 |
| `_run_op_compiler(in_dir, out_dir, config)` | static_kernel | 调用编译器 |

---

## 6. 处理流程

### 6.1 整体流程图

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
│         ├── 记录 scope_enter 的核数配置                                   │
│         ├── 将配置关联到算子节点                                          │
│         └── 存储到 gm.meta['_op_core_config_map']                        │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                           运行阶段（首次执行）                            │
├─────────────────────────────────────────────────────────────────────────┤
│  _StaticKernelRunner.__call__()                                         │
│         │                                                               │
│         ▼                                                               │
│  compile_static_kernel(fx_graph, *args)                                 │
│         │                                                               │
│         ├── 1. _extract_core_config_map() → 提取核数配置                 │
│         │                                                               │
│         ├── 2. _fx_func_run() → 执行算子生成 JSON                        │
│         │                                                               │
│         ├── 3. _find_json_directory() → 查找 JSON 目录                   │
│         │                                                               │
│         ├── 4. 编译                                                      │
│         │      ├── 有核数配置: _compile_with_core_config()               │
│         │      │      ├── _group_json_files_by_config()                 │
│         │      │      ├── _create_group_directories()                   │
│         │      │      └── _run_op_compiler() × N 次                     │
│         │      │                                                        │
│         │      └── 无核数配置: _run_op_compiler() × 1 次                 │
│         │                                                               │
│         └── 5. install_and_sync_run_pkgs() → 安装静态Kernel              │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

### 6.2 核数配置记录流程

```
FX Graph 节点遍历:

  scope_enter(core_limit, [24, 48])     ← 进入控核作用域
       │
       ├── current_config = (24, 48)
       │
       ▼
    add_1                               ← 记录: add_1 → (24, 48)
       │
       ▼
  scope_enter(core_limit, [12, 24])     ← 嵌套作用域
       │
       ├── current_config = (12, 24)
       │
       ▼
    matmul_2                            ← 记录: matmul_2 → (12, 24)
       │
       ▼
  scope_exit                            ← 退出嵌套作用域
       │
       ├── current_config = (24, 48)    ← 恢复上层配置
       │
       ▼
    mul_3                               ← 记录: mul_3 → (24, 48)
       │
       ▼
  scope_exit                            ← 退出最外层作用域
       │
       └── current_config = None
```

---

## 7. 非功能需求

### 7.1 性能要求

| 指标 | 要求 |
|------|------|
| 分组开销 | JSON 解析和文件复制时间 < 1s（100个算子） |
| 编译并行度 | 支持多分组顺序编译，单分组内并行 |
| 内存占用 | 配置 map 大小与算子数量线性相关 |

### 7.2 兼容性要求

| 场景 | 兼容性 |
|------|--------|
| 无控核配置 | 保持原有单次 op_compiler 调用行为 |
| PyTorch 版本 | 支持 PyTorch 2.0+ |
| CANN 版本 | 依赖 op_compiler 支持 `--aicore-num` 和 `--vectorcore-num` 参数 |

### 7.3 可靠性要求

| 场景 | 处理方式 |
|------|----------|
| 单分组编译失败 | 继续编译其他分组，记录警告 |
| 所有分组失败 | 输出警告，跳过安装步骤 |
| 安装失败 | 记录警告，继续其他包安装 |
| JSON 解析失败 | 使用默认核数配置 |

---

## 8. 测试需求

### 8.1 单元测试

| 测试项 | 描述 |
|--------|------|
| UT-001 | CoreConfig 创建和哈希功能 |
| UT-002 | _extract_core_config_map 正确提取配置 |
| UT-003 | _group_json_files_by_config 正确分组 |
| UT-004 | _match_op_to_config 匹配策略测试 |

### 8.2 集成测试

| 测试项 | 描述 |
|--------|------|
| IT-001 | 单核数配置：所有算子使用相同配置 |
| IT-002 | 多核数配置：不同算子使用不同配置 |
| IT-003 | 嵌套配置：嵌套 limit_core_num scope |
| IT-004 | 向后兼容：未使用控核时的原有行为 |
| IT-005 | 增量安装：多次编译安装不覆盖 |

### 8.3 边界测试

| 测试项 | 描述 |
|--------|------|
| BT-001 | 空配置 map |
| BT-002 | 所有 JSON 匹配失败 |
| BT-003 | 编译全部失败 |
| BT-004 | 多卡场景安装同步 |

---

## 9. 修改文件清单

| 文件 | 修改内容 |
|------|----------|
| `python/torchair/_acl_concrete_graph/graph_pass.py` | 移除禁用逻辑，添加配置记录 |
| `python/torchair/_acl_concrete_graph/static_kernel.py` | 添加分组编译和增量安装逻辑 |

---

## 10. 风险与限制

### 10.1 已知限制

1. **匹配准确性**：JSON 算子名与 FX 节点名的匹配使用模糊策略，可能存在误匹配
2. **编译时间**：多分组编译会增加总编译时间
3. **磁盘空间**：分组会复制 JSON 文件，增加磁盘占用

### 10.2 依赖条件

1. `op_compiler` 需要支持 `--aicore-num` 和 `--vectorcore-num` 参数
2. `.run` 安装包需要支持增量安装能力

---

## 11. 附录

### A. 示例代码

```python
import torch
import torchair

# 定义模型
class Model(torch.nn.Module):
    def forward(self, x):
        y = torch.add(x, 1)
        
        with torchair.scope.limit_core_num(12, 24):
            z = torch.matmul(y, y.T)
        
        return z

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
    ├── 12345_opcompile/                    # 原始 JSON 目录
    │   ├── add.json
    │   └── matmul.json
    ├── core_config_aicore24_vectorcore48/  # 分组1
    │   └── 12345_opcompile_aicore24_vectorcore48/
    │       └── add.json
    ├── core_config_aicore12_vectorcore24/  # 分组2
    │   └── 12345_opcompile_aicore12_vectorcore24/
    │       └── matmul.json
    ├── output_aicore24_vectorcore48/       # 分组1输出
    │   └── static_kernel_aicore24_vectorcore48.run
    └── output_aicore12_vectorcore24/       # 分组2输出
        └── static_kernel_aicore12_vectorcore24.run
```


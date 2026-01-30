# Aclgraph 模式下控核与静态 Kernel 功能同时开启设计文档

## 一、需求背景

### 1.1 业务场景
在多流并发的 LLM 推理场景中，用户同时有以下两个需求：
1. **控核需求**：通过限制算子使用的核数，避免多流场景下算子因核资源竞争导致的死锁问题
2. **静态 Kernel 需求**：通过预编译静态 Kernel 包，消除运行时 Tiling 计算开销，提升推理性能

目前两个功能无法同时开启，需要进行功能增强以支持同时使用。

### 1.2 现状问题
**当前行为**：当同时开启控核和静态 Kernel 功能时，系统会自动禁用静态 Kernel，仅保留控核功能。

```python
# 当前冲突处理逻辑位于 python/torchair/_acl_concrete_graph/graph_pass.py:693-696
if enable_core_limit and enable_static_shape_kernel:
    config.experimental_config.aclgraph._aclnn_static_shape_kernel = False
    warnings.warn('When both static shape kernel and core limit are enabled, '
                  'only core limit will take effect, static shape kernel will be disabled.')
```

---

## 二、核数控制体系全景（Aclgraph 模式）

### 2.1 核数控制层次结构

Aclgraph 模式下的核数控制分为两个层级：

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                     Aclgraph 模式核数控制层次结构                            │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   ┌─────────────────────────────────────────────────────────────────────┐   │
│   │  Level 1: Device 级（进程级）                                        │   │
│   │  ────────────────────────────────────────                           │   │
│   │  API: torch.npu.set_device_limit(device, cube_num, vector_num)      │   │
│   │  作用: 限制整个 Device 上所有算子可使用的最大核数                     │   │
│   │  生效范围: 当前进程的所有 Stream                                     │   │
│   │  使用方式: 用户直接调用 torch_npu API                                │   │
│   └─────────────────────────────────────────────────────────────────────┘   │
│                              │                                              │
│                              ▼                                              │
│   ┌─────────────────────────────────────────────────────────────────────┐   │
│   │  Level 2: Stream 级                                                  │   │
│   │  ────────────────────────────────────────                           │   │
│   │  API: torch.npu.set_stream_limit(stream, cube_num, vector_num)      │   │
│   │  作用: 限制指定 Stream 上算子可使用的最大核数                         │   │
│   │  生效范围: 当前 Stream 上的所有算子                                   │   │
│   │  使用方式: torchair.scope.limit_core_num() (底层调用 set_stream_limit)│   │
│   └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│   ═══════════════════════════════════════════════════════════════════════   │
│   优先级: Stream 级控核 > Device 级控核 > 默认全核                          │
│   ═══════════════════════════════════════════════════════════════════════   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 2.2 各层级 API 对比

| 层级 | API | 说明 | Torchair 封装 |
|------|-----|------|--------------|
| **Device 级** | `torch.npu.set_device_limit(device, cube_num, vector_num)` | 进程级全局限制 | ❌ 无（用户直接调用） |
| **Stream 级** | `torch.npu.set_stream_limit(stream, cube_num, vector_num)` | Stream 级限制 | ✅ `limit_core_num()` |

### 2.3 Aclgraph 模式下控核的两种使用场景

**场景一：Stream 级控核（Torchair 封装，推荐）**
```python
# 用户通过 Torchair 接口控核，在 FX Graph 中可被捕获
with torchair.scope.limit_core_num(4, 8):
    output = torch.mm(x, y)
# 底层调用 torch.npu.set_stream_limit()
```

**场景二：Device 级控核（用户直接调用）**
```python
# 用户在编译前设置 Device 级 API
torch.npu.set_device_limit(0, 12, 20)  # 进程级限制

model = torch.compile(Model(), backend=aclgraph_backend)
model(x)  # 静态 Kernel 同样无法感知此限制
```

> ⚠️ **注意**：两种场景与静态 Kernel 都存在冲突，本方案需要同时处理。

### 2.4 核数生效的完整流程（动态 Kernel）

```
用户设置核数限制
    │
    ├─── Device 级: torch.npu.set_device_limit(0, 12, 20)
    │                    │
    │                    ▼
    │              ┌──────────────────┐
    │              │ 记录到 Device    │
    │              │ 全局配置         │
    │              └──────────────────┘
    │
    ├─── Stream 级: torch.npu.set_stream_limit(stream, 4, 8)
    │                    │
    │                    ▼
    │              ┌──────────────────┐
    │              │ 记录到 Stream    │
    │              │ 配置             │
    │              └──────────────────┘
    │
    └─── 算子执行时
              │
              ▼
    ┌─────────────────────────────────────────┐
    │              Tiling 阶段                 │
    │                                         │
    │  1. PlatFormInfos::GetCoreNum()         │
    │     获取 Device 配置的核数上限           │
    │                                         │
    │  2. 从 Stream 配置读取核数限制          │
    │     (如果有设置)                         │
    │                                         │
    │  3. 综合计算实际使用核数                │
    │     min(Device限制, Stream限制)         │
    │                                         │
    │  4. SetBlockDim(实际核数)               │
    │     写入 Tiling 结果                    │
    └─────────────────────────────────────────┘
              │
              ▼
    ┌─────────────────────────────────────────┐
    │          Kernel 执行                     │
    │    使用 block_dim 个核并行执行           │
    └─────────────────────────────────────────┘
```

---

## 三、什么是 Tiling

### 3.1 Tiling 的定义

**Tiling（切分/分块计算）** 是 NPU 算子执行前的关键步骤，用于计算算子在 AI 处理器上如何高效执行。

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         Tiling 计算的内容                                    │
├─────────────────────────────────────────────────────────────────────────────┤
│  1. 数据切分策略：如何把大 Tensor 切成小块放入片上存储 (L1/L0/UB)           │
│  2. 核数分配 (block_dim)：使用多少个 AI Core / Vector Core 并行计算         │
│  3. 内存布局：数据在 Local Memory 和 Global Memory 之间的搬运策略            │
│  4. 循环边界：每个核处理的数据范围和循环次数                                │
│  5. Pipeline 参数：多级流水的配置                                           │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 3.2 Tiling 的代码位置

Tiling 相关的核心代码在 CANN 底层：

```cpp
// third_party/ascend/include/metadef/external/exe_graph/runtime/tiling_context.h

class TilingContext : public ExtendedKernelContext {
 public:
  // 获取平台信息（包括核数）
  fe::PlatFormInfos *GetPlatformInfo() const;
  
  // 设置 block dim（使用多少核执行）
  ge::graphStatus SetBlockDim(const uint32_t block_dim);
  
  // 获取/设置 Tiling 数据
  TilingData *GetRawTilingData();
  
  // ...
};

// third_party/ascend/include/metadef/external/platform/platform_infos_def.h

class PlatFormInfos {
 public:
  // 获取核数
  uint32_t GetCoreNum() const;
  uint32_t GetCoreNumWithLock() const;
  uint32_t GetCoreNumByType(const std::string &core_type);
  // ...
};
```

---

## 四、当前能力分析

### 4.1 控核功能 (Core Limit)

#### 4.1.1 功能入口与配置
| 项目 | 说明 |
|------|------|
| Stream 级接口 | `with torchair.scope.limit_core_num(aicore_num, vectorcore_num):` |
| Device 级接口 | `torch.npu.set_device_limit(device, cube_num, vector_num)` |
| 编译模式 | reduce-overhead（aclgraph）模式 |

#### 4.1.2 核心代码路径
```
用户代码
    ↓
torchair.scope.limit_core_num()            # python/torchair/scope/__init__.py:39
    ↓
FX Graph 中生成 air.scope_enter/exit 节点
    ↓
graph_pass.py::replace_core_limit_nodes()  # 第 678-752 行
    ↓
替换为 torch.npu.get_stream_limit / set_stream_limit 调用
    ↓
fx2acl_converter.py::_codegen_fx_forward_core_limit()  # 第 731-749 行
    ↓
生成控核代码到 forward 函数中
```

#### 4.1.3 关键实现代码

**python/torchair/scope/__init__.py**:
```python
def limit_core_num(op_aicore_num: int, op_vectorcore_num: int):
    return _Scope([
        ("_op_aicore_num", str(op_aicore_num)),
        ("_op_vectorcore_num", str(op_vectorcore_num))
    ])
```

**python/torchair/_acl_concrete_graph/graph_pass.py:699-716**:
```python
def _core_limit_handle_scope_enter(node, gm, core_limit_stack, scope_enter_stack):
    core_limit_label = ["_op_aicore_num", "_op_vectorcore_num"]
    if node.args[0] == core_limit_label:
        aicore_num, vectorcore_num = node.args[1]
        with gm.graph.inserting_before(node):
            stream_node = gm.graph.call_function(torch.npu.current_stream)
            core_get_node = gm.graph.call_function(torch.npu.get_stream_limit, args=(stream_node,))
            aicore_num_node = gm.graph.call_function(operator.getitem, args=(core_get_node, 'cube_core_num'))
            vectorcore_num_node = gm.graph.call_function(operator.getitem, args=(core_get_node, 'vector_core_num'))
            core_set_node = gm.graph.call_function(torch.npu.set_stream_limit, 
                                                    args=(stream_node, int(aicore_num), int(vectorcore_num)))
        node.replace_all_uses_with(core_set_node)
        gm.graph.erase_node(node)
        core_limit_stack.append([stream_node, aicore_num_node, vectorcore_num_node, aicore_num, vectorcore_num])
```

---

### 4.2 静态 Kernel 功能

#### 4.2.1 功能入口与配置
| 项目 | 说明 |
|------|------|
| 配置项 | `config.experimental_config.aclgraph._aclnn_static_shape_kernel = True` |
| 编译产物路径 | `config.experimental_config.aclgraph._aclnn_static_shape_kernel_build_dir` |
| 模式支持 | reduce-overhead（aclgraph）模式 |

#### 4.2.2 核心代码路径
```
用户配置开启静态 Kernel
    ↓
acl_graph.py::AclGraph.compile()           # 第 901-903 行
    ↓
static_kernel.py::compile_static_kernel()  # 第 20-84 行
    ↓
步骤1: 执行 Eager 模式运行，dump 算子信息 JSON
    ↓
步骤2: 调用 op_compiler 工具编译静态 Kernel
    ↓
步骤3: 安装并同步 .run 包
    ↓
步骤4: 调用 torch_npu.npu._aclnn_reselect_static_kernel() 重新选择
```

#### 4.2.3 关键实现代码

**python/torchair/_acl_concrete_graph/acl_graph.py:900-903**:
```python
def compile(self, *args: Any, **kwargs: Any):
    if not self._captured:
        # compile operator kernel based on static shape for better execution performance
        if self.config.get('_aclnn_static_shape_kernel', False):
            path = self.config.get('_aclnn_static_shape_kernel_build_dir', None)
            compile_static_kernel(self.fx_forward, *args, build_dir=path, **kwargs)
```

**python/torchair/_acl_concrete_graph/static_kernel.py:20-84**:
```python
def compile_static_kernel(fx_func, *args, build_dir=None, **kwargs):
    # 1. 执行单算子，生成算子信息 JSON
    _torchair.AclopStartDumpArgs(1, str(result_root))
    try:
        if isinstance(fx_func, torch.fx.GraphModule):
            torch.fx.Interpreter(fx_func).run(*args, **kwargs)
        else:
            fx_func(*args, **kwargs)
        torch_npu.npu.current_stream().synchronize()
    finally:
        _torchair.AclopStopDumpArgs(1)
    
    # 2. 调用 op_compiler 编译
    cmd = [
        "op_compiler",
        "-p", str(chosen_dir),
        "-v", _torchair.GetSocName(),
        "-l", "info",
        "-j", _compute_opc_compile_jobs(),
        "-o", str(result_root),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    
    # 3. 安装静态 Kernel 包
    install_and_sync_run_pkgs(result_root)
```

---

## 五、冲突原因深度分析

### 5.1 根本矛盾

**静态 Kernel = 编译时完成 Tiling，运行时跳过 Tiling**

**控核功能 = 运行时设置核数，Tiling 阶段读取并应用**

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           矛盾点示意图                                       │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   动态 Kernel 执行流程：                                                    │
│   ┌──────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐ │
│   │ 设置核数  │ →  │ Tiling 计算  │ →  │ 读取核数配置 │ →  │ 按核数执行   │ │
│   │ Stream级 │    │ (运行时)     │    │ (应用限制)   │    │             │ │
│   └──────────┘    └──────────────┘    └──────────────┘    └──────────────┘ │
│                          ↑                                                  │
│                    核数在此阶段生效                                          │
│                                                                             │
│   ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─  │
│                                                                             │
│   静态 Kernel 执行流程：                                                    │
│   ┌──────────┐    ┌──────────────┐    ┌──────────────┐                     │
│   │ 设置核数  │ →  │   跳 过 ！   │ →  │ 按编译时核数 │                     │
│   │ Stream级 │    │ (无Tiling)   │    │ 执行         │                     │
│   └──────────┘    └──────────────┘    └──────────────┘                     │
│        ↑                                      ↑                             │
│   运行时设置                             使用编译时固化的 block_dim          │
│   被忽略！                                                                  │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 5.2 技术冲突详解

| 冲突点 | 详细说明 | 影响 |
|--------|----------|------|
| **Tiling 行为缺失** | 静态 Kernel 在 op_compiler 编译时已完成 Tiling，运行时不再执行 Tiling 过程 | 核心矛盾 |
| **Stream 级核数传递失效** | `limit_core_num` 底层的 `set_stream_limit` 需要在 Tiling 阶段被读取 | Stream 级控核失效 |
| **Device 级核数传递失效** | `set_device_limit` 设置的进程级核数同样需要在 Tiling 阶段被读取 | Device 级控核失效 |
| **block_dim 固化** | 静态 Kernel 的 block_dim（核数）在编译时已固化到二进制中，运行时无法修改 | 运行时无法调整 |
| **op_compiler 不感知核数** | 当前 op_compiler 编译时未传入核数配置信息，始终使用默认全核 | **需要解决的关键点** |

### 5.3 两种控核场景的冲突对比

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                     Stream 级控核与静态 Kernel 冲突                          │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   with limit_core_num(4, 8):      →    静态 Kernel 编译时不知道             │
│       output = torch.mm(x, y)          用户要限制核数为 (4, 8)              │
│                                                                             │
│   特点：                                                                    │
│   • Torchair 可在 FX Graph 中捕获控核 scope 信息                            │
│   • 可以在编译时将核数配置传递给 op_compiler                                │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│                     Device 级控核与静态 Kernel 冲突                          │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   torch.npu.set_device_limit(0, 12, 20)  →  静态 Kernel 编译时不知道        │
│   model(x)  # 使用静态 Kernel                  用户设置了进程级核数限制      │
│                                                                             │
│   特点：                                                                    │
│   • 用户直接调用 torch_npu API，Torchair 无法感知                           │
│   • Device 级限制是全局的，不针对特定算子                                   │
│   • 编译时无法获取运行时才会设置的 Device 级限制                            │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 5.4 现有互斥处理逻辑

**python/torchair/_acl_concrete_graph/graph_pass.py:692-696**:
```python
enable_static_shape_kernel = config.experimental_config.aclgraph._aclnn_static_shape_kernel
if enable_core_limit and enable_static_shape_kernel:
    config.experimental_config.aclgraph._aclnn_static_shape_kernel = False
    warnings.warn('When both static shape kernel and core limit are enabled, '
                  'only core limit will take effect, static shape kernel will be disabled.')
```

---

## 六、技术方案设计

### 6.1 方案概述

**核心思路**：在静态 Kernel 编译时，将核数配置信息传递给 op_compiler，使生成的静态 Kernel 包含预设的 block_dim。

```
┌────────────────────────────────────────────────────────────────────────┐
│                         方案核心链路                                    │
├────────────────────────────────────────────────────────────────────────┤
│                                                                        │
│   Torchair 侧                           CANN 侧                        │
│   ────────────                          ────────                       │
│                                                                        │
│   1. 收集 Stream 级控核信息              4. op_compiler 解析配置        │
│      (从 FX Graph 的 scope 节点)            (--core-limit-config)      │
│                      │                                │                │
│                      ▼                                ▼                │
│   2. 读取 Device 级控核信息              5. Tiling 时应用核数限制       │
│      (torch.npu.get_device_limit)           (SetBlockDim)             │
│                      │                                │                │
│                      ▼                                ▼                │
│   3. 生成 core_limit_config.json         6. 生成带限核的静态 Kernel    │
│      传递给 op_compiler                                                │
│                                                                        │
└────────────────────────────────────────────────────────────────────────┘
```

本方案需要处理两种控核场景与静态 Kernel 的兼容：

| 场景 | 控核方式 | 处理策略 |
|------|----------|----------|
| **场景一** | Stream 级 (`limit_core_num`) | ✅ 编译时传递核数配置到 op_compiler |
| **场景二** | Device 级 (`set_device_limit`) | ✅ 编译时读取当前 Device 级配置 |

#### 6.1.1 Stream 级控核方案（主要方案）

**核心思路**：在静态 Kernel 编译时传递核数配置信息，使生成的静态 Kernel 包含预设的核数限制（block_dim）。

```
                    ┌─────────────────────────────────────┐
                    │        用户模型代码                  │
                    │   with limit_core_num(4, 8):        │
                    │       result = torch.mm(a, b)       │
                    └─────────────────────────────────────┘
                                    │
                    ┌───────────────┴───────────────┐
                    ▼                               ▼
          ┌─────────────────┐             ┌─────────────────┐
          │  FX Graph 解析   │             │  核数配置收集    │
          │  (控核scope信息)  │             │  (算子→核数映射) │
          └─────────────────┘             └─────────────────┘
                    │                               │
                    └───────────────┬───────────────┘
                                    ▼
                    ┌─────────────────────────────────────┐
                    │     静态 Kernel 编译 (op_compiler)   │
                    │     传入: 算子信息 JSON + 核数配置    │
                    └─────────────────────────────────────┘
                                    │
                                    ▼
                    ┌─────────────────────────────────────┐
                    │   生成带核数约束的静态 Kernel 包      │
                    │   (block_dim 固化为用户指定值)       │
                    └─────────────────────────────────────┘
```

### 6.2 详细设计

#### 6.2.1 修改点一：收集控核配置信息

**文件**：`python/torchair/_acl_concrete_graph/graph_pass.py`

**目标**：在 `replace_core_limit_nodes` 函数中，收集每个控核 scope 内的算子与对应的核数配置映射关系。

```python
from dataclasses import dataclass
from typing import Dict

@dataclass
class CoreLimitInfo:
    """存储算子的核数配置"""
    aicore_num: int
    vectorcore_num: int


def replace_core_limit_nodes(gm: torch.fx.GraphModule, config: CompilerConfig) \
        -> Tuple[Dict[str, CoreLimitInfo], Optional[CoreLimitInfo]]:
    """
    处理控核 scope 节点，同时收集算子→核数映射。
    
    Returns:
        Tuple[Dict[str, CoreLimitInfo], Optional[CoreLimitInfo]]:
            - op_core_limit_map: 算子名称到核数配置的映射（Stream 级）
            - global_core_limit_info: 全局核数配置（Device 级）
    """
    scope_enter_stack = []
    core_limit_stack = []
    enable_core_limit = False
    op_core_limit_map = {}  # 收集 Stream 级算子到核数的映射
    
    for node in gm.graph.nodes:
        if str(node.target) == "air.scope_enter.default":
            _core_limit_handle_scope_enter(node, gm, core_limit_stack, scope_enter_stack)
        elif str(node.target) == "air.scope_exit.default":
            _core_limit_handle_scope_exit(node, gm, core_limit_stack, scope_enter_stack)
        else:
            # 记录当前 scope 内算子的核数配置
            if core_limit_stack and node.op == "call_function":
                _, _, _, aicore_num, vectorcore_num = core_limit_stack[-1]
                op_name = _get_op_name_for_static_kernel(node)
                if op_name:
                    op_core_limit_map[op_name] = CoreLimitInfo(
                        aicore_num=int(aicore_num),
                        vectorcore_num=int(vectorcore_num)
                    )
        
        if not enable_core_limit and core_limit_stack:
            enable_core_limit = True
    
    # 移除原有的互斥逻辑，允许两者共存
    # if enable_core_limit and enable_static_shape_kernel:
    #     config.experimental_config.aclgraph._aclnn_static_shape_kernel = False
    #     warnings.warn(...)
    
    # 获取 Device 级核数配置
    global_core_limit_info = _get_current_device_core_limit()
    
    return op_core_limit_map, global_core_limit_info


def _get_op_name_for_static_kernel(node: torch.fx.Node) -> Optional[str]:
    """
    从 FX Node 提取算子名称，用于与静态 Kernel 编译时的算子信息匹配。
    """
    if node.op != "call_function":
        return None
    
    target = node.target
    if hasattr(target, '__name__'):
        return target.__name__
    return str(target)
```

#### 6.2.2 修改点二：传递核数信息到静态 Kernel 编译

**文件**：`python/torchair/_acl_concrete_graph/static_kernel.py`

**目标**：修改 `compile_static_kernel` 函数，支持传入核数配置信息。

```python
import json
from typing import Dict, Optional
from dataclasses import dataclass


def compile_static_kernel(fx_func, *args, build_dir=None, 
                          op_core_limit_map: Optional[Dict[str, 'CoreLimitInfo']] = None,
                          global_core_limit_info: Optional['CoreLimitInfo'] = None,
                          **kwargs):
    """
    编译静态 Kernel，支持传入核数配置。
    
    Args:
        fx_func: FX 图函数
        *args: 输入参数
        build_dir: 编译产物路径
        op_core_limit_map: 算子到核数配置的映射（Stream 级控核）
        global_core_limit_info: 全局核数配置（Device 级控核）
        **kwargs: 其他参数
    """
    # ... 原有的环境检查和 dump 逻辑 ...
    
    result_root = safe_resolve_output_dir(build_dir)
    
    # 1. 执行单算子，生成算子信息 JSON
    _torchair.AclopStartDumpArgs(1, str(result_root))
    try:
        if isinstance(fx_func, torch.fx.GraphModule):
            torch.fx.Interpreter(fx_func).run(*args, **kwargs)
        else:
            fx_func(*args, **kwargs)
        torch_npu.npu.current_stream().synchronize()
    finally:
        _torchair.AclopStopDumpArgs(1)
    
    # 2. 生成核数配置文件（新增）
    core_limit_config_path = None
    if op_core_limit_map or global_core_limit_info:
        core_limit_config_path = result_root / "core_limit_config.json"
        _write_core_limit_config(
            core_limit_config_path, 
            op_core_limit_map or {},
            global_core_limit_info
        )
        logger.debug(f"Generated core limit config at {core_limit_config_path}")
    
    # 3. 构建 op_compiler 命令
    cmd = [
        "op_compiler",
        "-p", str(chosen_dir),
        "-v", _torchair.GetSocName(),
        "-l", "info",
        "-j", _compute_opc_compile_jobs(),
        "-o", str(result_root),
    ]
    
    # 新增：传递核数配置文件
    if core_limit_config_path and core_limit_config_path.exists():
        cmd.extend(["--core-limit-config", str(core_limit_config_path)])
    
    # 4. 执行编译
    try:
        res = subprocess.run(cmd, check=True, capture_output=True, text=True)
        logger.debug(f"execute op_compiler, msg: {res.stdout}")
    except subprocess.CalledProcessError as e:
        logger.warning(f"execute op_compiler error, msg: {e.stderr}")
        return
    
    # 5. 安装静态 Kernel 包
    install_and_sync_run_pkgs(result_root)


def _write_core_limit_config(path: Path, 
                              op_core_limit_map: Dict[str, 'CoreLimitInfo'],
                              global_core_limit_info: Optional['CoreLimitInfo']):
    """
    写入核数配置文件，供 op_compiler 读取。
    """
    config_data = {
        "version": "1.0",
        "global_core_limit": {
            "aicore_num": global_core_limit_info.aicore_num,
            "vectorcore_num": global_core_limit_info.vectorcore_num
        } if global_core_limit_info else None,
        "op_core_limits": {
            op_name: {
                "aicore_num": info.aicore_num,
                "vectorcore_num": info.vectorcore_num
            }
            for op_name, info in op_core_limit_map.items()
        }
    }
    
    # 移除 None 值
    if config_data["global_core_limit"] is None:
        del config_data["global_core_limit"]
    
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(config_data, f, indent=2)
```

#### 6.2.3 修改点三：AclConcreteGraph 整合

**文件**：`python/torchair/_acl_concrete_graph/fx2acl_converter.py`

```python
class AclConcreteGraph(ConcreteGraphBase):
    def __init__(self, ...):
        # ... 原有初始化 ...
        self._op_core_limit_map = {}          # 新增：存储算子核数映射（Stream 级）
        self._global_core_limit_info = None   # 新增：存储全局核数配置（Device 级）
    
    def _generate_graph(self, *sample_args, observer=None):
        # ... 原有逻辑 ...
        
        # 修改：收集并存储核数配置（两个返回值）
        self._op_core_limit_map, self._global_core_limit_info = \
            replace_core_limit_nodes(self.fx_graph, self.config)
        observer.dump_gm(self.fx_graph, "graph_after_replace_core_limit_nodes")
        
        # ... 后续逻辑 ...
    
    def _create_acl_graph(self):
        # 传递核数映射到 AclGraph
        return AclGraph(
            fx_graph=self.fx_graph,
            fx_forward=self._fx_forward,
            config=self.config,
            op_core_limit_map=self._op_core_limit_map,           # 新增
            global_core_limit_info=self._global_core_limit_info  # 新增
        )
```

#### 6.2.4 修改点四：AclGraph 调用静态 Kernel 编译

**文件**：`python/torchair/_acl_concrete_graph/acl_graph.py`

```python
class AclGraph(object):
    def __init__(self, fx_graph=None, fx_forward=None, config=None, 
                 op_core_limit_map=None,           # 新增：Stream 级控核
                 global_core_limit_info=None):     # 新增：Device 级控核
        # ... 原有初始化 ...
        self._op_core_limit_map = op_core_limit_map or {}
        self._global_core_limit_info = global_core_limit_info
    
    def compile(self, *args: Any, **kwargs: Any):
        if not self._captured:
            # warm up
            for _ in range(self.num_warmup_iters):
                self.fx_run_eagerly(*args, **kwargs)
                torch.npu.synchronize()
            
            # 静态 Kernel 编译（修改：传入核数配置）
            if self.config.get('_aclnn_static_shape_kernel', False):
                path = self.config.get('_aclnn_static_shape_kernel_build_dir', None)
                compile_static_kernel(
                    self.fx_forward, 
                    *args, 
                    build_dir=path,
                    op_core_limit_map=self._op_core_limit_map,           # 新增
                    global_core_limit_info=self._global_core_limit_info, # 新增
                    **kwargs
                )
            
            # ... 后续逻辑 ...
```

#### 6.2.5 修改点五：CANN op_compiler 适配（外部依赖）

> **⚠️ 关键依赖**：此部分需要 CANN 侧 op_compiler 工具支持。

##### 6.2.5.1 op_compiler 当前能力

当前 op_compiler 编译静态 Kernel 时的 Tiling 流程：
```cpp
// 简化的 Tiling 流程
void DoTiling(TilingContext* context) {
    // 1. 获取平台核数（默认全核）
    uint32_t core_num = context->GetPlatformInfo()->GetCoreNum();
    
    // 2. 计算 block_dim（使用全核）
    uint32_t block_dim = CalculateOptimalBlockDim(core_num, tensor_shape);
    
    // 3. 设置 block_dim 到 Tiling 结果
    context->SetBlockDim(block_dim);
}
```

**问题**：op_compiler 不感知用户的核数限制配置，始终使用默认全核进行 Tiling。

##### 6.2.5.2 op_compiler 需要新增的能力

**新增命令行参数**：
```bash
op_compiler \
    -p <input_dir> \
    -v <soc_version> \
    -o <output_dir> \
    --core-limit-config <path/to/core_limit_config.json>  # 新增参数
```

**配置文件格式**：
```json
{
    "version": "1.0",
    "global_core_limit": {
        "aicore_num": 12,
        "vectorcore_num": 20
    },
    "op_core_limits": {
        "aclnnMm_0": {
            "aicore_num": 4,
            "vectorcore_num": 8
        },
        "aclnnAdd_1": {
            "aicore_num": 2,
            "vectorcore_num": 4
        }
    }
}
```

##### 6.2.5.3 op_compiler 内部处理逻辑

```cpp
// op_compiler 需要新增的处理逻辑
class CoreLimitConfig {
public:
    // 解析配置文件
    static CoreLimitConfig LoadFromJson(const std::string& path);
    
    // 获取算子的核数限制
    // 优先级：op_core_limits > global_core_limit > 默认全核
    uint32_t GetAiCoreNum(const std::string& op_name) const;
    uint32_t GetVectorCoreNum(const std::string& op_name) const;
    
private:
    std::optional<CoreLimit> global_core_limit_;
    std::unordered_map<std::string, CoreLimit> op_core_limits_;
};

// 修改后的 Tiling 流程
void DoTilingWithCoreLimit(TilingContext* context, 
                           const CoreLimitConfig& config,
                           const std::string& op_name) {
    // 1. 获取平台最大核数
    uint32_t max_core_num = context->GetPlatformInfo()->GetCoreNum();
    
    // 2. 获取用户指定的核数限制
    uint32_t user_aicore_limit = config.GetAiCoreNum(op_name);
    
    // 3. 取 min，确保不超过平台能力
    uint32_t effective_core_num = std::min(max_core_num, user_aicore_limit);
    
    // 4. 使用受限核数计算 block_dim
    uint32_t block_dim = CalculateOptimalBlockDim(effective_core_num, tensor_shape);
    
    // 5. 设置 block_dim 到 Tiling 结果
    context->SetBlockDim(block_dim);
}
```

##### 6.2.5.4 完整编译流程图

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    Aclgraph 静态 Kernel + 控核 编译流程                      │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   ┌─────────────────────────────────────────────────────────────────────┐   │
│   │  Torchair 侧                                                        │   │
│   │  ──────────────────────────────────────────────────────────────     │   │
│   │                                                                     │   │
│   │  1. 解析 FX Graph，收集 limit_core_num scope 中的算子               │   │
│   │     → 生成 op_core_limit_map: {算子名: CoreLimitInfo}               │   │
│   │                                                                     │   │
│   │  2. 读取当前 Device 级核数配置（如果有）                            │   │
│   │     → 生成 global_core_limit_info                                   │   │
│   │                                                                     │   │
│   │  3. 执行 Eager 模式运行，dump 算子信息 JSON                         │   │
│   │     → 生成 aclnn_op_info/*.json                                     │   │
│   │                                                                     │   │
│   │  4. 生成核数配置文件                                                │   │
│   │     → 生成 core_limit_config.json                                   │   │
│   │                                                                     │   │
│   │  5. 调用 op_compiler                                                │   │
│   │     op_compiler -p <dir> -v <soc> -o <out>                          │   │
│   │                 --core-limit-config core_limit_config.json          │   │
│   └─────────────────────────────────────────────────────────────────────┘   │
│                                    │                                        │
│                                    ▼                                        │
│   ┌─────────────────────────────────────────────────────────────────────┐   │
│   │  op_compiler 侧 (CANN)                                              │   │
│   │  ──────────────────────────────────────────────────────────────     │   │
│   │                                                                     │   │
│   │  1. 解析 --core-limit-config 参数，加载核数配置                     │   │
│   │                                                                     │   │
│   │  2. 遍历每个算子的 JSON 信息：                                      │   │
│   │     ┌─────────────────────────────────────────────────────────┐     │   │
│   │     │  对于每个算子:                                           │     │   │
│   │     │  a. 查找该算子的核数配置                                 │     │   │
│   │     │     - 优先使用 op_core_limits[算子名]                    │     │   │
│   │     │     - 否则使用 global_core_limit                         │     │   │
│   │     │     - 否则使用默认全核                                   │     │   │
│   │     │                                                         │     │   │
│   │     │  b. 执行 Tiling 计算                                     │     │   │
│   │     │     - 将核数限制传入 TilingContext                       │     │   │
│   │     │     - 算子 Tiling 函数使用受限核数计算 block_dim         │     │   │
│   │     │                                                         │     │   │
│   │     │  c. 生成静态 Kernel 二进制                               │     │   │
│   │     │     - block_dim 已固化为用户指定值                       │     │   │
│   │     └─────────────────────────────────────────────────────────┘     │   │
│   │                                                                     │   │
│   │  3. 输出 .run 静态 Kernel 包                                        │   │
│   └─────────────────────────────────────────────────────────────────────┘   │
│                                    │                                        │
│                                    ▼                                        │
│   ┌─────────────────────────────────────────────────────────────────────┐   │
│   │  运行时                                                             │   │
│   │  ──────────────────────────────────────────────────────────────     │   │
│   │                                                                     │   │
│   │  使用已编译的静态 Kernel 执行，无需运行时 Tiling                    │   │
│   │  核数限制已在编译时固化到 block_dim 中                              │   │
│   └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

##### 6.2.5.5 CANN 团队需要完成的任务

| 序号 | 任务 | 说明 |
|------|------|------|
| 1 | 新增 `--core-limit-config` 命令行参数 | 接收核数配置文件路径 |
| 2 | 实现配置文件解析 | 解析 JSON 格式的核数配置 |
| 3 | 修改 Tiling 调用逻辑 | 将核数限制传递给 TilingContext |
| 4 | 确保 block_dim 受限 | 算子 Tiling 时使用受限核数 |

### 6.3 Device 级控核方案（补充方案）

#### 6.3.1 问题分析

Device 级控核 (`torch.npu.set_device_limit`) 与 Stream 级控核有本质区别：

| 对比项 | Stream 级控核 | Device 级控核 |
|--------|--------------|--------------|
| 设置时机 | 模型代码中（可被 Torchair 捕获） | 任意时刻（Torchair 无法感知） |
| 作用范围 | 特定 Stream 上的特定算子 | 整个进程的所有算子 |
| 配置粒度 | 算子级别 | 全局级别 |
| Torchair 可见性 | ✅ 可在 FX Graph 中捕获 | ❌ 无法感知 |

#### 6.3.2 方案选项

**方案 A：编译时读取当前 Device 级配置（推荐）**

```python
def compile_static_kernel(fx_func, *args, build_dir=None, 
                          op_core_limit_map=None, **kwargs):
    # ...
    
    # 新增：读取当前 Device 级核数配置
    device_core_limit = _get_current_device_core_limit()
    
    # 将 Device 级配置作为全局默认值
    if device_core_limit:
        config_data["global_core_limit"] = {
            "aicore_num": device_core_limit.aicore_num,
            "vectorcore_num": device_core_limit.vectorcore_num
        }
    
    # ...


def _get_current_device_core_limit():
    """获取当前 Device 的核数限制配置"""
    try:
        device = torch.npu.current_device()
        limit = torch.npu.get_device_limit(device)
        if limit['cube_core_num'] > 0 or limit['vector_core_num'] > 0:
            return CoreLimitInfo(
                aicore_num=limit['cube_core_num'],
                vectorcore_num=limit['vector_core_num']
            )
    except Exception as e:
        logger.debug(f"Failed to get device limit: {e}")
    return None
```

**核数配置优先级**（与 2.1 节保持一致）：
```
op_core_limits[算子名]  >  global_core_limit  >  默认全核
  (Stream 级控核)           (Device 级控核)
```

**方案 B：运行时检测并警告（可选增强）**

如果用户在运行时修改了 Device 级核数配置，与编译时不一致，则发出警告：

```python
def _check_device_limit_consistency():
    """检查运行时 Device 级配置是否与编译时一致"""
    current_limit = _get_current_device_core_limit()
    compiled_limit = _get_compiled_device_limit()  # 从编译时保存的配置读取
    
    if current_limit != compiled_limit:
        warnings.warn(
            f"Device core limit has changed since static kernel compilation. "
            f"Compiled with: {compiled_limit}, Current: {current_limit}. "
            f"Static kernel may not respect the new limit."
        )
```

#### 6.3.3 配置文件格式扩展

```json
{
    "version": "1.0",
    "global_core_limit": {
        "aicore_num": 12,
        "vectorcore_num": 20
    },
    "op_core_limits": {
        "MatMulV2": {
            "aicore_num": 4,
            "vectorcore_num": 8
        }
    }
}
```

#### 6.3.4 使用限制说明

> ⚠️ **重要限制**：
> 
> Device 级控核与静态 Kernel 同时使用时：
> 1. **编译时生效**：静态 Kernel 编译时会读取当前的 Device 级核数配置并固化
> 2. **运行时不可变**：编译后再修改 Device 级配置，静态 Kernel 不会感知
> 3. **建议**：如需使用 Device 级控核，请在静态 Kernel 编译前设置好，且运行期间保持不变

---

## 七、接口变更

### 7.1 用户接口（无变更）

用户使用方式保持不变：

```python
import torchair
from torchair.configs.compiler_config import CompilerConfig

class Model(torch.nn.Module):
    def forward(self, x):
        with torchair.scope.limit_core_num(4, 8):
            output = torch.mm(x, x)
        return output

config = CompilerConfig()
config.mode = "reduce-overhead"
config.experimental_config.aclgraph._aclnn_static_shape_kernel = True
config.experimental_config.aclgraph._aclnn_static_shape_kernel_build_dir = "./static_kernel"

aclgraph_backend = torchair.get_npu_backend(compiler_config=config)
model = torch.compile(Model(), backend=aclgraph_backend)
```

### 7.2 内部接口变更

| 函数 | 变更类型 | 说明 |
|------|----------|------|
| `replace_core_limit_nodes()` | 返回值变更 | 返回 `Tuple[Dict[str, CoreLimitInfo], Optional[CoreLimitInfo]]` |
| `compile_static_kernel()` | 参数新增 | 新增 `op_core_limit_map` 和 `global_core_limit_info` 参数 |
| `AclGraph.__init__()` | 参数新增 | 新增 `op_core_limit_map` 和 `global_core_limit_info` 参数 |
| `AclConcreteGraph` | 成员新增 | 新增 `_op_core_limit_map` 和 `_global_core_limit_info` 成员 |

---

## 八、测试用例设计

### 8.1 功能测试

```python
# tests/st/torchair_aclgraph_st.py

def test_aclgraph_core_limit_with_static_kernel_enabled(self):
    """测试控核和静态 Kernel 同时开启"""
    class Model(torch.nn.Module):
        def forward(self, x):
            with torchair.scope.limit_core_num(12, 24):
                output = torch.square(x)
            return output

    config = CompilerConfig()
    config.mode = "reduce-overhead"
    config.experimental_config.aclgraph._aclnn_static_shape_kernel = True
    config.experimental_config.aclgraph._aclnn_static_shape_kernel_build_dir = "./test_output"

    aclgraph_backend = torchair.get_npu_backend(compiler_config=config)
    model = torch.compile(Model(), backend=aclgraph_backend)
    
    x = torch.randn([5, 5]).npu()
    
    # 验证：无警告，两个功能都生效
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = model(x)
        
        # 不应该有禁用静态 Kernel 的警告
        disable_warning = "static shape kernel will be disabled"
        messages = [str(w.message) for w in caught]
        self.assertFalse(
            any(disable_warning in m for m in messages),
            f"Unexpected warning found: {messages}"
        )
    
    # 验证核数配置文件生成
    config_path = Path("./test_output/aclnn_static_shape_kernel_outputs")
    # 检查 core_limit_config.json 是否存在
```

### 8.2 边界测试

```python
def test_nested_core_limit_with_static_kernel(self):
    """测试嵌套控核场景"""
    class Model(torch.nn.Module):
        def forward(self, x):
            with torchair.scope.limit_core_num(4, 8):
                a = torch.square(x)
                with torchair.scope.limit_core_num(2, 4):
                    b = torch.square(a)  # 应使用 (2, 4)
                c = torch.square(b)      # 应使用 (4, 8)
            return c
    # ... 验证嵌套核数配置正确收集 ...


def test_partial_core_limit_with_static_kernel(self):
    """测试部分算子控核场景"""
    class Model(torch.nn.Module):
        def forward(self, x):
            a = torch.square(x)          # 无控核，使用默认
            with torchair.scope.limit_core_num(4, 8):
                b = torch.square(a)      # 有控核
            c = torch.square(b)          # 无控核，使用默认
            return c
    # ... 验证只有部分算子有核数配置 ...
```

### 8.3 Device 级控核测试

```python
def test_device_limit_with_static_kernel(self):
    """测试 Device 级控核与静态 Kernel"""
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.square(x)

    # 先设置 Device 级核数限制
    torch.npu.set_device_limit(0, 12, 20)
    
    config = CompilerConfig()
    config.mode = "reduce-overhead"
    config.experimental_config.aclgraph._aclnn_static_shape_kernel = True
    config.experimental_config.aclgraph._aclnn_static_shape_kernel_build_dir = "./test_output"

    aclgraph_backend = torchair.get_npu_backend(compiler_config=config)
    model = torch.compile(Model(), backend=aclgraph_backend)
    
    x = torch.randn([5, 5]).npu()
    result = model(x)
    
    # 验证核数配置文件包含 global_core_limit
    config_files = list(Path("./test_output").rglob("core_limit_config.json"))
    self.assertTrue(len(config_files) > 0)
    
    with open(config_files[0]) as f:
        config_data = json.load(f)
        self.assertIn("global_core_limit", config_data)
        self.assertEqual(config_data["global_core_limit"]["aicore_num"], 12)
        self.assertEqual(config_data["global_core_limit"]["vectorcore_num"], 20)


def test_stream_and_device_limit_with_static_kernel(self):
    """测试 Stream 级和 Device 级控核同时使用"""
    class Model(torch.nn.Module):
        def forward(self, x):
            a = torch.square(x)  # 使用 Device 级限制 (12, 20)
            with torchair.scope.limit_core_num(4, 8):
                b = torch.square(a)  # 使用 Stream 级限制 (4, 8)，优先级更高
            return b

    torch.npu.set_device_limit(0, 12, 20)
    
    config = CompilerConfig()
    config.mode = "reduce-overhead"
    config.experimental_config.aclgraph._aclnn_static_shape_kernel = True

    aclgraph_backend = torchair.get_npu_backend(compiler_config=config)
    model = torch.compile(Model(), backend=aclgraph_backend)
    
    x = torch.randn([5, 5]).npu()
    result = model(x)
    
    # 验证：第一个算子使用 Device 级 (12, 20)，第二个使用 Stream 级 (4, 8)
```

---

## 九、风险评估

| 风险项 | 风险等级 | 说明 | 缓解措施 |
|--------|----------|------|----------|
| **CANN op_compiler 不支持** | 🔴 高 | 方案核心依赖 op_compiler 支持核数配置参数 | 优先与 CANN 团队对齐，确认支持计划 |
| **核数固化后不可变** | 🟡 中 | 静态 Kernel 编译后核数无法动态调整 | 文档说明限制，建议用户谨慎使用 |
| **Device 级运行时修改** | 🟡 中 | 用户可能在编译后修改 Device 级核数配置 | 添加运行时检测和警告机制 |
| **多形状场景复杂** | 🟡 中 | 动态 shape 场景可能需要多套核数配置 | 初期仅支持静态 shape 场景 |
| **算子名匹配问题** | 🟡 中 | FX Node 名称与 op_compiler 算子名可能不一致 | 建立名称映射表 |
| **Torchair 侧改动** | 🟢 低 | 纯软件修改，可控 | 充分测试 |

---

## 十、开发计划

| 阶段 | 任务 | 预计工期 | 备注 |
|------|------|----------|------|
| 阶段一 | 与 CANN 团队对齐 op_compiler 支持计划 | 1 周 | **前置依赖** |
| 阶段二 | 修改 graph_pass.py 收集 Stream 级核数配置 | 2 天 | |
| 阶段三 | 修改 static_kernel.py 传递核数配置 | 2 天 | 含 Device 级配置读取 |
| 阶段四 | 修改 AclConcreteGraph / AclGraph 整合 | 1 天 | |
| 阶段五 | 添加运行时 Device 级配置一致性检测 | 1 天 | 可选 |
| 阶段六 | 单元测试与集成测试 | 3 天 | 含两种控核场景测试 |
| 阶段七 | 文档更新 | 1 天 | |

---

## 十一、文档更新

需要更新的文档：
1. `docs/zh/context/图内设置AI-Core和Vector-Core核数（aclgraph）.md` - 移除互斥说明
2. `docs/zh/context/静态Kernel编译配置.md` - 新增与控核同时使用的说明
3. `docs/zh/context/Eager和图模式下控核介绍.md` - 更新"控核与静态Kernel共同使能"章节

---

## 十二、方案总结

### 12.1 核心设计要点

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         Aclgraph 控核 + 静态 Kernel 方案总结                 │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   问题本质：                                                                │
│   ─────────                                                                │
│   静态 Kernel 跳过运行时 Tiling → 运行时设置的核数限制无法生效               │
│                                                                             │
│   解决方案：                                                                │
│   ─────────                                                                │
│   在编译时收集核数配置 → 传递给 op_compiler → 编译时固化到静态 Kernel        │
│                                                                             │
│   关键改动：                                                                │
│   ─────────                                                                │
│   • Torchair 侧：收集 Stream 级 + Device 级核数配置，生成 JSON 配置文件     │
│   • CANN 侧：op_compiler 新增 --core-limit-config 参数，Tiling 时应用限制   │
│                                                                             │
│   核数优先级：                                                              │
│   ─────────                                                                │
│   op_core_limits[算子名] > global_core_limit > 默认全核                     │
│       (Stream 级)            (Device 级)                                   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 12.2 关键依赖

| 依赖项 | 负责方 | 状态 | 说明 |
|--------|--------|------|------|
| op_compiler 支持 `--core-limit-config` | CANN | 🔴 待开发 | **核心依赖** |
| Torchair 核数收集和传递 | Torchair | 🔴 待开发 | 依赖 op_compiler 先支持 |
| 配置文件格式协议 | Torchair + CANN | 🔴 待对齐 | JSON 格式 |

### 12.3 使用限制

1. **静态 shape 限制**：仅支持静态 shape 场景，动态 shape 需要额外设计
2. **核数固化**：编译后核数无法动态调整，需重新编译
3. **Device 级限制**：编译时读取 Device 级配置，运行时修改不生效

---

## 附录：代码文件位置索引

| 文件路径 | 主要功能 |
|----------|----------|
| `python/torchair/scope/__init__.py` | `limit_core_num` 用户接口定义 |
| `python/torchair/_acl_concrete_graph/graph_pass.py` | 控核节点替换逻辑 |
| `python/torchair/_acl_concrete_graph/static_kernel.py` | 静态 Kernel 编译流程 |
| `python/torchair/_acl_concrete_graph/acl_graph.py` | AclGraph 捕获和执行 |
| `python/torchair/_acl_concrete_graph/fx2acl_converter.py` | FX 图转换和代码生成 |
| `python/torchair/configs/experimental_config.py` | 实验配置项定义 |
| `third_party/ascend/include/.../tiling_context.h` | Tiling 上下文（CANN 底层） |
| `third_party/ascend/include/.../platform_infos_def.h` | 平台信息/核数获取（CANN 底层） |
| `tests/st/torchair_aclgraph_st.py` | 集成测试用例 |

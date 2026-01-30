# Aclgraph 模式控核与静态 Kernel 同时开启 - 思维导图

```
┌─────────────────────────────────────────────────────────────────────────────────────────┐
│                    Aclgraph 模式控核与静态 Kernel 同时开启                                │
└─────────────────────────────────────────────────────────────────────────────────────────┘
                                            │
            ┌───────────────────────────────┼───────────────────────────────┐
            │                               │                               │
            ▼                               ▼                               ▼
    ┌───────────────┐              ┌───────────────┐              ┌───────────────┐
    │   一、当前现状  │              │ 二、为什么不能 │              │ 三、改动点    │
    │               │              │   同时开启     │              │               │
    └───────────────┘              └───────────────┘              └───────────────┘
            │                               │                               │
```

---

## 一、当前现状

```
当前现状
    │
    ├─── 1. 控核功能 (Core Limit)
    │        │
    │        ├─── 接口: torchair.scope.limit_core_num(aicore_num, vectorcore_num)
    │        │
    │        ├─── 实现位置
    │        │        ├─── graph_pass.py::replace_core_limit_nodes()
    │        │        └─── fx2acl_converter.py::_codegen_fx_forward_core_limit()
    │        │
    │        ├─── 工作原理
    │        │        ├─── FX Graph 中生成 air.scope_enter/exit 节点
    │        │        ├─── 替换为 torch.npu.get/set_stream_limit() 调用
    │        │        └─── 运行时通过 Stream API 动态设置核数
    │        │
    │        └─── 配置粒度: Stream 级核数配置
    │
    ├─── 2. 静态 Kernel 功能
    │        │
    │        ├─── 配置项
    │        │        ├─── _aclnn_static_shape_kernel = True
    │        │        └─── _aclnn_static_shape_kernel_build_dir = "path"
    │        │
    │        ├─── 实现位置
    │        │        ├─── static_kernel.py::compile_static_kernel()
    │        │        └─── acl_graph.py::AclGraph.compile()
    │        │
    │        ├─── 工作流程
    │        │        ├─── Step1: Eager 执行，dump 算子信息 JSON
    │        │        ├─── Step2: 调用 op_compiler 编译静态 Kernel
    │        │        ├─── Step3: 安装 .run 包
    │        │        └─── Step4: 调用 _aclnn_reselect_static_kernel()
    │        │
    │        └─── 优势: 消除运行时 Tiling 计算开销
    │
    └─── 3. 当前互斥逻辑
             │
             ├─── 代码位置: graph_pass.py 第 693-696 行
             │
             ├─── 行为: 同时开启时，自动禁用静态 Kernel
             │
             └─── 警告信息: "When both static shape kernel and core limit 
                            are enabled, only core limit will take effect, 
                            static shape kernel will be disabled."
```

---

## 二、为什么当前不能同时开启

```
为什么不能同时开启
    │
    ├─── 1. 核心矛盾：Tiling 行为缺失
    │        │
    │        ├─── 静态 Kernel 特点
    │        │        ├─── 编译时已完成 Tiling 计算
    │        │        ├─── 运行时不再执行 Tiling 过程
    │        │        └─── Tiling 参数已固化在 Kernel 二进制中
    │        │
    │        └─── 控核功能依赖
    │                 ├─── 依赖运行时 Tiling 阶段传递核数
    │                 ├─── 通过 Tiling Context 获取当前核数配置
    │                 └─── 动态调整算子使用的核数
    │
    ├─── 2. 技术冲突点
    │        │
    │        ├─── 信息传递时机不匹配
    │        │        │
    │        │        ├─── 控核: 运行时设置核数 → Tiling 时获取 → 算子执行
    │        │        │         ▲
    │        │        │         │ (依赖 Tiling 阶段)
    │        │        │
    │        │        └─── 静态Kernel: 编译时完成 Tiling → 运行时直接执行
    │        │                         ▲
    │        │                         │ (跳过 Tiling 阶段)
    │        │
    │        └─── op_compiler 不支持核数配置
    │                 ├─── 当前只传入算子信息 JSON
    │                 └─── 未传入核数配置信息
    │
    └─── 3. 设计选择
             │
             ├─── 优先保证控核功能生效
             │        └─── 多流场景下控核用于避免死锁，更为关键
             │
             └─── 简单互斥处理
                      └─── 早期快速实现，未深入解决兼容问题
```

---

## 三、改动点

```
改动点
    │
    ├─── 1. graph_pass.py (核数配置收集)
    │        │
    │        ├─── 文件: python/torchair/_acl_concrete_graph/graph_pass.py
    │        │
    │        ├─── 函数: replace_core_limit_nodes()
    │        │
    │        ├─── 改动内容
    │        │        ├─── 新增返回值: Dict[str, CoreLimitInfo]
    │        │        ├─── 遍历 FX Graph 时收集算子→核数映射
    │        │        └─── 移除互斥禁用逻辑 (第693-696行)
    │        │
    │        └─── 新增数据结构
    │                 └─── @dataclass CoreLimitInfo:
    │                          aicore_num: int
    │                          vectorcore_num: int
    │
    ├─── 2. static_kernel.py (核数配置传递)
    │        │
    │        ├─── 文件: python/torchair/_acl_concrete_graph/static_kernel.py
    │        │
    │        ├─── 函数: compile_static_kernel()
    │        │
    │        ├─── 改动内容
    │        │        ├─── 新增参数: op_core_limit_map
    │        │        ├─── 生成核数配置 JSON 文件
    │        │        └─── op_compiler 命令新增 --core-limit-config 参数
    │        │
    │        └─── 新增函数
    │                 └─── _write_core_limit_config(path, op_core_limit_map)
    │
    ├─── 3. fx2acl_converter.py (流程整合)
    │        │
    │        ├─── 文件: python/torchair/_acl_concrete_graph/fx2acl_converter.py
    │        │
    │        ├─── 类: AclConcreteGraph
    │        │
    │        └─── 改动内容
    │                 ├─── 新增成员: self._op_core_limit_map
    │                 └─── _generate_graph() 中保存核数映射
    │
    ├─── 4. acl_graph.py (编译调用)
    │        │
    │        ├─── 文件: python/torchair/_acl_concrete_graph/acl_graph.py
    │        │
    │        ├─── 类: AclGraph
    │        │
    │        └─── 改动内容
    │                 ├─── __init__() 新增参数: op_core_limit_map
    │                 └─── compile() 传递核数映射到 compile_static_kernel()
    │
    └─── 5. CANN 侧依赖 (op_compiler 适配)
             │
             ├─── 工具: op_compiler
             │
             ├─── 需要支持
             │        ├─── 新增 --core-limit-config 参数
             │        ├─── 读取核数配置 JSON 文件
             │        └─── 将核数约束编码到静态 Kernel 二进制
             │
             └─── 状态: 需与 CANN 团队对齐
```

---

## 四、整体改动流程图

```
                    ┌─────────────────────────────────────┐
                    │          用户模型代码                │
                    │   with limit_core_num(4, 8):        │
                    │       result = torch.mm(a, b)       │
                    └──────────────┬──────────────────────┘
                                   │
                    ┌──────────────▼──────────────────────┐
                    │         FX Graph 生成               │
                    │   (包含 air.scope_enter/exit 节点)   │
                    └──────────────┬──────────────────────┘
                                   │
                    ┌──────────────▼──────────────────────┐
                    │    【改动点1】graph_pass.py          │
                    │    replace_core_limit_nodes()       │
                    │                                     │
                    │    ✅ 替换为 Stream limit API 调用   │
                    │    ✅ 收集算子→核数映射关系 (新增)    │
                    │    ❌ 移除互斥禁用逻辑              │
                    └──────────────┬──────────────────────┘
                                   │
                    ┌──────────────▼──────────────────────┐
                    │    【改动点2】fx2acl_converter.py    │
                    │    AclConcreteGraph                 │
                    │                                     │
                    │    ✅ 保存 _op_core_limit_map       │
                    │    ✅ 传递给 AclGraph               │
                    └──────────────┬──────────────────────┘
                                   │
                    ┌──────────────▼──────────────────────┐
                    │    【改动点3】acl_graph.py           │
                    │    AclGraph.compile()               │
                    │                                     │
                    │    ✅ 接收 op_core_limit_map        │
                    │    ✅ 传递给 compile_static_kernel() │
                    └──────────────┬──────────────────────┘
                                   │
                    ┌──────────────▼──────────────────────┐
                    │    【改动点4】static_kernel.py       │
                    │    compile_static_kernel()          │
                    │                                     │
                    │    ✅ 新增 op_core_limit_map 参数   │
                    │    ✅ 生成 core_limit_config.json   │
                    │    ✅ op_compiler 传入配置文件      │
                    └──────────────┬──────────────────────┘
                                   │
                    ┌──────────────▼──────────────────────┐
                    │    【改动点5】CANN op_compiler       │
                    │                                     │
                    │    ✅ 支持 --core-limit-config      │
                    │    ✅ 读取核数配置                   │
                    │    ✅ 编码到静态 Kernel 二进制       │
                    └──────────────┬──────────────────────┘
                                   │
                    ┌──────────────▼──────────────────────┐
                    │      生成带核数约束的静态 Kernel      │
                    │           (.run 文件)               │
                    └─────────────────────────────────────┘
```

---

## 五、关键代码位置速查

| 改动点 | 文件路径 | 函数/类 | 行号参考 |
|--------|----------|---------|----------|
| 1 | `python/torchair/_acl_concrete_graph/graph_pass.py` | `replace_core_limit_nodes()` | 678-752 |
| 2 | `python/torchair/_acl_concrete_graph/fx2acl_converter.py` | `AclConcreteGraph` | 36-281 |
| 3 | `python/torchair/_acl_concrete_graph/acl_graph.py` | `AclGraph.compile()` | 892-937 |
| 4 | `python/torchair/_acl_concrete_graph/static_kernel.py` | `compile_static_kernel()` | 20-84 |
| 5 | CANN 侧 | `op_compiler` | - |

---

## 六、风险与依赖

```
风险与依赖
    │
    ├─── 🔴 高风险
    │        └─── CANN op_compiler 不支持核数配置
    │                 ├─── 影响: 方案完全依赖此能力
    │                 └─── 缓解: 优先与 CANN 团队对齐
    │
    ├─── 🟡 中风险
    │        ├─── 静态 Kernel 核数固化后不可变
    │        │        └─── 运行时无法动态调整
    │        │
    │        └─── 多形状场景核数配置复杂
    │                 └─── 动态 shape 需多套配置
    │
    └─── 🟢 低风险
             └─── Torchair 侧改动
                      └─── 纯软件修改，可控
```


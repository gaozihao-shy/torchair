# `reinplace_with_multi_stream_check` 最新流程图（移除自动函数化支持后）

## 📋 图例说明

- **[原有]**：原始实现中已有的功能
- **[新增]**：本次新增的功能
- **[更新]**：在原有基础上修改/优化的功能
- **[删除]**：已移除的功能（自动函数化相关）

---

## 🎯 整体流程图

```
开始
 │
 ├─ Step 0: 准备工作 [原有]
 │   ├─ 传播元信息（_FunctionalizationMetadataProp）
 │   ├─ 标记程序输入（input_storages）
 │   └─ 建立存储映射（storage_to_nodes）
 │
 └─ 主循环：遍历每个节点
     │
     ├─ [更新] 阶段1: 识别算子类型并构建参数列表
     │   │
     │   ├─ [原有] (1) 自定义多原地算子
     │   │   ├─ 识别：node.target in inplaceable_npu_ops
     │   │   ├─ 从配置获取 mutated_arg_indices
     │   │   ├─ 构建 mutated_args：[(索引, 参数节点), ...]
     │   │   ├─ 构建 input_output_map：{索引: 输出索引}
     │   │   └─ 设置 stream_check_func：npu_op_config.extra_check
     │   │
     │   └─ [原有] (2) 单原地算子
     │       ├─ 识别：isinstance(node.target, torch._ops.OpOverload)
     │       ├─ 构建 mutated_args：[(0, args[0])]
     │       ├─ 构建 input_output_map：{0: 0}
     │       └─ 设置 stream_check_func：check_multi_stream_for_single_reinplace
     │
     ├─ [更新] Step 1 & 2: 初始校验和别名后续使用校验（合并循环）
     │   │
     │   ├─ [新增] Step 1c（循环外部）：多原地算子的重复参数检查
     │   │   └─ 如果参数重复，跳过整个节点
     │   │
     │   ├─ 循环初始化
     │   │   ├─ skip_node = False
     │   │   └─ later_view_inverse_usages_list = []
     │   │
     │   └─ 主循环：for arg_key, mutated_arg in mutated_args
     │       │
     │       ├─ Step 1: 初始校验
     │       │   ├─ Step 1a: 元数据校验
     │       │   │   ├─ 检查 fake_result
     │       │   │   ├─ 检查 FakeTensor
     │       │   │   ├─ 检查 numel()
     │       │   │   ├─ 检查 dtype
     │       │   │   └─ 检查内存重叠
     │       │   │   └─ 如果失败：skip_node = True, break
     │       │   │
     │       │   ├─ Step 1b: 程序输入检查
     │       │   │   └─ 如果失败：skip_node = True, break
     │       │   │
     │       │   └─ Step 1c: 重复参数检查（单原地算子）
     │       │       └─ 仅对单原地算子执行
     │       │
     │       ├─ Step 2: 获取存储引用
     │       │   └─ mutated_arg_storage = StorageWeakRef(...)
     │       │
     │       ├─ Step 2: 获取后续别名使用
     │       │   ├─ _get_all_later_node_usages
     │       │   ├─ [新增] 对于多原地算子，检查 getitem 节点
     │       │   └─ _get_view_inverse_node_usages
     │       │
     │       ├─ Step 2: 判断是否可以 reinplace
     │       │   └─ can_reinplace = len(later_node_usages - later_view_inverse_node_usages) == 0
     │       │
     │       ├─ Step 2: 多流检查
     │       │   └─ check_stream = stream_check_func(node, mutated_arg)
     │       │
     │       └─ Step 2: 记录结果
     │           └─ 如果失败：skip_node = True, break
     │           └─ later_view_inverse_usages_list.append(...)
     │
     ├─ [更新] 循环后检查
     │   └─ if skip_node: continue
     │
     ├─ [原有] Step 3: 执行原地替换
     │   │
     │   ├─ Step 3a: 处理 view_scatter（仅对单原地算子）
     │   │   └─ 条件：not is_multi_inplace and node.target in _VIEW_INVERSE_MAP
     │   │
     │   └─ Step 3b: 替换为原地算子
     │       ├─ 自定义多原地算子：node.target = npu_op_config.inplace_op
     │       └─ 单原地算子：node.target = _maybe_get_inplace_op(node.target)
     │
     ├─ [更新] Step 4: 更新别名映射和引用
     │   │
     │   ├─ 循环：for idx, (arg_key, mutated_arg) in enumerate(mutated_args)
     │   │   │
     │   │   ├─ Step 4.1: 更新存储映射
     │   │   │   ├─ 使用 input_output_map 获取对应的输出索引
     │   │   │   ├─ 如果映射不存在，回退到 node_flattened[0]
     │   │   │   └─ 合并存储映射
     │   │   │
     │   │   └─ Step 4.2: 替换后续节点引用
     │   │       └─ 更新所有后续节点中对旧输出的引用
     │   │
     │   └─ 记录待删除的视图逆操作节点
     │
     └─ [原有] Step 5: 删除冗余节点
         └─ 删除 view_scatter 节点
```

---

## 🔄 详细流程图（移除自动函数化后）

### Step 0: 准备工作 [原有]

```
Step 0: 准备工作
 │
 ├─ 传播元信息
 │   └─ _FunctionalizationMetadataProp(gm).propagate(*sample_args)
 │
 ├─ 标记程序输入
 │   └─ input_storages = {StorageWeakRef(placeholder.meta["fake_result"]._typed_storage())}
 │
 └─ 建立存储映射
     └─ storage_to_nodes: dict[StorageWeakRef, set[Node]]
```

---

### 阶段1: 识别算子类型 [更新]

```
阶段1: 识别算子类型并构建参数列表
 │
 ├─ 初始化变量
 │   ├─ mutated_args = []
 │   ├─ input_output_map = {}
 │   ├─ stream_check_func = None
 │   ├─ is_multi_inplace = False
 │   └─ npu_op_config = None
 │
 ├─ (1) 自定义多原地算子
 │   ├─ 识别：node.target in inplaceable_npu_ops
 │   ├─ mutated_arg_indices = npu_op_config.mutated_arg
 │   ├─ mutated_args = [(idx, node.args[idx]) for idx in mutated_arg_indices]
 │   ├─ input_output_map = dict(zip(mutated_arg_indices, output_indices))
 │   │   └─ output_indices = list(range(total_outputs - n_inplace, total_outputs))
 │   └─ stream_check_func = npu_op_config.extra_check
 │
 └─ (2) 单原地算子
     ├─ 识别：isinstance(node.target, torch._ops.OpOverload)
     ├─ mutated_args = [(0, node.args[0])]
     ├─ input_output_map = {0: 0}
     └─ stream_check_func = check_multi_stream_for_single_reinplace
```

**注意**：
- [删除] 自动函数化算子 v1 和 v2 的处理逻辑已移除
- [删除] `is_auto_func` 变量已移除
- 自动函数化算子由 `decompose_auto_functionalized` 在 `fx2acl_converter.py` 中处理

---

### Step 1 & 2: 合并循环 [简化]

```
Step 1 & 2: 初始校验和别名后续使用校验（合并循环）
 │
 ├─ Step 1c（循环外部）：多原地算子的重复参数检查
 │   └─ if is_multi_inplace:
 │       └─ if len(unique_args) != len(mutated_args): continue
 │
 ├─ 循环初始化
 │   ├─ skip_node = False
 │   └─ later_view_inverse_usages_list = []
 │
 └─ 主循环：for arg_key, mutated_arg in mutated_args
     │
     ├─ Step 1: 初始校验
     │   ├─ Step 1a: 元数据校验
     │   │   └─ 如果失败：skip_node = True, break
     │   ├─ Step 1b: 程序输入检查
     │   │   └─ 如果失败：skip_node = True, break
     │   └─ Step 1c: 重复参数检查（单原地算子）
     │       └─ 如果失败：skip_node = True, break
     │
     ├─ Step 2: 获取存储引用
     │   └─ mutated_arg_storage = StorageWeakRef(...)
     │
     ├─ Step 2: 获取后续别名使用
     │   ├─ later_node_usages = _get_all_later_node_usages(...)
     │   ├─ [新增] 对于多原地算子，检查 getitem 节点
     │   │   └─ _get_getitem_users_for_output(node, output_idx, node.meta["node_idx"])
     │   └─ later_view_inverse_node_usages = _get_view_inverse_node_usages(...)
     │
     ├─ Step 2: 判断是否可以 reinplace
     │   └─ can_reinplace = len(later_node_usages - later_view_inverse_node_usages) == 0
     │
     ├─ Step 2: 多流检查
     │   └─ check_stream = stream_check_func(node, mutated_arg)
     │
     └─ Step 2: 记录结果
         └─ if not (can_reinplace and check_stream): skip_node = True, break
         └─ later_view_inverse_usages_list.append(later_view_inverse_node_usages)
```

**关键变化**：
- [删除] 移除了 `can_reinplace_per_arg` 字典，简化为统一的 `skip_node` 标志
- [删除] 移除了自动函数化算子的特殊处理（Step 2 中的基础检查）
- [简化] 所有算子类型使用相同的检查流程

---

### Step 3: 执行原地替换 [更新]

```
Step 3: 执行原地替换
 │
 ├─ Step 3a: 处理 view_scatter（仅对单原地算子）
 │   └─ 条件：not is_multi_inplace and node.target in _VIEW_INVERSE_MAP
 │
 └─ Step 3b: 替换为原地算子
     ├─ if is_multi_inplace and npu_op_config:
     │   └─ node.target = npu_op_config.inplace_op
     └─ else:
         └─ node.target = _maybe_get_inplace_op(node.target)
```

**关键变化**：
- [删除] 移除了 `not is_auto_func` 条件判断
- [简化] 所有算子类型都在这里替换为原地算子

---

### Step 4: 更新别名映射和引用 [更新]

```
Step 4: 更新别名映射和引用
 │
 └─ 循环：for idx, (arg_key, mutated_arg) in enumerate(mutated_args)
     │
     ├─ Step 4.1: 更新存储映射
     │   ├─ 使用 input_output_map 获取对应的输出索引
     │   ├─ 如果映射不存在，回退到 node_flattened[0]
     │   └─ 合并存储映射
     │
     └─ Step 4.2: 替换后续节点引用
         └─ 更新所有后续节点中对旧输出的引用
```

**关键变化**：
- [删除] 移除了 `if is_auto_func and not can_reinplace_per_arg.get(arg_key, False): continue` 条件
- [删除] 移除了 `if not is_auto_func` 条件判断
- [简化] 所有参数都执行更新操作

---

### Step 5: 删除冗余节点 [原有]

```
Step 5: 删除冗余节点
 └─ 删除 view_scatter 节点
```

**关键变化**：
- [删除] 移除了自动函数化算子记录 `only_clone_these_tensors` 的逻辑

---

## 📝 主要变更总结

1. **[删除] 自动函数化算子支持**：
   - 移除 `auto_func_v1_target` 和 `auto_func_v2_target` 的定义
   - 移除自动函数化算子 v1 和 v2 的识别和处理代码
   - 移除 `check_multi_stream_for_auto_functionalize` 函数（如果只在自动函数化中使用）

2. **[简化] 变量和逻辑**：
   - 移除 `is_auto_func` 变量
   - 移除 `can_reinplace_per_arg` 字典，简化为统一的 `skip_node` 标志
   - 所有算子类型使用相同的检查和处理流程

3. **[简化] 代码结构**：
   - Step 1 和 Step 2 不再需要区分自动函数化和非自动函数化
   - Step 3 和 Step 4 不再需要条件判断是否自动函数化
   - 代码更加简洁和统一

4. **保留的功能**：
   - 单原地算子支持（原有）
   - 自定义多原地算子支持（新增）
   - 多流检查（原有）
   - getitem 节点处理（新增，用于多原地算子）

---

## 🔍 代码位置索引

- **算子识别**：第996-1021行
- **Step 1 & 2 循环**：第1027-1113行
- **Step 3 替换**：第1118-1138行
- **Step 4 更新**：第1143-1220行
- **Step 5 删除**：第1225-1229行

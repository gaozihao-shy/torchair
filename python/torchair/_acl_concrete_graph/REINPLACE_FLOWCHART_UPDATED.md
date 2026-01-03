# `reinplace_with_multi_stream_check` 最新流程图（含更新点标注）

## 📋 图例说明

- **[原有]**：原始实现中已有的功能
- **[新增]**：本次新增的功能
- **[更新]**：在原有基础上修改/优化的功能
- **[优化]**：代码结构优化，逻辑不变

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
     ├─ [新增] 阶段1: 统一识别算子类型并构建参数列表（第977-1069行）
     │   │
     │   ├─ [新增] 1.1 自动函数化算子 v2（第985-1011行）
     │   │   ├─ 识别：node.target == auto_func_v2_target
     │   │   ├─ 构建 mutated_args：[(索引, base), ...]
     │   │   ├─ [新增] 构建 input_output_map：{索引: size(out) + 索引}
     │   │   └─ 设置 stream_check_func：check_multi_stream_for_auto_functionalize
     │   │
     │   ├─ [新增] 1.2 自动函数化算子 v1（第1013-1033行）
     │   │   ├─ 识别：node.target == auto_func_v1_target
     │   │   ├─ 构建 mutated_args：[(参数名, 参数节点), ...]
     │   │   ├─ [新增] 构建 input_output_map：{参数名: 输出索引}
     │   │   └─ 设置 stream_check_func：check_multi_stream_for_auto_functionalize
     │   │
     │   ├─ [新增] 1.3 自定义多原地算子（第1035-1053行）
     │   │   ├─ 识别：node.target in inplaceable_npu_ops
     │   │   ├─ 从配置获取 mutated_arg_indices
     │   │   ├─ 构建 mutated_args：[(索引, 参数节点), ...]
     │   │   ├─ [新增] 构建 input_output_map：{索引: 输出索引}
     │   │   └─ 设置 stream_check_func：npu_op_config.extra_check
     │   │
     │   └─ [原有] 1.4 单原地算子（第1055-1065行）
     │       ├─ 识别：isinstance(node.target, torch._ops.OpOverload)
     │       ├─ 构建 mutated_args：[(0, args[0])]
     │       ├─ [更新] 构建 input_output_map：{0: 0}（统一格式）
     │       └─ 设置 stream_check_func：check_multi_stream_for_single_reinplace
     │
     ├─ [更新] Step 1 & 2: 初始校验和别名后续使用校验（合并循环）（第1071-1182行）
     │   │
     │   ├─ [新增] Step 1c（循环外部）：多原地算子的重复参数检查（第1073-1076行）
     │   │   └─ 如果参数重复，跳过整个节点
     │   │
     │   ├─ [优化] 循环初始化（第1078-1080行）
     │   │   ├─ skip_node = False（仅非自动函数化算子使用）
     │   │   ├─ [新增] can_reinplace_per_arg = {}（所有算子类型使用）
     │   │   └─ later_view_inverse_usages_list = []
     │   │
     │   └─ 主循环：for arg_key, mutated_arg in mutated_args
     │       │
     │       ├─ [更新] Step 1: 初始校验（仅对非自动函数化算子）（第1083-1126行）
     │       │   │
     │       │   ├─ [原有] Step 1a: 元数据校验（第1085-1109行）
     │       │   │   ├─ 检查 fake_result 是否存在
     │       │   │   ├─ 检查是否为 FakeTensor
     │       │   │   ├─ 检查 numel() 是否相同
     │       │   │   ├─ 检查 dtype 是否相同
     │       │   │   └─ 检查是否有内部内存重叠
     │       │   │   └─ [更新] 如果失败，skip_node = True, break（跳过整个节点）
     │       │   │
     │       │   ├─ [原有] Step 1b: 程序输入检查（第1111-1118行）
     │       │   │   └─ [更新] 如果失败，skip_node = True, break（跳过整个节点）
     │       │   │
     │       │   └─ [原有] Step 1c: 重复参数检查（第1120-1126行）
     │       │       └─ [更新] 仅对单原地算子执行（多原地在循环外部检查）
     │       │
     │       ├─ [新增] Step 2: 自动函数化算子的基础检查（第1131-1147行）
     │       │   ├─ 仅对自动函数化算子执行
     │       │   ├─ 检查 fake_result、input_storages
     │       │   └─ [新增] 如果失败，can_reinplace_per_arg[arg_key] = False, continue
     │       │       └─ 支持部分参数 reinplace（跳过当前参数，继续下一个）
     │       │
     │       ├─ [原有] Step 2: 获取存储引用（第1149-1155行）
     │       │   └─ 所有算子类型都需要
     │       │
     │       ├─ [原有] Step 2: 获取后续别名使用（第1157-1163行）
     │       │   ├─ _get_all_later_node_usages
     │       │   └─ _get_view_inverse_node_usages
     │       │
     │       ├─ [原有] Step 2: 判断是否可以 reinplace（第1165-1167行）
     │       │   └─ can_reinplace = len(later_node_usages - later_view_inverse_node_usages) == 0
     │       │
     │       ├─ [原有] Step 2: 多流检查（第1169-1170行）
     │       │   └─ check_stream = stream_check_func(node, mutated_arg)
     │       │
     │       └─ [更新] Step 2: 记录结果（第1171-1172行）
     │           ├─ [更新] can_reinplace_per_arg[arg_key] = can_reinplace and check_stream
     │           │   └─ 所有算子类型都会赋值（不仅是自动函数化算子）
     │           └─ later_view_inverse_usages_list.append(later_view_inverse_node_usages)
     │
     ├─ [更新] 循环后检查（第1174-1182行）
     │   │
     │   ├─ [原有] 对于非自动函数化算子，如果 Step 1 检查失败，跳过整个节点（第1174-1176行）
     │   │   └─ if skip_node: continue
     │   │
     │   └─ [更新] 对于非自动函数化算子，需要所有参数都满足条件（第1178-1182行）
     │       └─ if not is_auto_func:
     │           └─ if not all(can_reinplace_per_arg.values()): continue
     │
     ├─ [原有] Step 3: 执行原地替换（第1184-1219行）
     │   │
     │   ├─ [原有] Step 3a: 处理 view_scatter（仅对单原地算子）（第1185-1209行）
     │   │   └─ [更新] 条件：not is_auto_func and not is_multi_inplace
     │   │
     │   └─ [更新] Step 3b: 替换为原地算子（第1211-1219行）
     │       ├─ [新增] 自定义多原地算子：node.target = npu_op_config.inplace_op
     │       ├─ [原有] 单原地算子：node.target = _maybe_get_inplace_op(node.target)
     │       └─ [更新] 条件：not is_auto_func（自动函数化算子不在这里替换）
     │
     ├─ [更新] Step 4: 更新别名映射和引用（第1221-1312行）
     │   │
     │   ├─ [更新] 循环：for idx, (arg_key, mutated_arg) in enumerate(mutated_args)
     │   │   │
     │   │   ├─ [新增] 对于自动函数化算子，只更新可以 reinplace 的参数（第1226-1228行）
     │   │   │   └─ if is_auto_func and not can_reinplace_per_arg.get(arg_key, False): continue
     │   │   │
     │   │   ├─ [更新] Step 4.1: 更新存储映射（第1230-1252行）
     │   │   │   ├─ [新增] 使用 input_output_map 获取对应的输出索引
     │   │   │   ├─ [新增] 如果映射不存在，回退到 node_flattened[0]
     │   │   │   └─ [原有] 合并存储映射
     │   │   │
     │   │   └─ [更新] Step 4.2: 替换后续节点引用（第1254-1312行）
     │   │       └─ [更新] 条件：not is_auto_func（自动函数化算子不在这里替换引用）
     │   │
     │   └─ [原有] 记录待删除的视图逆操作节点（第1314-1316行）
     │
     ├─ [新增] Step 5: 自动函数化算子记录需要 clone 的参数（第1318-1324行）
     │   └─ node.meta["only_clone_these_tensors"] = [不能 reinplace 的参数]
     │
     └─ [原有] Step 6: 删除冗余节点（第1326-1330行）
         └─ 删除 view_scatter 节点
```

---

## 🔄 详细流程图（带更新点标注）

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

### 阶段1: 统一识别算子类型 [新增]

```
阶段1: 统一识别算子类型并构建参数列表
 │
 ├─ [新增] 初始化变量
 │   ├─ mutated_args = []
 │   ├─ input_output_map = {}
 │   ├─ stream_check_func = None
 │   ├─ is_auto_func = False
 │   ├─ is_multi_inplace = False
 │   └─ npu_op_config = None
 │
 ├─ [新增] 1.1 自动函数化算子 v2
 │   ├─ 识别：node.target == auto_func_v2_target
 │   ├─ all_bases = node.kwargs.get("_all_bases", [])
 │   ├─ mutated_arg_indices = [i for i, base in enumerate(all_bases) if isinstance(base, fx.Node)]
 │   ├─ mutated_args = [(i, all_bases[i]) for i in mutated_arg_indices]
 │   ├─ [新增] input_output_map = {idx: base_output_start + idx for idx in mutated_arg_indices}
 │   │   └─ base_output_start = total_outputs - n_all_bases
 │   └─ stream_check_func = check_multi_stream_for_auto_functionalize
 │
 ├─ [新增] 1.2 自动函数化算子 v1
 │   ├─ 识别：node.target == auto_func_v1_target
 │   ├─ tensors_to_clone, _ = get_mutable_args(_mutable_op)
 │   ├─ mutated_kwargs = [t for t in tensors_to_clone if node.kwargs.get(t) is not None]
 │   ├─ mutated_args = [(name, node.kwargs[name]) for name in mutated_kwargs]
 │   ├─ [新增] input_output_map = dict(zip(mutated_kwargs, output_indices))
 │   │   └─ output_indices = list(range(total_outputs - n_inplace, total_outputs))
 │   └─ stream_check_func = check_multi_stream_for_auto_functionalize
 │
 ├─ [新增] 1.3 自定义多原地算子
 │   ├─ 识别：node.target in inplaceable_npu_ops
 │   ├─ mutated_arg_indices = npu_op_config.mutated_arg
 │   ├─ mutated_args = [(idx, node.args[idx]) for idx in mutated_arg_indices]
 │   ├─ [新增] input_output_map = dict(zip(mutated_arg_indices, output_indices))
 │   │   └─ output_indices = list(range(total_outputs - n_inplace, total_outputs))
 │   └─ stream_check_func = npu_op_config.extra_check
 │
 └─ [原有] 1.4 单原地算子
     ├─ 识别：isinstance(node.target, torch._ops.OpOverload)
     ├─ mutated_args = [(0, node.args[0])]
     ├─ [更新] input_output_map = {0: 0}（统一格式）
     └─ stream_check_func = check_multi_stream_for_single_reinplace
```

---

### Step 1 & 2: 合并循环 [更新/优化]

```
Step 1 & 2: 初始校验和别名后续使用校验（合并循环）
 │
 ├─ [新增] Step 1c（循环外部）：多原地算子的重复参数检查
 │   └─ if is_multi_inplace:
 │       └─ if len(unique_args) != len(mutated_args): continue
 │
 ├─ [优化] 循环初始化
 │   ├─ skip_node = False
 │   ├─ [新增] can_reinplace_per_arg = {}
 │   └─ later_view_inverse_usages_list = []
 │
 └─ 主循环：for arg_key, mutated_arg in mutated_args
     │
     ├─ [更新] Step 1: 初始校验（仅对非自动函数化算子）
     │   │
     │   ├─ [原有] Step 1a: 元数据校验
     │   │   ├─ 检查 fake_result
     │   │   ├─ 检查 FakeTensor
     │   │   ├─ 检查 numel()
     │   │   ├─ 检查 dtype
     │   │   └─ 检查内存重叠
     │   │   └─ [更新] 如果失败：skip_node = True, break
     │   │
     │   ├─ [原有] Step 1b: 程序输入检查
     │   │   └─ [更新] 如果失败：skip_node = True, break
     │   │
     │   └─ [原有] Step 1c: 重复参数检查（单原地算子）
     │       └─ [更新] 仅对单原地算子执行（多原地在循环外部检查）
     │
     ├─ [新增] Step 2: 自动函数化算子的基础检查
     │   ├─ if is_auto_func:
     │   ├─ 检查 fake_result
     │   ├─ 检查 FakeTensor
     │   ├─ 检查 input_storages
     │   └─ [新增] 如果失败：can_reinplace_per_arg[arg_key] = False, continue
     │       └─ 支持部分参数 reinplace
     │
     ├─ [原有] Step 2: 获取存储引用
     │   └─ mutated_arg_storage = StorageWeakRef(...)
     │
     ├─ [原有] Step 2: 获取后续别名使用
     │   ├─ later_node_usages = _get_all_later_node_usages(...)
     │   └─ later_view_inverse_node_usages = _get_view_inverse_node_usages(...)
     │
     ├─ [原有] Step 2: 判断是否可以 reinplace
     │   └─ can_reinplace = len(later_node_usages - later_view_inverse_node_usages) == 0
     │
     ├─ [原有] Step 2: 多流检查
     │   └─ check_stream = stream_check_func(node, mutated_arg)
     │
     └─ [更新] Step 2: 记录结果
         ├─ [更新] can_reinplace_per_arg[arg_key] = can_reinplace and check_stream
         │   └─ 所有算子类型都会赋值（不仅是自动函数化算子）
         └─ later_view_inverse_usages_list.append(later_view_inverse_node_usages)
```

---

### Step 3: 执行原地替换 [更新]

```
Step 3: 执行原地替换
 │
 ├─ [原有] Step 3a: 处理 view_scatter（仅对单原地算子）
 │   ├─ [更新] 条件：not is_auto_func and not is_multi_inplace
 │   ├─ view_op = _VIEW_INVERSE_MAP[node.target]
 │   ├─ slice_node = gm.graph.create_node("call_function", view_op, ...)
 │   └─ gm.graph.create_node("call_function", torch.ops.aten.copy_.default, ...)
 │
 └─ [更新] Step 3b: 替换为原地算子
     ├─ [更新] 条件：not is_auto_func（自动函数化算子不在这里替换）
     ├─ [新增] if is_multi_inplace:
     │   └─ node.target = npu_op_config.inplace_op
     └─ [原有] else:
         └─ node.target = _maybe_get_inplace_op(node.target)
```

---

### Step 4: 更新别名映射和引用 [更新]

```
Step 4: 更新别名映射和引用
 │
 └─ 循环：for idx, (arg_key, mutated_arg) in enumerate(mutated_args)
     │
     ├─ [新增] 对于自动函数化算子，只更新可以 reinplace 的参数
     │   └─ if is_auto_func and not can_reinplace_per_arg.get(arg_key, False): continue
     │
     ├─ [更新] Step 4.1: 更新存储映射
     │   ├─ [新增] 使用 input_output_map 获取对应的输出索引
     │   │   └─ if arg_key in input_output_map:
     │   │       └─ out_idx = input_output_map[arg_key]
     │   ├─ [新增] 回退：如果映射不存在，使用 node_flattened[0]
     │   └─ [原有] 合并存储映射
     │
     └─ [更新] Step 4.2: 替换后续节点引用
         └─ [更新] 条件：not is_auto_func（自动函数化算子不在这里替换引用）
```

---

### Step 5: 记录元数据 [新增]

```
Step 5: 记录元数据
 │
 ├─ [原有] 记录待删除的视图逆操作节点
 │   └─ all_later_view_inverse_nodes_to_delete.update(usages)
 │
 └─ [新增] 自动函数化算子：记录需要 clone 的参数
     └─ if is_auto_func:
         └─ node.meta["only_clone_these_tensors"] = [不能 reinplace 的参数]
```

---

## 📊 关键更新点总结表

| 更新点 | 类型 | 位置 | 说明 |
|--------|------|------|------|
| **阶段1: 统一识别** | [新增] | 第977-1069行 | 统一识别所有算子类型，构建参数列表 |
| **自动函数化算子 v2** | [新增] | 第985-1011行 | 支持 auto_functionalized_v2 |
| **自动函数化算子 v1** | [新增] | 第1013-1033行 | 支持 auto_functionalized |
| **自定义多原地算子** | [新增] | 第1035-1053行 | 支持 inplaceable_npu_ops |
| **input_output_map** | [新增] | 第979行，多处使用 | 输入输出映射机制 |
| **Step 1 & 2 合并循环** | [优化] | 第1071-1172行 | 合并两个循环，减少重复遍历 |
| **Step 1c（循环外部）** | [新增] | 第1073-1076行 | 多原地算子的重复参数检查 |
| **can_reinplace_per_arg** | [新增] | 第1079行，多处使用 | 记录每个参数的 reinplace 结果 |
| **自动函数化基础检查** | [新增] | 第1131-1147行 | 在 Step 2 中统一处理 |
| **部分 reinplace 支持** | [新增] | 第1131-1147行，第1318-1324行 | 支持部分参数 reinplace |
| **Step 4.1 使用 input_output_map** | [新增] | 第1236-1240行 | 使用映射获取输出索引 |
| **Step 4.2 条件更新** | [更新] | 第1254行 | 自动函数化算子不替换引用 |
| **only_clone_these_tensors** | [新增] | 第1318-1324行 | 记录需要 clone 的参数 |

---

## 🔍 详细更新点说明

### 1. 阶段1: 统一识别算子类型 [新增]

**原始实现**：
- 只识别单原地算子
- 直接使用 `args[0]` 作为 `self_arg`

**更新后**：
- 统一识别所有算子类型
- 构建统一的 `mutated_args` 和 `input_output_map`
- 支持自动函数化算子 v1/v2、自定义多原地算子

### 2. Step 1 & 2 合并循环 [优化]

**原始实现**：
- Step 1 一个循环
- Step 2 另一个循环
- 重复遍历 `mutated_args`

**更新后**：
- 合并为一个循环
- 在同一个循环中依次执行 Step 1 和 Step 2
- 减少重复遍历，提高性能

### 3. Step 1c（循环外部）[新增]

**原始实现**：
- 重复参数检查在循环内部
- 只检查单原地算子

**更新后**：
- 多原地算子的重复参数检查移到循环外部
- 避免重复计算

### 4. can_reinplace_per_arg [新增]

**原始实现**：
- 没有这个机制
- 只支持全部 reinplace 或全部不 reinplace

**更新后**：
- 所有算子类型都会赋值
- 支持部分参数 reinplace（自动函数化算子）

### 5. 自动函数化算子的基础检查 [新增]

**原始实现**：
- 没有自动函数化算子的处理

**更新后**：
- 在 Step 2 中统一处理自动函数化算子的基础检查
- 支持部分参数 reinplace

### 6. input_output_map [新增]

**原始实现**：
- 单原地算子：输入和输出是同一个（位置 0）
- 不需要映射

**更新后**：
- 多参数算子需要映射
- 用于 Step 4.1 中正确更新存储映射

### 7. Step 4.1 使用 input_output_map [新增]

**原始实现**：
- 单原地算子：直接使用 `node_flattened[0]`

**更新后**：
- 使用 `input_output_map` 获取对应的输出索引
- 支持多参数算子

### 8. Step 4.2 条件更新 [更新]

**原始实现**：
- 所有算子类型都替换引用

**更新后**：
- 自动函数化算子不在这里替换引用
- 保留给后续分解阶段处理

### 9. only_clone_these_tensors [新增]

**原始实现**：
- 没有这个机制

**更新后**：
- 自动函数化算子记录需要 clone 的参数
- 供后续分解阶段使用

---

## 🎯 关键决策点流程图

```
节点处理开始
 │
 ├─ [新增] 识别算子类型
 │   ├─ 自动函数化 v2？ → [新增] 构建 bases 列表和 input_output_map
 │   ├─ 自动函数化 v1？ → [新增] 构建 kwargs 列表和 input_output_map
 │   ├─ 自定义多原地？ → [新增] 从配置获取参数索引和 input_output_map
 │   └─ 单原地？ → [原有] 使用 args[0]
 │
 ├─ [新增] 多原地算子重复参数检查（循环外部）
 │   └─ 如果重复 → 跳过节点
 │
 ├─ [优化] 合并循环：Step 1 & 2
 │   │
 │   ├─ [更新] Step 1（仅非自动函数化算子）
 │   │   ├─ 元数据检查失败 → skip_node = True, break
 │   │   ├─ 程序输入检查失败 → skip_node = True, break
 │   │   └─ 重复参数检查失败 → skip_node = True, break
 │   │
 │   ├─ [新增] Step 2（自动函数化算子基础检查）
 │   │   └─ 检查失败 → can_reinplace_per_arg[arg_key] = False, continue
 │   │
 │   ├─ [原有] Step 2（后续使用检查）
 │   │   └─ 所有算子类型都执行
 │   │
 │   └─ [更新] Step 2（记录结果）
 │       └─ can_reinplace_per_arg[arg_key] = can_reinplace and check_stream
 │
 ├─ [原有] 循环后检查
 │   ├─ skip_node == True？ → 跳过节点
 │   └─ [更新] 非自动函数化算子：所有参数都必须满足
 │
 ├─ [更新] Step 3: 执行替换
 │   ├─ [更新] view_scatter：not is_auto_func and not is_multi_inplace
 │   └─ [更新] 替换算子：not is_auto_func
 │
 ├─ [更新] Step 4: 更新映射和引用
 │   ├─ [新增] 自动函数化算子：只更新可以 reinplace 的参数
 │   ├─ [新增] 使用 input_output_map 获取输出索引
 │   └─ [更新] 替换引用：not is_auto_func
 │
 └─ [新增] Step 5: 记录需要 clone 的参数（自动函数化算子）
```

---

## 📈 数据流示例

### 示例 1: 单原地算子 [原有]

```
输入：node = add(x, y)
 │
 ├─ 识别：单原地算子
 │   ├─ mutated_args = [(0, x)]
 │   └─ input_output_map = {0: 0}
 │
 ├─ Step 1 & 2（循环 1 次）
 │   ├─ Step 1: 检查 x（元数据、程序输入、重复参数）
 │   └─ Step 2: 检查 x（后续使用、多流）
 │
 ├─ Step 3: node.target = add_
 │
 └─ Step 4: 更新存储映射和引用
```

### 示例 2: 自定义多原地算子 [新增]

```
输入：node = multi_op(x, y, z)  # 修改 x 和 y
 │
 ├─ 识别：自定义多原地算子
 │   ├─ mutated_args = [(0, x), (1, y)]
 │   └─ input_output_map = {0: 2, 1: 3}  # 输出在最后 2 个位置
 │
 ├─ Step 1c（循环外部）：检查 x 和 y 是否重复
 │
 ├─ Step 1 & 2（循环 2 次）
 │   ├─ 循环 1：检查 x
 │   └─ 循环 2：检查 y
 │
 ├─ Step 3: node.target = multi_op_inplace
 │
 └─ Step 4: 更新 x 和 y 的存储映射和引用
```

### 示例 3: 自动函数化算子 v2（部分 reinplace）[新增]

```
输入：node = auto_functionalized_v2(op, base0, base1, base2, _all_bases=[base0, base1, base2])
 │
 ├─ 识别：自动函数化算子 v2
 │   ├─ mutated_args = [(0, base0), (1, base1), (2, base2)]
 │   └─ input_output_map = {0: 2, 1: 3, 2: 4}  # size(out)=1, n_all_bases=3
 │
 ├─ Step 1: 跳过（自动函数化算子）
 │
 ├─ Step 2（循环 3 次）
 │   ├─ 循环 1：base0 检查 → can_reinplace_per_arg[0] = True
 │   ├─ 循环 2：base1 检查 → can_reinplace_per_arg[1] = False（程序输入）
 │   └─ 循环 3：base2 检查 → can_reinplace_per_arg[2] = True
 │
 ├─ Step 3: 跳过（自动函数化算子不在这里替换）
 │
 ├─ Step 4: 只更新 base0 和 base2 的存储映射
 │
 └─ Step 5: only_clone_these_tensors = [1]  # base1 需要 clone
```

---

## 🔑 关键更新点快速参考

### [新增] 功能

1. ✅ **自动函数化算子 v1/v2 支持**
2. ✅ **自定义多原地算子支持**
3. ✅ **部分参数 reinplace 支持**
4. ✅ **input_output_map 机制**
5. ✅ **only_clone_these_tensors 元数据**

### [更新] 功能

1. ✅ **Step 1 & 2 合并循环**
2. ✅ **Step 1c 移到循环外部（多原地算子）**
3. ✅ **Step 4.1 使用 input_output_map**
4. ✅ **Step 4.2 条件更新（自动函数化算子不替换引用）**

### [优化] 功能

1. ✅ **消除重复检查**
2. ✅ **减少循环次数**
3. ✅ **统一处理流程**

---

## 📝 总结

本次更新主要实现了：

1. **[新增] 多参数算子支持**：自动函数化算子 v1/v2、自定义多原地算子
2. **[新增] 部分 reinplace 支持**：自动函数化算子可以部分参数 reinplace
3. **[新增] input_output_map 机制**：统一管理输入输出映射
4. **[优化] 代码结构**：合并循环，消除重复检查
5. **[更新] 处理逻辑**：根据算子类型进行差异化处理

所有更新点已在流程图中用 `[原有]`、`[新增]`、`[更新]`、`[优化]` 标记。

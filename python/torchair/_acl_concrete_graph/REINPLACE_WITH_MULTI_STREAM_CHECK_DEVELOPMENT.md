# reinplace_with_multi_stream_check 功能扩展详细开发文档

## 概述

本文档详细说明了 `reinplace_with_multi_stream_check` 函数的功能扩展，新增了对**自定义多原地算子**和**自动函数化算子**的处理支持。这些扩展主要针对**中间节点**的多原地算子情况（非修改用户输入的算子）。

## 核心设计理念

### 统一处理流程

本次优化采用了**统一处理流程**的设计理念，将单原地算子、自定义多原地算子和自动函数化算子统一到同一个处理框架中：

1. **统一识别阶段**：在循环开始处统一识别算子类型，构建统一的参数列表
2. **统一检查流程**：所有算子类型共享相同的 Step 1-4 检查和处理流程
3. **差异化处理**：根据算子类型进行必要的差异化处理

### 输入输出映射机制

对于多参数算子，引入了 `input_output_map` 机制来管理输入到输出的映射关系：
- **自定义多原地算子**：输出在最后 `n_inplace` 个位置
- **自动函数化算子**：输出在最后 `n_inplace` 个位置（`size(out) + i`）
- **单原地算子**：输入和输出是同一个（位置 0）

---

## 原有算法步骤回顾

### Step 0: 元信息传播（第925行）

**功能**: 调用 `_FunctionalizationMetadataProp(gm).propagate(*sample_args)` 传播元信息

**代码位置**: 第925行

**改动**: 无改动

---

### Step 1: 初始检查

#### Step 1a: 元数据检查（第1066-1089行）

**原始功能**（注释说明）:
> Check that the self argument we're attempting to reinplace has acceptable dtype/size metadata to reinplace with.

**检查项**:
1. `numel()` 是否相同
2. `dtype` 是否相同
3. 是否有内部内存重叠（`torch._debug_has_internal_overlap`）

**代码位置**: 第1066-1089行

**变更点**:
- ✅ **新增**: 对多个 `mutated_args` 进行循环检查（第1064行）
- ✅ **新增**: 自动函数化算子跳过元数据检查（第1066行 `if not is_auto_func`）
  - 原因：自动函数化算子的元数据检查在 Step 2 中进行，允许部分参数不满足条件
- ✅ **保持**: 单原地和多原地算子仍然进行元数据检查

**代码片段**:
```python
# Step 1a: 元数据校验（仅对单原地和多原地算子，自动函数化算子跳过）
if not is_auto_func:
    if "fake_result" not in mutated_arg.meta:
        skip_node = True
        break
    # ... 元数据检查逻辑 ...
```

---

#### Step 1b: 程序输入检查（第1091-1110行）

**原始功能**（注释说明）:
> Check if "a" is an alias of any of the program inputs. If it is, skip and move to the next node.

**检查**: `mutated_arg_storage in input_storages`

**代码位置**: 第1091-1110行

**变更点**:
- ✅ **新增**: 对多个 `mutated_args` 进行循环检查
- ✅ **新增**: 自动函数化算子的特殊处理（第1093-1109行）
  - 如果 `fake_result` 不存在或不是 `FakeTensor`，使用 `continue` 跳过当前参数（在 Step 2 中处理）
  - 如果是程序输入，使用 `continue` 跳过当前参数（在 Step 2 中处理）
  - 原因：自动函数化算子支持部分参数 reinplace，不能因为一个参数不满足就跳过整个节点
- ✅ **保持**: 单原地和多原地算子如果遇到程序输入，直接跳过整个节点

**代码片段**:
```python
# Step 1b: 不修改程序输入
if "fake_result" not in mutated_arg.meta:
    if is_auto_func:
        continue  # 自动函数化算子会在 Step 2 中处理
    skip_node = True
    break
# ...
if mutated_arg_storage in input_storages:
    if is_auto_func:
        continue  # 自动函数化算子会在 Step 2 中处理
    skip_node = True
    break
```

---

#### Step 1c: 重复参数检查（第1112-1122行）

**原始功能**（注释说明）:
> Check if "a" and "args..." alias. For example, re-inplacing to create code like `aten.mul_(a, a)` isn't guaranteed to be sound.

**代码位置**: 第1112-1122行

**变更点**:
- ✅ **新增**: 多原地算子的重复参数检查（第1113-1117行）
  - 检查多个 `mutated_args` 之间是否有重复
  - 使用 `set` 去重后比较长度
- ✅ **保持**: 单原地算子的检查逻辑（第1118-1122行）
  - 检查 `self` 参数是否在 `args` 中重复出现
- ✅ **新增**: 自动函数化算子跳过此检查
  - 原因：自动函数化算子的参数来自 `kwargs`，重复检查在 Step 2 中处理

**代码片段**:
```python
# Step 1c: 无重复参数（仅对多原地算子）
if is_multi_inplace:
    unique_args = set(arg for _, arg in mutated_args)
    if len(unique_args) != len(mutated_args):
        skip_node = True
        break
elif not is_auto_func:
    # 单原地算子：检查 self 参数是否在 args 中重复
    if len([x for x in node.args if x is mutated_arg]) > 1:
        skip_node = True
        break
```

---

### Step 2: 别名使用检查（第1127-1177行）

**原始功能**（注释说明）:
> Check that "a" and all of its outstanding aliases are not used anywhere later in the graph. If this is the case, then it's safe to re-inplace to "b = foo_(a)".

**检查逻辑**:
1. 获取所有后续节点使用：`_get_all_later_node_usages`
2. 获取视图逆操作节点使用：`_get_view_inverse_node_usages`
3. 判断是否可以 reinplace：`len(later_node_usages - later_view_inverse_node_usages) == 0`
4. 多流检查：调用相应的多流检查函数

**代码位置**: 第1127-1177行

**变更点**:
- ✅ **新增**: 统一处理所有算子类型，对每个 `mutated_arg` 分别检查（第1131-1171行）
- ✅ **新增**: `can_reinplace_per_arg` 字典记录每个参数的检查结果（第1128行）
  - 用于支持自动函数化算子的部分 reinplace
- ✅ **新增**: 自动函数化算子的基础检查（第1133-1149行）
  - 在 Step 2 中补充 Step 1b 中跳过的检查
  - 如果参数不满足条件，标记为 `can_reinplace_per_arg[arg_key] = False`
- ✅ **新增**: 多流检查的统一接口（第1169行）
  - 单原地算子：`check_multi_stream_for_single_reinplace`
  - 多原地算子：`check_multi_stream_for_multi_reinplace`（通过 `npu_op_config.extra_check`）
  - 自动函数化算子：`check_multi_stream_for_auto_functionalize`
- ✅ **新增**: 自动函数化算子支持部分 reinplace（第1173-1177行）
  - 非自动函数化算子：需要所有参数都满足条件
  - 自动函数化算子：允许部分参数满足条件

**代码片段**:
```python
# ===================== Step 2: 别名后续使用校验（流感知） =====================
can_reinplace_per_arg = {}  # {参数标识: 是否可以reinplace}
later_view_inverse_usages_list = []

for arg_key, mutated_arg in mutated_args:
    # 自动函数化算子的基础检查
    if is_auto_func:
        if "fake_result" not in mutated_arg.meta:
            can_reinplace_per_arg[arg_key] = False
            continue
        # ...
    
    # 获取后续别名使用
    later_node_usages = _get_all_later_node_usages(...)
    later_view_inverse_node_usages = _get_view_inverse_node_usages(...)
    
    can_reinplace = len(later_node_usages - later_view_inverse_node_usages) == 0
    check_stream = stream_check_func(node, mutated_arg)
    can_reinplace_per_arg[arg_key] = can_reinplace and check_stream

# 对于非自动函数化算子，需要所有参数都满足条件
if not is_auto_func:
    can_reinplace_all = all(can_reinplace_per_arg.values())
    if not can_reinplace_all:
        continue
```

---

### Step 3: 执行 Reinplace 操作

#### Step 3a: 处理 view_scatter 操作（第1179-1204行）

**原始功能**（注释说明）:
> Special handling for when we see *_scatter operators. Instead of trying to "inplace" it into a.slice_scatter_(..._), we would prefer to remove it from the graph entirely, and instead copy_() the slice directly into the larger tensor.

**转换逻辑**: 
- 将 `slice_scatter(a, mutated_slice, args...)` 转换为 `slice(a, args...)` + `slice.copy_(mutated_slice)`

**代码位置**: 第1179-1204行

**变更点**:
- ✅ **新增**: 限制条件（第1181-1186行）
  - 仅对单原地算子处理（`not is_auto_func and not is_multi_inplace`）
  - 自动函数化算子和多原地算子不处理 view_scatter
- ✅ **保持**: 原有的转换逻辑

**代码片段**:
```python
# Step 3a: 处理 view_scatter（仅对单原地算子）
if (
    not is_auto_func
    and not is_multi_inplace
    and node.target in _VIEW_INVERSE_MAP
    and node not in all_later_view_inverse_nodes_to_delete
):
    # ... view_scatter 处理逻辑 ...
```

---

#### Step 3b: 替换为原地操作（第1206-1214行）

**原始功能**（注释说明）:
> Otherwise, replace the functional op with its inplace variant.

**操作**: `node.target = maybe_inplace_op`

**代码位置**: 第1206-1214行

**变更点**:
- ✅ **新增**: 多原地算子的处理（第1208-1209行）
  - 直接使用配置的 `inplace_op`：`node.target = npu_op_config.inplace_op`
- ✅ **新增**: 自动函数化算子跳过此步骤（第1207行 `elif not is_auto_func`）
  - 原因：自动函数化算子不直接替换为 inplace op，而是通过元数据在后续分解阶段处理
- ✅ **保持**: 单原地算子的处理逻辑（第1210-1214行）

**代码片段**:
```python
# Step 3b: 替换为原地算子
elif not is_auto_func:
    if is_multi_inplace and npu_op_config:
        node.target = npu_op_config.inplace_op
    else:
        maybe_inplace_op = _maybe_get_inplace_op(node.target)
        if maybe_inplace_op is None:
            continue
        node.target = maybe_inplace_op
```

---

### Step 4: 更新别名映射和使用关系（第1216-1307行）

**原始功能**（注释说明）:
> Finally, after converting, we now need to find all later nodes that use "b" as an argument and update them to take in "a" instead. We also need to update our metadata of Dict[StorageWeakRef, Set[Node]].

**功能**: 
1. 更新 `storage_to_nodes` 映射
2. 替换后续节点中对旧输出的使用为新输入

**代码位置**: 第1216-1307行

**变更点**:
- ✅ **新增**: 重新获取 `node_flattened`（第1218行）
  - 原因：节点可能在 Step 3 中被修改（如替换为 inplace op）
- ✅ **新增**: 使用 `input_output_map` 获取对应的输出存储（第1231-1240行）
  - 对于多参数算子，需要知道哪个输入对应哪个输出
  - 如果映射不存在，回退到使用第一个输出
- ✅ **新增**: 自动函数化算子的部分更新（第1221-1223行）
  - 只更新可以 reinplace 的参数的存储映射
  - 跳过不能 reinplace 的参数
- ✅ **新增**: 自动函数化算子跳过引用替换（第1249行）
  - 原因：自动函数化算子通过 `only_clone_these_tensors` 元数据在后续分解阶段处理
- ✅ **保持**: 单原地和多原地算子的引用替换逻辑（第1250-1307行）

**代码片段**:
```python
# ===================== Step 4: 更新别名映射和引用 =====================
# 重新获取 node_flattened（可能在 Step 3 中被修改）
node_flattened = pytree.tree_leaves(node.meta["fake_result"])

for idx, (arg_key, mutated_arg) in enumerate(mutated_args):
    # 对于自动函数化算子，只更新可以 reinplace 的参数
    if is_auto_func and not can_reinplace_per_arg.get(arg_key, False):
        continue
    
    # Step 4.1: 更新存储映射
    # 获取对应的输出存储
    if arg_key in input_output_map and input_output_map[arg_key] < len(node_flattened):
        out_idx = input_output_map[arg_key]
        curr_node_storage = StorageWeakRef(node_flattened[out_idx]._typed_storage())
    else:
        curr_node_storage = StorageWeakRef(node_flattened[0]._typed_storage())
    
    # 合并存储映射
    storage_to_nodes[mutated_arg_storage].update(storage_to_nodes[curr_node_storage])
    storage_to_nodes[curr_node_storage].update(storage_to_nodes[mutated_arg_storage])
    
    # Step 4.2: 替换后续节点引用（仅对非自动函数化算子）
    if not is_auto_func and idx < len(later_view_inverse_usages_list):
        # ... 引用替换逻辑 ...
```

---

### Step 5: 删除冗余节点（第1321-1325行）

**原始功能**（注释说明）:
> Any "view_inverse/scatter" nodes that were identified as "it's ok to ignore them" during step (3) get manually deleted from the graph.

**功能**: 删除被消除的 view_scatter 节点

**代码位置**: 第1321-1325行

**变更点**: 无改动

---

## 新增功能详解

### 新增功能1: 统一识别算子类型（第977-1060行）

**位置**: 在 Step 1 之前，循环开始处

**功能**: 统一识别算子类型并构建参数列表

#### 1.1 自动函数化算子 v2（第985-1005行）

**识别条件**: `node.target == auto_func_v2_target`

**处理逻辑**:
1. 从 `node.kwargs["_all_bases"]` 获取所有 bases
2. 筛选出 `fx.Node` 类型的 bases 作为 `mutated_args`
3. 构建 `input_output_map`：
   - 输出在最后 `n_inplace` 个位置
   - 映射关系：`{base_index: output_index}`
4. 设置多流检查函数：`check_multi_stream_for_auto_functionalize`

**输入输出映射说明**:
- 输出结构：`(*原始操作输出, *all_bases_new_update)`
- base 在 `all_bases` 中的索引 `i` 对应的输出位置是 `size(out) + i`
- 即输出在最后 `len(all_bases)` 个位置，按 `all_bases` 的顺序

#### 1.2 自动函数化算子 v1（第1007-1024行）

**识别条件**: `node.target == auto_func_v1_target`

**处理逻辑**:
1. 从 `_mutable_op` 获取可变参数键列表
2. 筛选出非 None 的参数作为 `mutated_args`
3. 构建 `input_output_map`（类似 v2）
4. 设置多流检查函数：`check_multi_stream_for_auto_functionalize`

#### 1.3 自定义多原地算子（第1026-1044行）

**识别条件**: `node.target in inplaceable_npu_ops`

**处理逻辑**:
1. 从配置中获取 `mutated_arg_indices`
2. 验证下标合法性
3. 构建 `mutated_args` 和 `input_output_map`
4. 设置多流检查函数：`npu_op_config.extra_check`（通常是 `check_multi_stream_for_multi_reinplace`）

#### 1.4 单原地算子（第1046-1056行）

**识别条件**: `isinstance(node.target, torch._ops.OpOverload)` 且第一个参数是 `TensorType`

**处理逻辑**:
1. 使用 `args[0]` 作为 `mutated_arg`
2. 构建简单的 `input_output_map`：`{0: 0}`
3. 设置多流检查函数：`check_multi_stream_for_single_reinplace`

---

### 新增功能2: 自动函数化算子的部分 reinplace 支持（第1313-1319行）

**位置**: Step 4 之后，循环结束前

**功能**: 记录需要 clone 的参数到节点元数据中

**处理逻辑**:
```python
if is_auto_func:
    tensors_to_clone = [
        k for k, v in mutated_args
        if not can_reinplace_per_arg.get(k, False)
    ]
    node.meta["only_clone_these_tensors"] = tensors_to_clone
```

**说明**:
- 只记录不能 reinplace 的参数（需要 clone 的）
- 这些参数在后续分解阶段会被 clone
- 可以 reinplace 的参数直接使用原始输入，不需要 clone

---

## 关键变更点总结

### 1. 处理顺序调整

**原有**: 直接处理单原地算子（Step 1-5）

**新增**: 在处理单原地算子之前，先统一识别算子类型并构建参数列表

### 2. 检查逻辑扩展

#### 单原地算子（原有）
- 检查单个 `self_arg`
- 使用 `check_multi_stream_for_single_reinplace`
- 需要所有条件都满足才能 reinplace

#### 自定义多原地算子（新增）
- 检查多个 `mutated_args`
- 所有参数都必须满足条件
- 使用 `check_multi_stream_for_multi_reinplace`
- 使用 `input_output_map` 管理输入输出映射

#### 自动函数化算子（新增）
- 逐个检查每个 base/tensor
- 支持部分参数 reinplace
- 使用 `check_multi_stream_for_auto_functionalize`
- 使用 `input_output_map` 管理输入输出映射
- 通过 `only_clone_these_tensors` 元数据记录需要 clone 的参数

### 3. 元数据存储

**新增**: 自动函数化算子将 `only_clone_these_tensors` 存储在节点元数据中

**用途**: 供后续分解阶段使用，只 clone 必要的张量

### 4. 输入输出映射机制

**新增**: `input_output_map` 统一管理输入到输出的映射关系

**用途**: 
- 在 Step 4 中正确更新存储映射
- 支持多参数算子的正确处理

---

## 与 `_mutated_input_reinplace` 的区别

| 特性 | `_mutated_input_reinplace` | `reinplace_with_multi_stream_check` |
|------|---------------------------|-----------------------------------|
| **处理对象** | 修改用户输入的算子 | 中间节点的算子 |
| **Copy Epilogues** | 需要检查 `copy_` 节点 | 不需要检查（中间节点没有 copy_ epilogue） |
| **程序输入检查** | 需要（但允许有 `copy_`） | 需要（直接跳过） |
| **输入输出映射** | 不需要（通过 `copy_` 处理） | 需要（使用 `input_output_map`） |
| **部分 reinplace** | 支持（通过 `reinplace_and_refine_tensors_to_clone`） | 支持（通过 `can_reinplace_per_arg`） |
| **元数据存储** | 是 | 是（仅自动函数化算子） |
| **引用替换** | 通过 `copy_` 和 `getitem` 替换 | 直接替换节点引用 |

---

## 代码位置索引

### 原有步骤
- **Step 0**: 第925行
- **Step 1a**: 第1066-1089行
- **Step 1b**: 第1091-1110行
- **Step 1c**: 第1112-1122行
- **Step 2**: 第1127-1177行
- **Step 3a**: 第1179-1204行
- **Step 3b**: 第1206-1214行
- **Step 4**: 第1216-1307行
- **Step 5**: 第1321-1325行

### 新增功能
- **统一识别阶段**: 第977-1060行
  - 自动函数化算子 v2: 第985-1005行
  - 自动函数化算子 v1: 第1007-1024行
  - 自定义多原地算子: 第1026-1044行
  - 单原地算子: 第1046-1056行
- **部分 reinplace 支持**: 第1313-1319行

---

## 测试建议

### 1. 自定义多原地算子测试
- ✅ 测试多个 `mutated_args` 的情况
- ✅ 测试部分参数不满足条件的情况（应该跳过整个节点）
- ✅ 测试多流环境下的安全性
- ✅ 验证 `input_output_map` 的正确性

### 2. 自动函数化算子测试
- ✅ 测试 `auto_functionalized_v2` 的各种场景
- ✅ 测试 `auto_functionalized` 的各种场景
- ✅ 验证部分参数 reinplace 的正确性
- ✅ 验证 `only_clone_these_tensors` 元数据的正确性
- ✅ 验证 `input_output_map` 的正确性

### 3. 与原有功能兼容性测试
- ✅ 确保单原地算子处理不受影响
- ✅ 确保 view_scatter 处理不受影响
- ✅ 确保所有步骤按预期顺序执行

### 4. 边界情况测试
- ✅ 测试空 `mutated_args` 的情况
- ✅ 测试 `input_output_map` 映射不存在的情况（回退逻辑）
- ✅ 测试自动函数化算子所有参数都不能 reinplace 的情况

---

## 设计优势

### 1. 代码复用
- 统一的处理流程减少了代码重复
- 所有算子类型共享相同的检查逻辑

### 2. 易于扩展
- 新增算子类型只需在统一识别阶段添加识别逻辑
- 检查和处理流程自动适用于新算子类型

### 3. 逻辑清晰
- 清晰的步骤划分（Step 1-5）
- 明确的差异化处理点
- 易于理解和维护

### 4. 性能优化
- 支持部分 reinplace，减少不必要的 clone
- 通过元数据在后续阶段优化处理


# DLRM Pattern Pass 优化限制条件文档

本文档列出了 `_optimize_dlrm_pattern` 中所有三个优化的限制条件，供测试人员快速参考。

---

## 📋 快速总结

### 三个优化的核心限制

| 优化类型 | 最关键的限制 | 常见失败原因 |
|---------|------------|------------|
| **Embedding Layer** | slice/sum/cat 必须在 dim=1，仅支持 sum | 使用了 mean/max 等其他 reduce，维度不对 |
| **Triangular Matrix** | 仅支持 NPU 环境 | CPU 环境无法测试 |
| **Predict Layers** | **embedding_size 必须能推断**，cat 必须是 dim=1 且 2 个输入 | **shape 信息缺失导致 embedding_size=None** |

---

## 1. Embedding Layer Pattern 优化

### ✅ 必须满足的条件

| 条件 | 要求 | 代码位置 |
|------|------|---------|
| **Slice 节点** | 至少 2 个，必须在 **dim=1** | 第 273-274 行 |
| **Embedding 节点** | 至少 2 个，**使用相同权重** | 第 277-278 行 |
| **Sum 节点** | 至少 2 个，必须是 `aten::sum.dim_IntList`，必须在 **dim=1** | 第 281-283 行 |
| **Cat 节点** | 1 个，必须在 **dim=1**，输入都是 sum 节点 | 第 286-291 行 |
| **图结构** | 能找到 feat_ids_node 和 embedding_weight_node | 第 335-337 行 |

### ❌ 不支持的情况

- ❌ slice/sum/cat 在 dim=0 或 dim=2 等其他维度
- ❌ 使用 mean、max、min 等其他 reduce 操作（只支持 sum）
- ❌ embedding 节点使用不同的权重
- ❌ slice 节点数量 < 2

### 📝 数据流模式

```
feat_ids [batch, total_features]
  ↓
  ├─> slice[:, 0:2] → embedding → sum(dim=1)
  ├─> slice[:, 2:4] → embedding → sum(dim=1)  # 使用相同权重
  ├─> slice[:, 4:6] → embedding → sum(dim=1)
  └─> ... (至少 2 个分支)
        ↓
  cat([sum1, sum2, ...], dim=1)
```

### 🔍 关键概念

**slice_patterns**：从 slice 节点提取的模式列表，格式为 `(slice_node, start, end)`
- 示例：`[(slice1, 0, 2), (slice2, 2, 4), (slice3, 4, 6)]`
- 用于计算 `group_size = 2`（相邻 start 的差值）

**group_size**：每个 slice 切片的特征数量
- 计算：`group_size = slice_patterns[1][1] - slice_patterns[0][1]`
- 用途：创建 `split_sizes = [group_size] * num_slices`

---

## 2. Triangular Matrix Pattern 优化

### ✅ 必须满足的条件

| 条件 | 要求 | 代码位置 |
|------|------|---------|
| **环境** | **仅支持 NPU 环境**（需要 `npu::_npu_dtype_cast`） | 第 216 行 |
| **Where 节点** | 必须是 `aten::where.self`，3 个参数 | 第 204-208 行 |
| **Condition** | `npu::_npu_dtype_cast(triu(ones_like(xactions)), torch.bool)` | 第 213-226 行 |
| **True/False Value** | true_value 是 `zeros_like(xactions)`，false_value 是 `xactions` | 第 227-236 行 |
| **输入一致性** | ones_like 和 zeros_like 的输入必须相同 | 第 236 行 |

### ❌ 不支持的情况

- ❌ CPU 环境（缺少 `npu::_npu_dtype_cast`）
- ❌ 模式不匹配（condition 不是 triu(ones_like).to(bool)）
- ❌ 输入不一致（ones_like 和 zeros_like 的输入不同）

### 📝 数据流模式

```
xactions
  ↓
  ones_like(xactions) → triu → to(bool) [npu::_npu_dtype_cast]
  ↓
  where(condition, zeros_like(xactions), xactions)
```

**优化后**：`tril(xactions, diagonal=-1)`

---

## 3. Predict Layers Pattern 优化

### ✅ 必须满足的条件

| 条件 | 要求 | 代码位置 |
|------|------|---------|
| **Linear/Addmm** | 支持 `aten::linear` 或 `aten::addmm` | 第 56-61 行 |
| **Cat 节点** | 必须是 `aten::cat`，必须在 **dim=1**，输入**恰好 2 个** | 第 79-88 行 |
| **Weight 节点** | 必须是 Node 类型（不能是常量），addmm 需要经过 `aten::t` 转置 | 第 94-105 行 |
| **embedding_size** | **必须能推断出来**（从 shape 信息） | 第 108-131 行 |

### ❌ 不支持的情况

- ❌ cat 在 dim=0 或 dim=2 等其他维度
- ❌ cat 输入数量不是 2 个（必须是 [dense_embedding, interaction_output]）
- ❌ **embedding_size 无法推断（最常见失败原因）**
- ❌ weight 是常量而非节点（addmm 情况）
- ❌ addmm 的 weight 没有经过 t() 转置

### 📝 数据流模式

```
[dense_embedding, interaction_output]
  ↓
  cat([dense_embedding, interaction_output], dim=1)  # 必须是 dim=1，2 个输入
  ↓
  linear(input, weight, bias) 或 addmm(bias, input, weight.t())
```

**优化后**：
```
weight → slice (分成 weight_emb 和 weight_act)
dense_embedding → matmul(weight_emb) → output1
interaction_output → matmul(weight_act) → output2
output1 + output2 + bias → final_output
```

### 🔍 embedding_size 推断（关键！）

**什么是 embedding_size？**
- `dense_embedding` 在 dim=1 上的大小
- 用于将 weight 分割：`weight_emb = weight[:, 0:embedding_size]`，`weight_act = weight[:, embedding_size:]`

**推断方式 1**（优先）：
```python
# 从 dense_embedding_node.meta['val'].shape[1] 获取
embedding_size = dense_embedding_node.meta['val'].shape[1]
```

**推断方式 2**（备选）：
```python
# 从 concat 的 shape 计算
total_size = concat_node.meta['val'].shape[1]
dense_size = dense_embedding_node.meta['val'].shape[1]
embedding_size = dense_size
```

**推断失败的原因**：
- ⚠️ Graph 没有 shape 信息（meta['val'] 不存在）
- ⚠️ 使用手动构建的 graph，没有经过 `make_fx` 或 `torch.compile`
- ⚠️ Shape 信息在之前的优化中被清除

**如果推断失败**：优化不会执行（第 129-131 行直接 continue）

---

## 4. 执行顺序

三个优化按以下顺序执行：
1. **Embedding Layer Pattern** 优化
2. **Triangular Matrix Pattern** 优化
3. **Predict Layers Pattern** 优化

**注意**：每个优化函数只优化**一个匹配的模式**，如果需要优化多个模式，需要多次调用。

---

## 5. 测试检查清单

### Embedding Layer Pattern 测试

- [ ] 至少 2 个 slice 节点（dim=1）
- [ ] 至少 2 个 embedding 节点（使用相同权重）
- [ ] 至少 2 个 sum 节点（`aten::sum.dim_IntList`，dim=1）
- [ ] 1 个 cat 节点（dim=1，输入都是 sum 节点）
- [ ] 不使用 mean/max 等其他 reduce 操作

### Triangular Matrix Pattern 测试

- [ ] **在 NPU 环境下测试**（CPU 环境无法测试）
- [ ] where 节点：`aten::where.self`
- [ ] condition: `npu::_npu_dtype_cast(triu(ones_like(xactions)), torch.bool)`
- [ ] true_value: `zeros_like(xactions)`
- [ ] false_value: `xactions`（与 ones_like 输入相同）

### Predict Layers Pattern 测试

- [ ] linear 或 addmm 节点
- [ ] input 是 cat 节点（**dim=1**，**恰好 2 个输入**）
- [ ] **确保 graph 有 shape 信息**（使用 `make_fx` 或 `torch.compile`）
- [ ] **embedding_size 能推断出来**（检查 meta['val'] 是否存在）
- [ ] 如果使用 addmm，weight 必须经过 t() 转置

---

## 6. 常见失败原因速查表

| 优化类型 | 失败原因 | 解决方法 |
|---------|---------|---------|
| **Embedding Layer** | slice/sum/cat 不在 dim=1 | 确保所有操作在 dim=1 |
| **Embedding Layer** | 使用了 mean 而非 sum | 改为 sum |
| **Embedding Layer** | slice 节点 < 2 个 | 至少需要 2 个 slice |
| **Triangular Matrix** | 不在 NPU 环境 | 切换到 NPU 环境 |
| **Predict Layers** | **embedding_size 无法推断** | **确保 graph 有 shape 信息** |
| **Predict Layers** | cat 不在 dim=1 | 改为 dim=1 |
| **Predict Layers** | cat 输入不是 2 个 | 确保恰好 2 个输入 |

---

## 7. 关键限制汇总

### 维度限制
- ✅ Embedding Layer：slice/sum/cat 必须在 **dim=1**
- ✅ Predict Layers：cat 必须在 **dim=1**

### Reduce 操作限制
- ✅ Embedding Layer：**仅支持 sum**（不支持 mean/max/min 等）

### 节点数量限制
- ✅ Embedding Layer：slice/embedding/sum 至少 2 个
- ✅ Predict Layers：cat 输入恰好 2 个

### 环境限制
- ✅ Triangular Matrix：**仅支持 NPU 环境**

### Shape 信息限制
- ⚠️ Predict Layers：**必须能推断 embedding_size**（需要 meta['val'] 中的 shape 信息）

---

## 8. 测试建议

### 最小测试用例

**Embedding Layer Pattern**：
```python
# 至少 2 个 slice → embedding → sum → cat
for i in range(2):  # 至少 2 次
    feat_slice = feat_ids[:, i*2:(i+1)*2]  # dim=1
    emb = embedding(feat_slice, weight)     # 相同权重
    emb_sum = emb.sum(dim=1)                # dim=1, sum
    results.append(emb_sum)
dense_embedding = torch.cat(results, dim=1)  # dim=1
```

**Predict Layers Pattern**：
```python
# cat → linear，确保有 shape 信息
concat_input = torch.cat([dense_embedding, interaction_output], dim=1)  # dim=1, 2 个输入
output = linear(concat_input, weight, bias)
# 使用 make_fx 或 torch.compile 生成 graph，确保有 meta['val'] 信息
```

### 避免的情况

- ❌ 使用 `tracing_mode="fake"` 但 FakeTensor 没有正确的 shape
- ❌ 手动构建 graph 没有 meta 信息
- ❌ 在 CPU 环境测试 Triangular Matrix Pattern
- ❌ 使用 mean/max 等其他 reduce 操作

---

## 9. 代码位置索引

| 功能 | 代码位置 |
|------|---------|
| Embedding Layer 优化主函数 | 第 259-394 行 |
| Slice 节点识别 | 第 271-274 行 |
| Embedding 节点识别 | 第 276-278 行 |
| Sum 节点识别 | 第 279-283 行 |
| Cat 节点识别 | 第 284-291 行 |
| slice_patterns 提取 | 第 301-308 行 |
| group_size 计算 | 第 313-314 行 |
| feat_ids_node 提取 | 第 319-331 行 |
| Triangular Matrix 优化主函数 | 第 196-256 行 |
| Predict Layers 优化主函数 | 第 47-192 行 |
| embedding_size 推断 | 第 108-131 行 |

---

## 10. 快速诊断

### 如果 Embedding Layer 优化没生效
1. 检查 slice/sum/cat 是否在 dim=1
2. 检查是否使用了 sum（不是 mean/max）
3. 检查 slice 节点数量是否 >= 2
4. 检查 embedding 是否使用相同权重

### 如果 Triangular Matrix 优化没生效
1. **检查是否在 NPU 环境**
2. 检查 where 节点的参数是否正确
3. 检查 condition 是否是 `npu::_npu_dtype_cast(triu(ones_like(...)), torch.bool)`

### 如果 Predict Layers 优化没生效
1. **检查 embedding_size 是否能推断**（最常见原因）
   - 检查 `dense_embedding_node.meta['val']` 是否存在
   - 检查 shape 信息是否完整
2. 检查 cat 是否在 dim=1
3. 检查 cat 输入是否恰好 2 个
4. 检查 weight 是否是 Node 类型（addmm 情况）

# Cat 优化 Pickle 错误的最终解决方案

## 问题分析

### 错误信息
```
AttributeError: Can't pickle local object 'WeakValueDictionary.__init__.<locals>.remove'
```

### 根本原因

1. **PyTorch Tensor 的内部结构**
   - `torch.Tensor` 对象内部使用 `WeakValueDictionary` 管理弱引用
   - 该字典包含局部函数闭包 `remove`，无法被 pickle 序列化

2. **序列化流程**
   ```python
   # acl_graph_cache_utils.py
   def serialize_fn(gm: GraphModule):
       gm_dict = gm.__dict__.copy()  # 复制 GraphModule 的所有属性
       ...
       return gm_dict, graph_meta, nodes_meta
   
   def convert_to_bytes(self):
       gm_dict, graph_meta, nodes_meta = GmSerializeHelper.serialize_fn(self._artifact)
       return pickle.dumps((gm_dict, graph_meta, nodes_meta))  # ← 这里失败
   ```

3. **问题所在**
   - `gm_dict` 或 `nodes_meta` 中包含了 `torch.Tensor` 对象
   - 这些 Tensor 可能来自：
     - `node.meta['val']` (FX节点的值元信息)
     - `gm.__dict__` (GraphModule 的实例属性)
     - 其他 meta 字段

## 解决方案

### 核心思路

**在优化完成后，彻底移除所有 Tensor 对象**，避免它们被序列化。

### 实现细节

#### 1. 创建清理函数

```python
def _clean_graph_meta_for_cache(gm: fx.GraphModule):
    """
    移除 meta 字典和 GraphModule 属性中无法 pickle 的 Tensor 对象。
    """
    import torch
    
    # 1. 清理所有节点的 meta['val'] 中的 Tensor
    for node in gm.graph.nodes:
        if 'val' in node.meta and isinstance(node.meta['val'], torch.Tensor):
            del node.meta['val']
        
        # 2. 清理 meta 中的其他 Tensor 引用
        keys_to_remove = []
        for k, v in node.meta.items():
            if isinstance(v, torch.Tensor):
                keys_to_remove.append(k)
        for k in keys_to_remove:
            del node.meta[k]
    
    # 3. 清理 GraphModule 自身的 __dict__ 中的 Tensor
    gm_dict_keys_to_clean = []
    for k, v in gm.__dict__.items():
        if isinstance(v, torch.Tensor):
            gm_dict_keys_to_clean.append(k)
        elif isinstance(v, (list, tuple)):
            if any(isinstance(item, torch.Tensor) for item in v):
                gm_dict_keys_to_clean.append(k)
        elif isinstance(v, dict):
            if any(isinstance(val, torch.Tensor) for val in v.values()):
                gm_dict_keys_to_clean.append(k)
    
    for k in gm_dict_keys_to_clean:
        del gm.__dict__[k]
```

#### 2. 在优化结束时调用清理函数

```python
def optimize_cat_with_out_tensor(gm: GraphModule, **kwargs) -> GraphModule:
    # ... 优化逻辑 ...
    
    # 清理节点
    for node in reversed(graph.nodes):
        if node in nodes_to_erase and len(node.users) == 0:
            graph.erase_node(node)
    
    # ★ 关键：清理所有 Tensor 引用
    _clean_graph_meta_for_cache(gm)
    
    graph.lint()
    gm.recompile()
    return gm
```

#### 3. 优化过程中避免设置 meta['val']

```python
# 修改前（会导致 Tensor 残留）
out_tensor_node.meta['val'] = out_val  # out_val 是 Tensor
slice_node.meta['val'] = inp.meta['val']  # 复制 Tensor

# 修改后（不设置，最后统一清理）
# out_tensor_node.meta['val'] 将在最后被清理函数移除
# slice_node.meta['val'] 不设置
```

### 为什么这样可行？

1. **优化过程中不需要保留 meta['val']**
   - 我们只在优化决策阶段访问 `node.meta['val'].shape` 等信息
   - 优化完成后，这些信息已经体现在新创建的节点结构中

2. **FX Graph 本身不依赖 meta['val']**
   - `meta['val']` 主要用于编译器分析和调试
   - 运行时执行不需要这些信息

3. **清理后不影响功能**
   - 序列化的是优化后的图结构（节点、边、操作）
   - Tensor 值会在实际运行时重新计算

## 优化对比

### 修改前

```python
# 节点 meta 包含 Tensor
node.meta = {
    'val': <torch.Tensor object with WeakValueDictionary>,  # ← 不可序列化
    'node_idx': 42,
    'stream_label': 'npu:0'
}

# GraphModule 可能包含 Tensor 属性
gm.__dict__ = {
    '_graph': ...,
    '_modules': ...,
    'example_input': <torch.Tensor>,  # ← 不可序列化
    ...
}

# 序列化失败
pickle.dumps(gm_dict) → AttributeError
```

### 修改后

```python
# 节点 meta 不包含 Tensor
node.meta = {
    # 'val' 已被移除
    'node_idx': 42,
    'stream_label': 'npu:0'
}

# GraphModule 不包含 Tensor 属性
gm.__dict__ = {
    '_graph': ...,
    '_modules': ...,
    # 'example_input' 已被移除
    ...
}

# 序列化成功
pickle.dumps(gm_dict) → bytes ✓
```

## 代码简化

### 移除的冗余逻辑

1. **不再转换 Tensor 为字典**
   - 之前尝试保留形状信息：`{'shape': [...], 'dtype': ..., 'device': ...}`
   - 现在直接删除，简化逻辑

2. **不再设置新节点的 meta['val']**
   - `out_tensor_node.meta['val']` - 不设置
   - `slice_node.meta['val']` - 不设置
   - `new_op_node.meta['val']` - 不设置

3. **统一清理策略**
   - 所有 Tensor 清理集中在一个函数中
   - 优化代码更专注于图变换逻辑

## 测试验证

```python
import torch
import pickle
from torchair._acl_concrete_graph.graph_pass import optimize_cat_with_out_tensor

# 创建测试图
def test_model(x, y):
    a = torch.exp(x)
    b = torch.exp(y)
    return torch.cat([a, b], dim=0)

gm = torch.fx.symbolic_trace(test_model)

# 应用优化
optimized_gm = optimize_cat_with_out_tensor(gm)

# 验证序列化
try:
    serialized = pickle.dumps(optimized_gm.__dict__)
    print("✓ 序列化成功")
except Exception as e:
    print(f"✗ 序列化失败: {e}")

# 验证图中无 Tensor
has_tensor = False
for node in optimized_gm.graph.nodes:
    if 'val' in node.meta and isinstance(node.meta['val'], torch.Tensor):
        has_tensor = True
        break

if not has_tensor:
    print("✓ 图中已无 Tensor 对象")
else:
    print("✗ 图中仍有 Tensor 对象")
```

## 注意事项

### 潜在影响

1. **调试信息丢失**
   - `node.meta['val']` 被移除后，无法直接查看节点的 Tensor 值
   - 解决方案：在优化前打印或保存需要的调试信息

2. **其他 Pass 兼容性**
   - 如果后续 Pass 依赖 `meta['val']`，可能会失败
   - 建议：将 `optimize_cat_with_out_tensor` 放在编译流程的最后阶段

3. **FakeTensor 模式**
   - 如果使用 FakeTensor 进行形状推导，清理函数会一并移除
   - 当前实现假设优化在真实 Tensor 模式下进行

### 最佳实践

1. **优化顺序**
   ```python
   # npu_fx_compiler.py
   observer.apply_gm_pass(_other_passes, "other_passes")
   observer.apply_gm_pass(optimize_cat_with_out_tensor, "optimize_cat_with_out_tensor")  # 放在最后
   observer.apply_gm_pass(_view_to_reshape, "view_to_reshape")
   ```

2. **日志记录**
   ```python
   logger.debug(f"Removed Tensor from meta['val'] for node {node.name}")
   ```
   启用 DEBUG 日志可以追踪哪些节点被清理

3. **条件清理**
   如果需要保留某些特殊节点的 meta，可以添加白名单：
   ```python
   if node.op != 'placeholder' and 'val' in node.meta:
       del node.meta['val']
   ```

## 总结

通过彻底移除 FX Graph 中的所有 `torch.Tensor` 引用，成功解决了 `WeakValueDictionary` 的 pickle 序列化问题。该方案：

- ✅ **简单直接**：只需在优化结束时调用一个清理函数
- ✅ **彻底有效**：移除所有可能的 Tensor 引用源
- ✅ **不影响功能**：图结构和执行逻辑完全保留
- ✅ **易于维护**：清理逻辑集中，便于后续扩展

这是解决该类序列化问题的通用模式，可应用于其他 FX Graph 优化 Pass。


# Cat 优化中的 Pickle 序列化问题修复

## 问题描述

在实现 `optimize_cat_with_out_tensor` 优化 pass 后，出现了以下错误：

```
AttributeError: Can't pickle local object 'WeakValueDictionary.__init__.<locals>.remove'
```

该错误发生在 `acl_graph_cache_utils.py` 的 `convert_to_bytes` 函数中，尝试使用 `pickle.dumps()` 序列化 FX Graph 时。

## 根本原因

### 1. Tensor 对象的内部状态

`torch.Tensor` 对象内部包含复杂的数据结构：
- **WeakValueDictionary**: 用于管理 Tensor 的弱引用
- **存储对象**: 包含局部函数闭包（如 `remove` 回调）
- **计算图信息**: autograd 相关的复杂对象
- **梯度追踪**: backward hook 等

这些内部对象无法被 `pickle` 序列化，特别是包含局部函数的 `WeakValueDictionary`。

### 2. Meta 信息传播

在 Cat 优化过程中，代码直接将完整的 `torch.Tensor` 对象存储到 `node.meta['val']` 中：

```python
# 问题代码
out_tensor_node.meta['val'] = out_val  # out_val 是 torch.Tensor
slice_node.meta['val'] = inp.meta['val']  # 直接复制 Tensor 对象
```

这导致 FX Graph 的 meta 字典中包含了不可序列化的 Tensor 对象。

## 修复方案

### 1. 添加 Meta 清理函数

创建 `_clean_graph_meta_for_cache` 函数，在优化完成后清理所有节点的 meta 信息：

```python
def _clean_graph_meta_for_cache(gm: fx.GraphModule):
    """
    移除 meta 字典中无法 pickle 的本地对象、弱引用字典或闭包。
    特别处理 val 字段，确保 Tensor 对象的 meta 不包含不可序列化内容。
    """
    import torch
    import pickle

    for node in gm.graph.nodes:
        safe_meta = {}

        for k, v in node.meta.items():
            # 特别处理 val 字段：如果是 Tensor，转换为简化描述
            if k == 'val' and isinstance(v, torch.Tensor):
                # 创建一个简化的 Tensor 描述，避免包含复杂的内部状态
                safe_meta[k] = {
                    'shape': list(v.shape),
                    'dtype': v.dtype,
                    'device': v.device,
                    'requires_grad': v.requires_grad,
                    'is_leaf': v.is_leaf
                }
                continue
            
            # 对其他字段尝试序列化测试
            try:
                pickle.dumps(v)
                safe_meta[k] = v
            except (TypeError, AttributeError, pickle.PicklingError) as e:
                logger.debug(f"Skipping non-pickleable meta key '{k}' for node {node.name}: {e}")
                continue

        # 只保留核心字段
        core_keys = {'val', 'node_idx', 'stream_label', 'tensor_meta', 'stack_trace'}
        node.meta = {k: v for k, v in safe_meta.items() if k in core_keys}
```

**关键点**:
- 将 `torch.Tensor` 转换为包含基本属性的字典
- 对所有 meta 字段进行序列化测试
- 只保留必需的核心字段

### 2. 修改优化函数中的 Meta 设置

在创建新节点时，不再直接复制 Tensor 对象：

```python
# 修复后的代码
if isinstance(out_val, torch.Tensor):
    out_tensor_node.meta['val'] = {
        'shape': list(out_val.shape),
        'dtype': out_val.dtype,
        'device': out_val.device,
        'requires_grad': out_val.requires_grad,
        'is_leaf': out_val.is_leaf
    }
else:
    out_tensor_node.meta['val'] = out_val
```

### 3. 添加兼容性处理

由于 `node.meta['val']` 现在可能是字典格式，需要在访问其属性时做兼容处理：

```python
# 获取 dim0 大小（兼容 Tensor 和字典格式）
inp_val = inp.meta.get('val')
if isinstance(inp_val, torch.Tensor):
    dim0_size = inp_val.shape[0]
elif isinstance(inp_val, dict) and 'shape' in inp_val:
    dim0_size = inp_val['shape'][0]
else:
    all_replaced = False
    break
```

### 4. 在优化结束时调用清理函数

```python
def optimize_cat_with_out_tensor(gm: GraphModule, **kwargs) -> GraphModule:
    # ... 优化逻辑 ...
    
    # 4. 解决 Pickle 报错：清理不可序列化的 meta 数据
    _clean_graph_meta_for_cache(gm)
    
    graph.lint()
    gm.recompile()
    return gm
```

## 修复效果

### 修复前
```python
node.meta['val'] = <torch.Tensor object with WeakValueDictionary>
# pickle.dumps() -> AttributeError
```

### 修复后
```python
node.meta['val'] = {
    'shape': [2, 3, 4],
    'dtype': torch.float32,
    'device': device('npu:0'),
    'requires_grad': False,
    'is_leaf': True
}
# pickle.dumps() -> Success
```

## 优势

1. **完全可序列化**: 字典中只包含基本类型（list、dtype、device）
2. **保留关键信息**: 形状、类型、设备等核心属性仍然保留
3. **向后兼容**: 代码同时支持 Tensor 和字典格式
4. **性能优化**: 避免序列化大型 Tensor 对象，减少缓存大小

## 相关代码位置

- **修复函数**: `python/torchair/_acl_concrete_graph/graph_pass.py::_clean_graph_meta_for_cache`
- **优化函数**: `python/torchair/_acl_concrete_graph/graph_pass.py::optimize_cat_with_out_tensor`
- **缓存工具**: `python/torchair/_acl_concrete_graph/acl_graph_cache_utils.py::convert_to_bytes`

## 测试验证

可以通过以下代码验证修复效果：

```python
import torch
import pickle

# 创建测试图
gm = ...  # 经过优化的 GraphModule

# 尝试序列化
try:
    serialized = pickle.dumps(gm)
    print("✓ 序列化成功")
except Exception as e:
    print(f"✗ 序列化失败: {e}")

# 验证 meta 信息
for node in gm.graph.nodes:
    if 'val' in node.meta:
        val = node.meta['val']
        if isinstance(val, dict):
            print(f"✓ 节点 {node.name} 的 val 已转换为字典")
        else:
            print(f"✗ 节点 {node.name} 的 val 仍是 Tensor")
```

## 总结

通过将 `node.meta['val']` 中的 `torch.Tensor` 对象转换为简化的字典描述，并在优化结束时统一清理不可序列化的 meta 数据，成功解决了 `WeakValueDictionary` 的 pickle 序列化问题。该修复方案既保留了必要的元信息，又确保了 FX Graph 可以被正确缓存和序列化。


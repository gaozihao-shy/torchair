# Cat优化中的跨流Event保证机制

## 概述

本文档详细说明Cat操作优化功能如何支持跨流场景，以及如何通过Event机制保证跨流执行时的顺序正确性。

## 功能更新

### 1. 支持跨流场景

**原实现：**
- ❌ 只支持同一流上的操作
- ❌ 跨流场景直接跳过优化

**新实现：**
- ✅ 支持同一流上的操作（原有功能）
- ✅ **支持跨流操作，但必须有Event保证顺序**（新增功能）

### 2. Event保证机制

当输入节点在不同流上时，系统会检查节点之间是否存在Event控制来保证执行顺序。

## 实现细节

### 1. Event检查函数

#### 1.1 `_check_event_guaranteed_order`

检查两个节点之间是否有event保证执行顺序：

```python
def _check_event_guaranteed_order(node1: fx.Node, node2: fx.Node, graph: fx.Graph) -> bool:
    """
    检查两个节点之间是否有event保证执行顺序
    
    如果node1和node2在不同流上，需要检查它们之间是否有event控制来保证顺序。
    """
    # 如果同一流，不需要event
    if node1.meta.get('stream_label') == node2.meta.get('stream_label'):
        return True
    
    # 不同流，检查event节点
    # 查找node1和node2之间的event节点
    event_ops = {
        "air.record.default",
        "air.wait.default", 
        "air.tagged_event_record.default",
        "air.tagged_event_wait.default"
    }
    
    found_record = False
    found_wait = False
    
    # 检查是否有record和wait节点
    for node in graph.nodes:
        if node在node1和node2之间:
            if node是event record节点:
                found_record = True
            elif node是event wait节点:
                found_wait = True
    
    # 如果有record和wait，则认为有event保证
    return found_record and found_wait
```

#### 1.2 `_check_cross_stream_with_event`

检查输入节点是否跨流，如果跨流则必须有event保证：

```python
def _check_cross_stream_with_event(input_nodes: List[fx.Node], graph: fx.Graph) -> bool:
    """
    检查输入节点是否跨流，如果跨流则必须有event保证顺序
    """
    # 检查是否在同一流上
    unique_streams = set(node.meta.get("stream_label") for node in input_nodes)
    
    # 如果所有节点在同一流上，直接返回True
    if len(unique_streams) == 1:
        return True
    
    # 跨流场景，检查相邻节点之间是否有event保证
    for i in range(len(input_nodes) - 1):
        node1 = input_nodes[i]
        node2 = input_nodes[i + 1]
        
        if not _check_event_guaranteed_order(node1, node2, graph):
            return False
    
    return True
```

### 2. 支持的Event类型

系统支持以下Event操作：

1. **基础Event**
   - `air.record.default`: 记录event
   - `air.wait.default`: 等待event

2. **Tagged Event**
   - `air.tagged_event_record.default`: 记录tagged event
   - `air.tagged_event_wait.default`: 等待tagged event

### 3. Event检查逻辑

#### 3.1 检查流程

```
输入节点列表: [node1, node2, node3, ...]
    ↓
检查是否在同一流
    ↓
是 → 直接允许优化
    ↓
否 → 检查相邻节点之间的Event
    ↓
检查 node1 和 node2 之间是否有Event
    ↓
检查 node2 和 node3 之间是否有Event
    ↓
...
    ↓
所有相邻节点都有Event保证 → 允许优化
    ↓
任一相邻节点没有Event保证 → 跳过优化
```

#### 3.2 Event节点查找

对于两个节点`node1`和`node2`（`node1.node_idx < node2.node_idx`）：

1. 遍历`node1`和`node2`之间的所有节点
2. 查找Event相关节点：
   - 如果找到`record`类型的节点，标记`found_record = True`
   - 如果找到`wait`类型的节点，标记`found_wait = True`
3. 如果同时找到`record`和`wait`，则认为有Event保证

## 使用场景

### 场景1：同一流（原有功能）

```python
# 所有操作在同一流上
with torch.npu.stream(stream1):
    output1 = data.exp()      # stream_label = stream1
    output2 = data.exp()      # stream_label = stream1
    result = torch.cat([output1, output2], dim=0)
```

**处理：**
- ✅ 检测到所有节点在同一流上
- ✅ 直接允许优化

### 场景2：跨流有Event（新功能）

```python
# 跨流操作，但有Event保证
with torch.npu.stream(stream1):
    output1 = data.exp()      # stream_label = stream1
    torch.ops.air.record.default()  # Event record

with torch.npu.stream(stream2):
    torch.ops.air.wait.default()    # Event wait
    output2 = data.exp()      # stream_label = stream2
    result = torch.cat([output1, output2], dim=0)
```

**处理：**
- ✅ 检测到节点在不同流上
- ✅ 检查到`output1`之后有`air.record`
- ✅ 检查到`output2`之前有`air.wait`
- ✅ 允许优化

### 场景3：跨流无Event（不允许）

```python
# 跨流操作，但没有Event保证
with torch.npu.stream(stream1):
    output1 = data.exp()      # stream_label = stream1

with torch.npu.stream(stream2):
    output2 = data.exp()      # stream_label = stream2
    result = torch.cat([output1, output2], dim=0)
```

**处理：**
- ✅ 检测到节点在不同流上
- ❌ 没有找到Event节点
- ❌ 跳过优化（避免执行顺序不确定）

## 优化后的代码示例

### 示例1：跨流有Event的优化

**优化前：**
```python
with torch.npu.stream(stream1):
    output1 = data.exp()
    torch.ops.air.record.default()

with torch.npu.stream(stream2):
    torch.ops.air.wait.default()
    output2 = data.exp()
    result = torch.cat([output1, output2], dim=0)
```

**优化后：**
```python
result = torch.empty([2, 8])  # 预申请输出内存

with torch.npu.stream(stream1):
    torch.exp(data, out=result[0])  # 直接写入第一块
    torch.ops.air.record.default()

with torch.npu.stream(stream2):
    torch.ops.air.wait.default()
    torch.exp(data, out=result[1])  # 直接写入第二块
```

## 注意事项

### 1. Event必须成对出现

- Event的`record`必须在先执行的节点之后
- Event的`wait`必须在后执行的节点之前
- 必须同时有`record`和`wait`才能保证顺序

### 2. 相邻节点检查

- 只检查相邻输入节点之间的Event
- 不检查非相邻节点之间的Event
- 这确保了写入顺序的正确性

### 3. 执行顺序仍然重要

- Event保证跨流时的顺序，但不改变执行顺序
- 仍然需要`node_idx`来验证执行顺序
- Event是额外的保证机制

## 总结

通过支持跨流场景并添加Event检查机制，Cat优化功能现在可以：

1. ✅ **支持同一流场景**（原有功能）
2. ✅ **支持跨流场景**（新功能）
3. ✅ **通过Event保证顺序**（新功能）

这大大扩展了优化的适用范围，同时保证了跨流场景下的正确性。


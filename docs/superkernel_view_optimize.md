# Superkernel场景下View/Transpose算子优化功能开发文档

## 1. 文档信息

| 项目 | 内容 |
|------|------|
| 文档名称 | Superkernel场景下View/Transpose算子优化功能开发文档 |
| 版本号 | v1.0 |
| 创建日期 | 2024 |
| 作者 | TorchAir开发团队 |
| 文档类型 | 开发文档 |

## 2. 概述

### 2.1 目的
本文档描述了在开启superkernel场景下，TorchAir对View/Transpose算子进行优化的功能实现。该功能通过智能识别和优化view类操作（view、transpose、permute等），在保证superkernel作用域内算子正常执行的前提下，减少不必要的内存拷贝和transpose操作，提升模型性能。

### 2.2 范围
本功能适用于基于PyTorch FX图的图模式编译优化，针对昇腾NPU平台上的深度学习模型训练和推理场景，特别是需要在superkernel作用域内使用view/transpose操作的场景。

### 2.3 定义和缩略语
- **Superkernel**：通过`torchair.scope.super_kernel()`标记的作用域，该作用域内的算子会被标记为superkernel属性
- **View操作**：不改变数据内容，只改变tensor形状和步长的操作，包括view、reshape、transpose、permute等
- **反推逻辑**：通过分析tensor的shape和stride信息，推导出最优的Reshape和Transpose组合
- **连续内存**：tensor的内存布局是连续的，stride按照标准顺序排列
- **非连续内存**：tensor的内存布局不连续，需要通过transpose操作来调整

## 3. 功能需求

### 3.1 功能描述
在superkernel场景下，TorchAir支持对View/Transpose算子进行优化：
1. **保持算子可见性**：在superkernel作用域内，view/transpose算子不会被跳过，而是正常转换为GE算子（Reshape、Transpose）
2. **输入参数优化**：对view/transpose算子的输入参数进行优化，通过`optimize_view`函数减少不必要的transpose操作
3. **智能合并**：对于连续的view操作，智能合并为最少的Reshape和Transpose组合

### 3.2 功能流程

#### 3.2.1 作用域检测
系统通过`has_scope_attr()`函数检测当前是否处于superkernel作用域内：
- 如果存在scope属性（包括superkernel scope），则中断反推逻辑
- 走正常的算子converter逻辑，确保算子可见性

#### 3.2.2 View操作识别
系统识别以下view类操作：
- `aten.view.default`
- `aten.reshape.default`
- `aten.transpose.int`
- `aten.permute.default`
- `aten.t.default`

#### 3.2.3 优化策略
根据tensor的内存布局，采用不同的优化策略：

1. **连续内存场景**
   - 仅插入`Reshape`算子
   - 不进行transpose操作

2. **非连续内存场景**
   - 插入`Reshape` + `Transpose` + `Reshape`的组合
   - 通过stride分析，计算最优的transpose参数

## 4. 技术实现

### 4.1 核心代码位置

#### 4.1.1 View优化入口
**文件**：`python/torchair/_ge_concrete_graph/continguous_utils.py`

**关键函数**：`guard_view_input`装饰器

```python
def guard_view_input(func):
    def wrapper(self, target: 'Target', args: Tuple[Argument, ...], kwargs: Dict[str, Any], meta_outputs: Any):
        if self.config.experimental_config.enable_view_optimize:
            # 判断经过的target是可跳过的view类操作，则刷新反推的meta信息
            # 若为不可跳过的view类操作或计算类节点，则对参数做反推的推导
            # 多流场景，为保证切流后的view算子运行在非默认流上，中断反推逻辑，走算子converter逻辑
            if is_view_case(target, args, meta_outputs) and (not has_scope_attr()):
                logger.debug(f"Do view optimize, skip the operator {str(target)}")
                ge_outputs = _get_npu_outputs_of_view_ops(target, args, kwargs, meta_outputs)
                return ge_outputs                     
            else:
                args_new = [optimize_view(arg, self.graph) for arg in args]
                kwargs_new = {key: optimize_view(val, self.graph) for key, val in kwargs.items()}
            return func(self, target, args_new, kwargs_new, meta_outputs)
        else:
            return func(self, target, args, kwargs, meta_outputs)
    return wrapper
```

**关键逻辑**：
- 第145行：`if is_view_case(target, args, meta_outputs) and (not has_scope_attr())`
- 当存在scope属性（superkernel场景）时，不会跳过view算子，而是调用`optimize_view`优化输入参数后正常转换

#### 4.1.2 View优化核心函数
**文件**：`python/torchair/_ge_concrete_graph/continguous.py`

**关键函数**：`optimize_view`

```python
def optimize_view(npu_input, graph):
    """
    优化view操作的输入参数
    
    Args:
        npu_input: 输入的NPU tensor
        graph: GE图对象
        
    Returns:
        优化后的NPU tensor
    """
    # 1. 检查是否经过view类操作
    # 2. 判断内存是否连续
    # 3. 连续：仅插入Reshape
    # 4. 非连续：插入Reshape + Transpose + Reshape
```

**优化流程**：
1. 检查tensor是否经过view类操作
2. 比较npu_shape和meta_shape，判断是否需要优化
3. 检查内存连续性（`is_contiguous`）
4. 连续内存：调用`_build_reshape_node`插入Reshape
5. 非连续内存：调用`_optimize_non_contiguous`插入Reshape+Transpose+Reshape组合

#### 4.1.3 非连续内存优化
**文件**：`python/torchair/_ge_concrete_graph/continguous.py`

**关键函数**：`_optimize_non_contiguous`

```python
def _optimize_non_contiguous(npu_input, meta_input, graph):
    """
    优化非连续内存的view操作
    
    流程：
    1. 分析stride和shape，判断是否需要transpose
    2. 计算transpose的perm参数
    3. 插入Reshape -> Transpose -> Reshape组合
    """
    # 剔除shape为1的stride，并记录shape、stride与index的映射关系
    stride_index_dicts, need_transpose = _build_valid_stride(meta_stride, meta_shape)
    
    if need_transpose:
        # 计算transpose参数
        permlist, src_trans_shape, dst_trans_shape = _build_transpose_perm(stride_index_dicts)
        
        # 插入Reshape -> Transpose -> Reshape
        if src_trans_shape != npu_shape:
            npu_input = _build_reshape_node(npu_input, npu_input_src, src_trans_shape, graph)
        npu_input = ge.Transpose(npu_input, permlist)
        if dst_trans_shape != meta_shape:
            npu_input = _build_reshape_node(npu_input, npu_input_src, meta_shape, graph)
    else:
        npu_input = _build_reshape_node(npu_input, npu_input_src, meta_shape, graph)
    
    return npu_input
```

### 4.2 Scope属性检测

#### 4.2.1 Scope属性管理
**文件**：`python/torchair/scope/_scope_attr.py`

**关键函数**：`has_scope_attr()`

```python
def has_scope_attr():
    """
    检测当前是否存在scope属性
    
    Returns:
        bool: 如果存在scope属性（包括superkernel scope），返回True
    """
    return hasattr(local, 'scope_attr') and len(local.scope_attr._attribute_stack) > 0
```

#### 4.2.2 Superkernel Scope定义
**文件**：`python/torchair/scope/__init__.py`

```python
def super_kernel(scope: str, options: str = ''):
    """
    创建superkernel作用域
    
    Args:
        scope: 作用域名称
        options: 作用域选项
        
    Returns:
        _Scope对象，包含_super_kernel_scope和_super_kernel_options属性
    """
    if scope is None:
        scope = ''
    return _Scope([
        ("_super_kernel_scope", scope),
        ("_super_kernel_options", options)
    ])
```

### 4.3 配置项

#### 4.3.1 启用View优化
**文件**：`python/torchair/configs/experimental_config.py`

```python
class _ExperimentalConfig(NpuBaseConfig):
    def __init__(self):
        # ...
        self.enable_view_optimize = OptionValue(True, [True, False])
        # ...
```

**默认值**：`True`（默认开启）

**使用方式**：
```python
config = CompilerConfig()
config.experimental_config.enable_view_optimize = True  # 默认就是True
```

## 5. 使用方式

### 5.1 基本使用

#### 5.1.1 启用View优化
```python
import torch
import torchair

# 创建配置
config = torchair.CompilerConfig()
config.experimental_config.enable_view_optimize = True  # 默认开启

# 获取backend
npu_backend = torchair.get_npu_backend(compiler_config=config)

# 编译模型
model = torch.compile(model, backend=npu_backend, dynamic=False)
```

#### 5.1.2 Superkernel场景使用
```python
import torch
import torchair

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x):
        # 在superkernel作用域内使用view/transpose
        with torchair.scope.super_kernel('my_scope', 'options'):
            v = x.view(6, 6)          # 会正常转换为Reshape算子
            t = v.transpose(0, 1)      # 会正常转换为Transpose算子
            v2 = t.view(3, 2, 2, 3)    # 会正常转换为Reshape算子
            t2 = v2.transpose(1, 3)    # 会正常转换为Transpose算子
            res = t2 + 1
        return res

# 配置和编译
config = torchair.CompilerConfig()
config.experimental_config.enable_view_optimize = True
npu_backend = torchair.get_npu_backend(compiler_config=config)
model = torch.compile(Model(), backend=npu_backend, dynamic=False)

# 执行
x = torch.randn([36])
result = model(x)
```

### 5.2 优化效果验证

#### 5.2.1 检查生成的算子
```python
def get_graph_transpose_reshape_num(concrete_graph):
    """统计生成的Transpose和Reshape算子数量"""
    transpose_num = 0
    reshape_num = 0
    for node in concrete_graph.graph.op:
        if node.type == "Transpose":
            transpose_num += 1
        if node.type == "Reshape":
            reshape_num += 1
    return transpose_num, reshape_num

# 在GeConcreteGraph.__call__中检查
def wrapper_call(func):
    def wrapper(*args, **kwargs):
        ret = func(*args, **kwargs)
        transpose_num, reshape_num = get_graph_transpose_reshape_num(args[0])
        print(f"Transpose ops: {transpose_num}, Reshape ops: {reshape_num}")
        return ret
    return wrapper
```

#### 5.2.2 测试用例参考
参考测试文件：`tests/st/torchair_st.py`中的`test_view_operator_optimize`测试用例

## 6. 实现细节

### 6.1 内存连续性判断

**函数**：`is_contiguous(stride, shape)`

**判断逻辑**：
1. 检查stride[-1]是否为1（最后一个维度步长为1）
2. 检查stride[i]是否等于stride[i+1] * shape[i+1]（连续内存布局）

### 6.2 Transpose参数计算

**函数**：`_build_transpose_perm(stride_index_dicts)`

**计算流程**：
1. 剔除shape为1的维度
2. 按照stride大小排序
3. 计算permutation列表
4. 计算transpose前后的shape

### 6.3 动态Shape支持

**函数**：`get_sym_node_from_graph(npu_input_src, symbol_dim, graph)`

**处理逻辑**：
1. 从view_faketensor的mapsym中查找动态维度
2. 从graph中查找对应的节点
3. 使用Gather和Shape算子获取动态维度值

## 7. 注意事项

### 7.1 限制条件

1. **Scope属性检测**
   - 只有在没有scope属性的情况下，view算子才会被跳过
   - 在superkernel场景下，view算子会正常转换，确保算子可见性

2. **内存布局要求**
   - 优化基于tensor的stride信息
   - 对于复杂的非连续内存布局，可能需要多个transpose操作

3. **动态Shape支持**
   - 支持动态shape，但需要正确设置mapsym
   - 某些复杂的动态shape场景可能不支持

### 7.2 已知问题

1. **weight_quant_batchmatmul兼容性**
   - 当检测到`npu_weight_quant_batchmatmul`算子时，会自动关闭view优化
   - 参考：`python/torchair/npu_fx_compiler.py:587`

2. **多流场景**
   - 在多流场景下，为保证view算子运行在正确的流上，会中断反推逻辑
   - 这是设计上的考虑，不是bug

### 7.3 性能考虑

1. **优化收益**
   - 对于连续的view操作，可以减少不必要的transpose
   - 对于非连续内存，通过智能合并可以减少算子数量

2. **开销**
   - `optimize_view`函数会在每个view操作的输入参数上执行
   - 对于简单的view操作，优化开销很小

## 8. 测试验证

### 8.1 单元测试

参考测试文件：
- `tests/st/torchair_st.py::test_view_operator_optimize`
- `tests/st/torchair_st.py::test_view_operator_optimize_to_reshape`
- `tests/st/torchair_st.py::test_view_operator_repeat_transpose`

### 8.2 验证要点

1. **算子可见性**：在superkernel场景下，view/transpose算子应该正常出现在GE图中
2. **优化效果**：输入参数应该被优化，减少不必要的transpose
3. **正确性**：优化后的结果应该与原始结果一致

## 9. 相关文件

### 9.1 核心实现文件
- `python/torchair/_ge_concrete_graph/continguous_utils.py` - View优化入口和工具函数
- `python/torchair/_ge_concrete_graph/continguous.py` - View优化核心逻辑
- `python/torchair/scope/_scope_attr.py` - Scope属性管理
- `python/torchair/scope/__init__.py` - Superkernel scope定义

### 9.2 配置文件
- `python/torchair/configs/experimental_config.py` - 配置项定义

### 9.3 测试文件
- `tests/st/torchair_st.py` - View优化相关测试用例
- `tests/st/torchair_scope_st.py` - Superkernel scope测试用例

## 10. 为什么之前没做这个优化

### 10.1 历史设计考虑

在最初实现view优化功能时，设计上有一个重要的权衡：

**核心问题**：在多流场景（包括superkernel scope）下，如何保证view算子能够运行在正确的流上？

**原始方案**：
- 在scope场景下，中断反推逻辑（不跳过view算子）
- 让view算子正常转换为GE算子，确保算子可见性
- 这样可以通过scope属性控制view算子的执行流

**代码证据**：
```144:144:python/torchair/_ge_concrete_graph/continguous_utils.py
            # 多流场景，为保证切流后的view算子运行在非默认流上，中断反推逻辑，走算子converter逻辑
```

### 10.2 之前的问题

虽然原始设计保证了流控制的正确性，但存在一个优化盲点：

1. **流控制正确**：view算子正常转换，可以通过scope属性控制执行流 ✅
2. **输入未优化**：虽然view算子可见了，但输入参数没有经过`optimize_view`优化 ❌
3. **性能损失**：可能包含不必要的transpose操作，影响性能

**之前的代码逻辑**：
```python
if is_view_case(target, args, meta_outputs) and (not has_scope_attr()):
    # 跳过view算子，直接优化（反推逻辑）
    ge_outputs = _get_npu_outputs_of_view_ops(...)
    return ge_outputs
else:
    # 有scope属性时，直接走converter，没有优化输入参数
    return func(self, target, args, kwargs, meta_outputs)  # ❌ 没有优化args
```

### 10.3 现在的改进

**新的实现**：
```python
if is_view_case(target, args, meta_outputs) and (not has_scope_attr()):
    # 无scope：跳过view算子，直接优化
    ge_outputs = _get_npu_outputs_of_view_ops(...)
    return ge_outputs
else:
    # 有scope：不跳过view算子，但优化输入参数 ✅
    args_new = [optimize_view(arg, self.graph) for arg in args]
    kwargs_new = {key: optimize_view(val, self.graph) for key, val in kwargs.items()}
    return func(self, target, args_new, kwargs_new, meta_outputs)
```

**改进效果**：
- ✅ 保持流控制正确性（view算子仍然可见）
- ✅ 优化输入参数，减少不必要的transpose
- ✅ 在保证正确性的前提下，提升性能

### 10.4 设计演进

| 阶段 | 流控制 | 输入优化 | 说明 |
|------|--------|----------|------|
| **原始设计** | ✅ 正确 | ❌ 未优化 | 优先保证流控制正确性 |
| **当前实现** | ✅ 正确 | ✅ 已优化 | 在保证正确性的同时优化性能 |

### 10.5 为什么现在可以做这个优化

1. **技术成熟**：`optimize_view`函数已经成熟稳定，可以安全使用
2. **需求驱动**：实际使用中发现superkernel场景下性能有优化空间
3. **设计清晰**：明确了"保持算子可见性"和"优化输入参数"可以同时进行
4. **风险可控**：优化只影响输入参数，不影响算子的可见性和流控制

## 11. 版本历史

| 版本 | 日期 | 作者 | 说明 |
|------|------|------|------|
| v1.0 | 2024 | TorchAir开发团队 | 初始版本，支持superkernel场景下的view优化 |

## 12. 参考文档

- [Cat操作优化功能SRS文档](./cat_optimization_srs.md)
- [TorchAir配置文档](../SECURITY_README.md)


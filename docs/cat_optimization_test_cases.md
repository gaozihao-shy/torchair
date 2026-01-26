# Cat优化功能测试用例文档

## 概述

本文档描述了Cat操作优化功能的系统测试用例（ST用例），用于验证优化pass的正确性和完整性。

## 测试用例列表

### 基础功能测试

#### 测试1：首轴拼接，同一流，支持.out变体的算子
**测试目标**：验证最基本的优化场景

**测试代码**：
```python
class Model(torch.nn.Module):
    def forward(self, x):
        output1 = x.exp()
        output2 = x.exp()
        result = torch.cat([output1, output2], dim=0)
        return result
```

**预期结果**：
- ✅ 优化成功执行
- ✅ 计算结果正确
- ✅ cat节点被优化掉，使用.out API直接写入预申请内存

**验证点**：
- 结果精度正确
- 图结构优化正确

---

#### 测试2：首轴拼接，多个输入（3个）
**测试目标**：验证多个输入的优化

**测试代码**：
```python
class Model(torch.nn.Module):
    def forward(self, x):
        output1 = x.exp()
        output2 = x.exp()
        output3 = x.exp()
        result = torch.cat([output1, output2, output3], dim=0)
        return result
```

**预期结果**：
- ✅ 优化成功执行
- ✅ 所有3个输入都被优化

---

### 不支持场景测试

#### 测试3：非首轴拼接，应该跳过优化
**测试目标**：验证非首轴拼接场景被正确跳过

**测试代码**：
```python
class Model(torch.nn.Module):
    def forward(self, x):
        output1 = x.exp()
        output2 = x.exp()
        result = torch.cat([output1, output2], dim=1)  # dim=1，非首轴
        return result
```

**预期结果**：
- ✅ 优化被跳过
- ✅ 计算结果正确（使用原始cat操作）
- ✅ cat节点保留在图中

---

#### 测试4：前序算子不支持.out变体，应该跳过优化
**测试目标**：验证不支持.out变体的算子场景被正确跳过

**测试代码**：
```python
class Model(torch.nn.Module):
    def forward(self, x):
        output1 = x.view(-1)  # view不支持.out变体
        output2 = x.view(-1)
        result = torch.cat([output1, output2], dim=0)
        return result
```

**预期结果**：
- ✅ 优化被跳过
- ✅ 计算结果正确

---

#### 测试5：只有一个输入，应该跳过优化
**测试目标**：验证单输入场景被正确跳过

**测试代码**：
```python
class Model(torch.nn.Module):
    def forward(self, x):
        output = x.exp()
        result = torch.cat([output], dim=0)  # 只有一个输入
        return result
```

**预期结果**：
- ✅ 优化被跳过（单输入不需要优化）

---

### 复杂场景测试

#### 测试6：不同的前序算子（exp和sin）
**测试目标**：验证不同算子混合场景

**测试代码**：
```python
class Model(torch.nn.Module):
    def forward(self, x):
        output1 = x.exp()   # exp算子
        output2 = x.sin()   # sin算子
        result = torch.cat([output1, output2], dim=0)
        return result
```

**预期结果**：
- ✅ 优化成功执行
- ✅ 两个不同的算子都使用.out API

---

#### 测试7：复杂shape的首轴拼接
**测试目标**：验证2D tensor的首轴拼接

**测试代码**：
```python
class Model(torch.nn.Module):
    def forward(self, x):
        output1 = x.exp()
        output2 = x.exp()
        result = torch.cat([output1, output2], dim=0)  # x shape: [3, 4]
        return result
```

**预期结果**：
- ✅ 优化成功执行
- ✅ 结果shape正确：[6, 4]

---

#### 测试8：cat优化与其他操作混合
**测试目标**：验证优化后图结构的正确性

**测试代码**：
```python
class Model(torch.nn.Module):
    def forward(self, x):
        output1 = x.exp()
        output2 = x.exp()
        result = torch.cat([output1, output2], dim=0)
        result = result * 2  # 后续操作
        return result
```

**预期结果**：
- ✅ 优化成功执行
- ✅ 后续操作正常工作

---

#### 测试9：嵌套的cat操作
**测试目标**：验证嵌套cat场景

**测试代码**：
```python
class Model(torch.nn.Module):
    def forward(self, x):
        output1 = x.exp()
        output2 = x.exp()
        cat1 = torch.cat([output1, output2], dim=0)
        
        output3 = x.exp()
        output4 = x.exp()
        cat2 = torch.cat([output3, output4], dim=0)
        
        result = torch.cat([cat1, cat2], dim=0)
        return result
```

**预期结果**：
- ✅ 内层cat优化成功
- ✅ 外层cat可能优化或保留（取决于条件）

---

### 直接Pass测试

#### 测试10：直接调用optimize_cat_with_out_tensor pass
**测试目标**：验证pass函数本身的正确性

**测试代码**：
```python
from functorch import make_fx
from torchair._acl_concrete_graph.graph_pass import optimize_cat_with_out_tensor

model = Model()
x = torch.randn(8, dtype=torch.float32)
traced = make_fx(model)(x)
optimized = optimize_cat_with_out_tensor(traced)
result = optimized(x)
```

**预期结果**：
- ✅ Pass函数执行成功
- ✅ 结果正确

---

#### 测试11：验证优化后的FX图结构
**测试目标**：验证图结构的正确性

**测试代码**：
```python
# 检查优化前后的图结构
cat_nodes_before = [n for n in traced.graph.nodes 
                   if n.target == torch.ops.aten.cat.default]
optimized = optimize_cat_with_out_tensor(traced)
cat_nodes_after = [n for n in optimized.graph.nodes 
                  if n.target == torch.ops.aten.cat.default]
```

**预期结果**：
- ✅ 优化前有cat节点
- ✅ 优化后cat节点被删除或替换
- ✅ 图结构正确

---

## 测试执行

### 运行所有测试
```bash
cd tests/st
python -m unittest torchair_cat_optimization_st
```

### 运行单个测试
```bash
cd tests/st
python -m unittest torchair_cat_optimization_st.CatOptimizationSt.test_cat_optimization_first_dim_same_stream
```

### 在CMake中集成
在 `tests/st/CMakeLists.txt` 中添加：
```cmake
COMMAND ${PYTHON_BIN_PATH} -m unittest torchair_cat_optimization_st
```

## 测试覆盖

### 功能覆盖
- ✅ 首轴拼接优化
- ✅ 多输入优化
- ✅ 不同算子混合
- ✅ 复杂shape处理
- ✅ 嵌套cat处理

### 边界情况覆盖
- ✅ 非首轴拼接跳过
- ✅ 不支持.out变体跳过
- ✅ 单输入跳过
- ✅ 图结构验证

### 待补充测试（未来）
- ⏳ 跨流+event场景（需要mock stream和event）
- ⏳ 不按序执行场景
- ⏳ 性能对比测试
- ⏳ 内存使用对比测试

## 注意事项

1. **测试环境**：需要NPU设备或stub环境
2. **精度验证**：使用 `torch.allclose` 进行浮点数比较
3. **图结构验证**：可以通过遍历FX图节点来验证优化效果
4. **日志输出**：测试过程中会输出详细的调试日志

## 预期测试结果

所有测试用例应该：
- ✅ 通过功能测试
- ✅ 结果精度正确
- ✅ 图结构优化正确
- ✅ 无异常抛出


# DeepseekV3

本sample主要是DeepseekV3模型在npu上的推理适配点介绍，使用transformers==4.40.0版本，基于DeepseekV3开源方法[modeling_deepseek.py](https://huggingface.co/deepseek-ai/DeepSeek-V3-Base/blob/main/modeling_deepseek.py)进行迁移。

---

# 1. Quick Start：执行样例

本sample的目录下提供了手动Tensor并行及DeepseekV3推理的执行样例参考

## 1.1. 环境准备
**基于搭建的conda环境，安装对应的transformers版本**

```shell
pip3 install transformers==4.40.0
```

**依赖MindSpeed提供的GMM算子，安装[MindSpeed](https://gitee.com/ascend/MindSpeed)**

```shell
git clone https://gitee.com/ascend/MindSpeed.git
pip install -e MindSpeed
```

**设置环境变量**

```shell
cann_path=/usr/local/Ascend 
source ${cann_path}/latest/bin/setenv.bash # 昇腾cann包安装目录   

export ASCEND_HOME_PATH=${cann_path}/latest
export HCCL_OP_EXPANSION_MODE=AIV # HCCL AIVector Core加速
```

## 1.2. 权重准备
**手动切分权重**

循环调用scripts/split_weight.py处理每个device对应的权重。其中WORLD_SIZE表示推理的卡数，path_to_deepseek_model_origin为原始完整权重路径，path_to_deepseek_model_tp为TP切分后的新权重落盘路径

```shell
export WORLD_SIZE=8

for((i=0; i<${WORLD_SIZE}; i++))
do
    export LOCAL_RANK=$i
    python scripts/split_weight.py --model-path "path_to_deepseek_model_origin" --output-path "path_to_deepseek_model_after_tp"
done
```
- 已提供权重切分脚本`split_weight.py`

## 1.3. DeepseekV3多卡推理

本sample的目录下提供了通过同时拉起多个进程的方式，实现了多卡推理。同时提供了推理脚本`infer.py`作为参考。

```shell
export WORLD_SIZE=8
export ENABLE_PROFILE=1
export PROFILING_PATH="profiling_path"
export HCCL_DETERMINISTIC=true

for((i=0; i<${WORLD_SIZE}; i++))
do
    export LOCAL_RANK=$i
    export RANK_ID=$i
    python3 infer.py \
                --model_name=${MODEL_NAME} --model_path=${MODEL_DIR} \
                --input_max_len=${INPUT_MAX_LEN} --max_new_tokens=${MAX_NEW_TOKENS} --batch_size=${BATCH_SIZE} \
                --tokenizer_mode=${TOKENIZER_MODE} --execute_mode=${EXE_MODE} \
                --profiling_path=${PROFILING_PATH} &
done
```

---

# 2. 目录结构

本sample目录结构与文件介绍如下：
- `engine`目录：涉及通用模型执行引擎`model_run.py`
  - `model_run.py`：模型执行引擎，包含模型初始化、模型加载、tokenizer初始化、模型推理等通用基类方法。
- `scripts`目录：涉及当前DeepseekV3模型执行涉及的相关脚本
  - `models`目录：涉及模型脚本
    - `configuration_deepseek.py`：DeepseekV3模型配置config
    - `modeling_deepseek.py`：DeepseekV3模型脚本
  - `runner_deepseek.py`：基于通用模型执行引擎进行继承，适配当前模型所需各项内容
  - `split_weight.py`：权重切分工具
  - `infer.py`：DeepSeekV3模型推理执行脚本

---

# 3. 模型迁移、适配与优化

[模型迁移指导](https://www.hiascend.com/document/detail/zh/Pytorch/60RC3/ptmoddevg/trainingmigrguide/PT_LMTMOG_0002.html)

## 3.1. 权重切分与手动Tensor并行

以DeepseekV3的开源尝试为样本，进行Tensor并行尝试。推理时我们需要对模型权重进行切分，使得内存占用小于device可用内存。当前sample以Tensor并行为例，对DeepseekV3的权重进行了手动切分。

手动Tensor并行主要涉及以下几步：

- 定义切分后的模型权重，涉及DeepseekV3Attention、DeepseekV3MLP两个类
- 切分模型权重，可参考scripts/split_weight.py中的split_w函数，将Attention层的q/k/v Weight在N轴上切分成TP份，将MOE层每个专家中的w1/w3 weight在N轴上切分TP份，w2在K轴进行切分
- Attention层和MOE层结尾处插入allreduce算子

## 3.2. 性能优化

**注**：在modeling_deepseek.py中，被修改的原函数都加了‘__’前缀，可用于对比修改后的函数变化。deepseek结构中的非MOE部分与Llama类似，通用优化点可参考[Llama](https://gitee.com/ascend/torchair/tree/master/npu_tuned_model/llm/llama)的改动，如固定kv cache大小、cos/sin优化、Add+RMSNorm融合、全量优化LM Head计算量。本sample重点展示其余改动点。

### 3.2.1. 算法优化

**DeepseekV2低秩压缩优化**
参考[DeepSeek-V2论文](https://arxiv.org/pdf/2405.04434)中提及的低秩压缩方法，本sample对`DeepseekV3Attention`类进行修改
- 将原始实现中的`kv_b_proj`拆分成`kv_b_proj_w_k`与`kv_b_proj_w_v`，权重切分方式参考`split_weight.py`
- 相关计算过程在`forward`方法中体现

### 3.2.2. 算子融合
**GMM使能&&Routing优化**

Hugging face原始的MOE实现比较朴素，for循环处理每个专家，单独计算expert_num个FFN，计算效率较低。

CANN提供了[GroupedMatmul](https://gitee.com/ascend/MindSpeed/blob/master/docs/ops/gmm.md)算子，可以同时计算多个专家，提高计算和搬运效率。为了使能GroupedMatmul算子，我们需修改Routing逻辑，构造对应输入。

- 整体上进行`DeepseekV3MoE`重构，原始实现体现在`__DeepseekV3MoE`类中
  - 路由专家计算过程，主要涉及`DeepSeekV3MLP`类，适配GroupedMatmul算子并修改为`DeepSeekV3MLPGMM`类
    - 路由专家的权重在`DeepSeekV3MLPGMM`中进行了专家合并，合并为了一个weight，体现在`split_weight.py`中。进行tensor并行切分时，同时对`DeepSeekV3MLPGMM`进行切分
  - 共享专家依旧沿用`DeepSeekV3MLP`类

- 专家路由基础流程参考[GMM使能&&Routing优化](https://gitee.com/ascend/torchair/blob/master/npu_tuned_model/llm/mixtral/README.md)实现，体现在`DeepseekV3MoE`类中的`moe_infer_normal`函数
- 同时，可通过使能CANN提供的torch_npu moe_routing相关算子进行优化，体现在`DeepseekV3MoE`类中的`moe_infer_fusion`函数。
  - 可通过设置`self.npu_routing_kernel=True`类使能，默认为True
  - 可通过使能[torch_npu.npu_moe_init_routing](https://www.hiascend.com/document/detail/zh/Pytorch/60RC3/apiref/apilist/ptaoplist_000780.html)替换基础流程中专家排布获取环节
  - 可通过使能[torch_npu.npu_moe_compute_expert_tokens](https://www.hiascend.com/document/detail/zh/Pytorch/60RC3/apiref/apilist/ptaoplist_000782.html)替换基础流程中专家获得token数计算环节
  - 可通过使能[torch_npu.npu_moe_finalize_routing](https://www.hiascend.com/document/detail/zh/Pytorch/60RC3/apiref/apilist/ptaoplist_000781.html)替换基础流程中专家计算完成后的重新排布环节，用于获得最终输出

**MoeGate亲和优化**
原始实现中，通过`torch.zeros_like`与`scatter`算子来进行`group_mask`获取：
```python
group_mask = torch.zeros_like(group_scores)  # [n, n_group]
group_mask.scatter_(1, group_idx, 1)  # [n, n_group]
```

在本sample中，通过`one_hot`与`sum`进行等价替换：
```python
def one_hot(tensor, num_classes):
    index = torch.arange(0, num_classes, dtype=tensor.dtype, device=tensor.device)
    return (
        tensor.view([*tensor.shape, 1]) == index.view([1] * tensor.ndim + [num_classes])
    ).to(torch.float32)

group_mask = one_hot(group_idx, self.n_group)  # [n, n_group]
group_mask = torch.sum(group_mask, dim=1)  # [n, n_group]
```

**MLP合并优化**
原始`DeepseekV3MLP`实现中，存在`gate_proj`、`up_proj`与`down_proj`三个matmul运算，可通过将`gate_proj`与`up_proj`进行合并整合计算，提升整体计算效率。
- 整体上进行`DeepseekV3MLP`重构，原始实现体现在`__DeepseekV3MLP`类中
- 权重切分过程中，需要额外对`gate_proj`与`up_proj`的权重进行合并，体现在`split_weight.py`中

### 3.2.3. 图模式适配

在图模式适配过程中，需要**注意**：

 - 需先保证模型在npu上的eager模式功能正常和精度正确，然后再进行图模式的迁移和适配。

考虑到LLM prefill阶段，query的seq length经常是变化的；decode阶段，seq length通常是固定的。本sample通过提前引入输入padding，将输入padding到预设长度，同时以静态图的方式执行Prefill & Decode。

CompilerConfig配置参考[torchair资料](https://www.hiascend.com/document/detail/zh/Pytorch/60RC2/modthirdparty/torchairuseguide/torchair_0021.html)

- torchair提供了NPU的图构造/图编译/图执行能力。相关能力全部集成到NPU图的后端，在使用torch.compile接口时，指定NPU图后端来使能。同时提供了开关和config控制图的编译和执行流程。
- 在使用NPU图后端的时候，torchair提供了静态图和动态图两种图执行的能力。根据dynamic参数决定是否走动态图。

### 3.2.4. HCCL使能AIV

利用Device的AI Vector Core计算单元来加速AllReduce，可参考[HCCL_OP_EXPANSION_MODE环境变量](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/80RC2alpha003/apiref/envref/envref_07_0088.html)

```shell
export HCCL_OP_EXPANSION_MODE=AIV
```
---

# 4. 附录：环境变量说明


<table>
  <tr><th>类别归属</th><th>环境变量</th><th>说明</th></tr>

  <tr><td rowspan="4">环境配置项</td></tr>
  <tr><td><code>WORLD_SIZE</code></td><td>多卡执行时，用于声明可使用的卡数</td></tr>
  <tr><td><code>LOCAL_RANK</code></td><td>每个进程在整体通信域中感知到的rank_id</td></tr>
  <tr><td><code>RANK_ID</code></td><td>每个进程在整体通信域中感知到的rank_id</td></tr>

  <tr><td rowspan="7">模型基础配置项</td></tr>
  <tr><td><code>MODEL_NAME</code></td><td>模型名</td></tr>
  <tr><td><code>MODEL_DIR</code></td><td>权重路径，必须配置到模型权重所在文件夹</td></tr>
  <tr><td><code>INPUT_MAX_LEN</code></td><td>本sample默认将输入padding到固定长度进行执行</td></tr>
  <tr><td><code>MAX_NEW_TOKENS</code></td><td>用于配置最多decode生成字符个数</td></tr>
  <tr><td><code>BATCH_SIZE</code></td><td>默认执行prefill-1batch, decode-nBatch模式。可通过设置该环境变量，使能decode多batch推理，默认为1</td></tr>
  <tr><td><code>TOKENIZER_MODE</code></td><td>可使用不同的tokenizer，用于生成不同的prompt进行推理。支持default与chat两种，默认为default</td></tr>

  <tr><td rowspan="2">执行模式配置</td></tr>
  <tr><td><code>EXE_MODE</code></td><td>用于区分图模式与单算子模式。eager表示单算子模式，dynamo表示图模式。默认为单算子模式</td></tr>

  <tr><td rowspan="5">调测配置项</td></tr>
  <tr><td><code>ENABLE_PROFILE</code></td><td>是否执行Profiling用于性能分析，默认不开启</td></tr>
  <tr><td><code>PROFILING_PATH</code></td><td>用于指定Profiling数据生成路径</td></tr>
  <tr><td><code>HCCL_DETERMINISTIC</code></td><td>可设置该环境变量为true，用于使能多卡间的确定性计算。默认为false</td></tr>
  <tr><td><code>HCCL_OP_EXPANSION_MODE</code></td><td>利用Device的AI Vector Core计算单元来加速AllReduce。与确定性计算HCCL_DETERMINISTIC互斥</td></tr>
</table>
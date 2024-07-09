```bash
# python==3.8  torch==2.1.0  torchvision==0.16.0  torch_npu==2.1.0

export PYTHONPATH=$PYTHONPATH:/path/to/your/torchair/npu_tuned_model/mm/qwen-vl
cann_path=/usr/local/Ascend # 昇腾cann包安装目录
source ${cann_path}/latest/bin/setenv.bash
export ASCEND_HOME_PATH=${cann_path}/latest

#图模式
python3 -u benchmark_qwen_vl.py --model_path=xxx/Qwen-VL
#单算子模式
python3 -u benchmark_qwen_vl.py --model_path=xxx/Qwen-VL --execute_mode=eager
```
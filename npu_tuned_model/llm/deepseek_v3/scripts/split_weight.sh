export WORLD_SIZE=8
export IS_SPLIT_WEIGHT=1

# mix混合并行模式配置tp切分份数
export ATTN_TP_SIZE=4

# 使能EP切分
export ENABLE_EP=1
export EP_SIZE=${WORLD_SIZE}
export ENABLE_MIX=1

model_path_origin=$1
model_path_tp=$2

python3 split_weight.py \
    --model-path ${model_path_origin} \
    --output-path ${model_path_tp} \
    --world-size ${WORLD_SIZE} \
    --ep-size ${EP_SIZE}
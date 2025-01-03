export WORLD_SIZE=8
export ATTN_TP_SIZE=8
export IS_SPLIT_WEIGHT=1

model_path_origin=$1
model_path_tp=$2
world_size=${WORLD_SIZE}

python3 split_weight.py \
    --model-path ${model_path_origin} \
    --output-path ${model_path_tp} \
    --world-size ${world_size} \
    --ep-size ${world_size}
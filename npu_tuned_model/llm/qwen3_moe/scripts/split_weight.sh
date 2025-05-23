cann_path=/usr/local/Ascend/latest
source $cann_path/bin/setenv.bash
export ASCEND_HOME_PATH=$cann_path

export WORLD_SIZE=16
export LAYER_NUM=94

path_model_origin=$1
path_model_after_tp=$2

python split_weight.py --model-path ${path_model_origin} --output-path ${path_model_after_tp} --world-size ${WORLD_SIZE}
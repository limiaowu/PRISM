#!/bin/bash
# =============================================================================
# train.sh — PRISM 训练启动脚本 (config-driven).
#
# 所有模型 / LoRA / 数据 / 训练超参在 yaml 里, bash 只管:
#   - 哪些 GPU 用 (CUDA_VISIBLE_DEVICES)
#   - 用哪份 config (CONFIG)
#   - 实验名 (RUN_NAME, 可选)
#   - 是否从 ckpt 续训 (PRETRAINED_CKPT, 可选)
#
# 用法:
#   # 默认 (0.8B baseline)
#   CUDA_VISIBLE_DEVICES=0,1,2,3 bash train.sh
#
#   # 切模型尺寸
#   CONFIG=configs/qwen_2B.yaml bash train.sh
#   CONFIG=configs/qwen_9B.yaml bash train.sh
#
#   # 自定义实验名 + 续训
#   RUN_NAME=baseline_v2 PRETRAINED_CKPT=outputs/baseline_v1/best_model/PRISM.pt bash train.sh
# =============================================================================

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-"0,5,6,7"}
CONFIG=${CONFIG:-configs/qwen_9B.yaml}                          # 模型 + LoRA
TRAINING=${TRAINING:-configs/training.yaml}                     # data + 训练超参 + loss
DATASETS_CONFIG=${DATASETS_CONFIG:-configs/datasets.yaml}
BASE_OUTPUT_DIR=${BASE_OUTPUT_DIR:-./outputs}
RUN_NAME=${RUN_NAME:-9B-ViT_hook_1}
PRETRAINED_CKPT=${PRETRAINED_CKPT:-}

# RUN_NAME 留空时按 "{config 文件名}_{时间戳}" 自动生成 (跟 train.py 默认一致),
# 这样 bash 一侧也能提前知道 run dir, 让 launch log 落到 run 目录下面.
if [ -z "$RUN_NAME" ]; then
    CONFIG_STEM=$(basename "$CONFIG" .yaml)
    RUN_NAME="${CONFIG_STEM}_$(date +%Y%m%d_%H%M%S)"
fi
OUTPUT_DIR="$BASE_OUTPUT_DIR/$RUN_NAME"

NUM_GPUS=$(echo $CUDA_VISIBLE_DEVICES | tr ',' '\n' | wc -l)
echo "GPUs            : $CUDA_VISIBLE_DEVICES  (${NUM_GPUS} cards)"
echo "Model config    : $CONFIG"
echo "Training config : $TRAINING"
echo "Datasets config : $DATASETS_CONFIG"
[ -n "$RUN_NAME" ]        && echo "Run name        : $RUN_NAME"
[ -n "$PRETRAINED_CKPT" ] && echo "Pretrained ckpt : $PRETRAINED_CKPT"

OPTIONAL=""
[ -n "$RUN_NAME" ]        && OPTIONAL="$OPTIONAL --run_name $RUN_NAME"
[ -n "$PRETRAINED_CKPT" ] && OPTIONAL="$OPTIONAL --pretrained_ckpt $PRETRAINED_CKPT"

mkdir -p "$OUTPUT_DIR/logs"
LOG_FILE="$OUTPUT_DIR/logs/train_$(date +%Y%m%d_%H%M%S).log"

# 不用 --include, 让 CUDA_VISIBLE_DEVICES env var 单独生效, 避免 deepspeed 警告.
deepspeed --master_port 29500 train.py \
    --config "$CONFIG" \
    --training "$TRAINING" \
    --datasets_config "$DATASETS_CONFIG" \
    --base_output_dir "$BASE_OUTPUT_DIR" \
    $OPTIONAL \
    2>&1 | tee "$LOG_FILE"

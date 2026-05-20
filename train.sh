#!/bin/bash
# =============================================================================
# train.sh — 多卡训练启动脚本（baseline: clean single-tower）
#
# 用法:
#   # 从头训练（默认）
#   CUDA_VISIBLE_DEVICES=0,1,2,3 bash train.sh
#
#   # 从已有权重继续微调
#   PRETRAINED_CKPT=/path/to/qseg_weights.pt bash train.sh
#
#   # 混合数据集训练
#   TRAIN_DATASETS="refcoco reasoning_seg" bash train.sh
# =============================================================================

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-"3,5,6,7"}
NUM_GPUS=$(echo $CUDA_VISIBLE_DEVICES | tr ',' '\n' | wc -l)
echo "Using GPUs: $CUDA_VISIBLE_DEVICES  (${NUM_GPUS} cards)"

# ── 路径 ──────────────────────────────────────────────────────────────────────
QWEN_PATH="/chenmei/Models/Qwen/Qwen3.5-2B"
REFCOCO_ROOT="/chenmei/Datasets/refcoco"
COCO_IMAGES="/chenmei/Datasets/coco/train2014"
REASONING_SEG_ROOT="ReasoningSeg"
BASE_OUTPUT_DIR="./outputs"
RUN_NAME="baseline_2B"

# ── 预训练权重（留空则从头训练） ──────────────────────────────────────────────
PRETRAINED_CKPT=""

OUTPUT_DIR="${BASE_OUTPUT_DIR}/${RUN_NAME}"
mkdir -p "$OUTPUT_DIR"

# ── 数据集 ────────────────────────────────────────────────────────────────────
# 可选: refcoco / reasoning_seg / "refcoco reasoning_seg"（混合）
TRAIN_DATASETS="${TRAIN_DATASETS:-refcoco}"

# RefCOCO 子集（TRAIN_DATASETS 含 refcoco 时生效）
REFCOCO_NAMES="refcoco refcoco+ refcocog"
REFCOCO_WEIGHT=1.0
REASONING_WEIGHT=5.0

# 验证集（仅 primary 用于 in-training eval）
VAL_DATASET="refcoco"
VAL_REFCOCO_NAME="refcoco"
VAL_SPLIT="val"

# ── 数据分辨率 ────────────────────────────────────────────────────────────────
IMAGE_SIZE=1024
MASK_SIZE=1024

# ── 模型结构 ──────────────────────────────────────────────────────────────────
#HOOK_LAYERS=(1 3 6 8 11)
HOOK_LAYERS=(1 3 6 13 20) # Qwen3.5-2B 视觉ViT共有24层
NUM_QUERIES=32
NUM_DECODER_LAYERS=2

# ── Qwen3-VL-Seg decoder 参数 ─────────────────────────────────────────────────
CNN_STEM_CHANNELS=32
RAW_IMAGE_SIZE=512
AUX_LOSS_WEIGHT=0.4
# 关闭 iterative refine (Eq.16-18) 时设为 "--no_iterative_refine"
ITER_REFINE_FLAG=""

# ── LoRA ──────────────────────────────────────────────────────────────────────
LORA_R=64
LORA_ALPHA=128
LORA_DROPOUT=0.05
# 覆盖全 32 层 LLM: full_attention (q/k/v/o_proj) + GatedDeltaNet (in_proj_qkv/out_proj)
LORA_TARGET_MODULES="q_proj k_proj v_proj o_proj in_proj_qkv out_proj"

# ── 损失 ──────────────────────────────────────────────────────────────────────
MASK_LOSS_WEIGHT=1.5

# ── 训练超参 ──────────────────────────────────────────────────────────────────
NUM_EPOCHS=5
BATCH_SIZE=16
GRAD_ACCUM=1
LR=1e-4
WARMUP_STEPS=500
WEIGHT_DECAY=0.0
MAX_GRAD_NORM=1.0
SAVE_STEPS=500
LOGGING_STEPS=10

# ── 验证 ──────────────────────────────────────────────────────────────────────
# EVAL_STEPS=0 → 仅 epoch 末评估；> 0 → 每 N 步评估一次（全量 val，慢）
EVAL_STEPS=500
EVAL_BATCH_SIZE=16

# ── 打印配置 ──────────────────────────────────────────────────────────────────
echo "Run name        : $RUN_NAME"
echo "Train datasets  : $TRAIN_DATASETS"
echo "Val dataset     : $VAL_DATASET / $VAL_REFCOCO_NAME / $VAL_SPLIT"
if [ -n "$PRETRAINED_CKPT" ]; then
    echo "Pretrained ckpt : $PRETRAINED_CKPT"
else
    echo "Pretrained ckpt : (none, training from scratch)"
fi

# ── 可选参数 ──────────────────────────────────────────────────────────────────
OPTIONAL_ARGS=""
if [ -n "$PRETRAINED_CKPT" ]; then
    OPTIONAL_ARGS="$OPTIONAL_ARGS --pretrained_ckpt $PRETRAINED_CKPT"
fi
if echo "$TRAIN_DATASETS" | grep -q "reasoning_seg"; then
    OPTIONAL_ARGS="$OPTIONAL_ARGS --reasoning_seg_root $REASONING_SEG_ROOT"
fi
if [ "$VAL_DATASET" = "reasoning_seg" ]; then
    OPTIONAL_ARGS="$OPTIONAL_ARGS --reasoning_seg_root $REASONING_SEG_ROOT"
fi

# ── 启动 ──────────────────────────────────────────────────────────────────────
deepspeed --master_port 29500 \
    --include "localhost:${CUDA_VISIBLE_DEVICES}" \
    train.py \
    --qwen_model_path     $QWEN_PATH \
    --refcoco_root        $REFCOCO_ROOT \
    --coco_image_root     $COCO_IMAGES \
    --base_output_dir     $BASE_OUTPUT_DIR \
    --run_name            $RUN_NAME \
    --train_datasets      $TRAIN_DATASETS \
    --refcoco_names       $REFCOCO_NAMES \
    --refcoco_weight      $REFCOCO_WEIGHT \
    --reasoning_weight    $REASONING_WEIGHT \
    --val_dataset         $VAL_DATASET \
    --val_refcoco_name    $VAL_REFCOCO_NAME \
    --val_split           $VAL_SPLIT \
    --image_size          $IMAGE_SIZE \
    --mask_size           $MASK_SIZE \
    --hook_layers         "${HOOK_LAYERS[@]}" \
    --num_queries         $NUM_QUERIES \
    --num_decoder_layers  $NUM_DECODER_LAYERS \
    --lora_r              $LORA_R \
    --lora_alpha          $LORA_ALPHA \
    --lora_dropout        $LORA_DROPOUT \
    --lora_target_modules $LORA_TARGET_MODULES \
    --mask_loss_weight    $MASK_LOSS_WEIGHT \
    --num_epochs          $NUM_EPOCHS \
    --batch_size          $BATCH_SIZE \
    --grad_accum          $GRAD_ACCUM \
    --lr                  $LR \
    --warmup_steps        $WARMUP_STEPS \
    --weight_decay        $WEIGHT_DECAY \
    --max_grad_norm       $MAX_GRAD_NORM \
    --save_steps          $SAVE_STEPS \
    --logging_steps       $LOGGING_STEPS \
    --eval_steps          $EVAL_STEPS \
    --eval_batch_size     $EVAL_BATCH_SIZE \
    --cnn_stem_channels   $CNN_STEM_CHANNELS \
    --raw_image_size      $RAW_IMAGE_SIZE \
    --aux_loss_weight     $AUX_LOSS_WEIGHT \
    $ITER_REFINE_FLAG \
    --deepspeed           ds_config.json \
    $OPTIONAL_ARGS \
    2>&1 | tee "$OUTPUT_DIR/train_$(date +%Y%m%d_%H%M%S).log"

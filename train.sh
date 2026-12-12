#!/usr/bin/env bash
set -euo pipefail

size=${SIZE:-4B}
recipe=configs/training.yaml
if [[ "$size" == "9B" ]]; then
    recipe=configs/training_9B.yaml
fi

torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-4}" train.py \
    --config "configs/prism_${size}.yaml" \
    --training "${TRAINING:-$recipe}" \
    --datasets_config "${DATASETS_CONFIG:-configs/datasets.yaml}" \
    --run_name "${RUN_NAME:-prism-$size}" "$@"

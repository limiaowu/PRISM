# PRISM

**PRISM: Referent-Adaptive Semantic Routing and Prior-Guided Detail Recovery for Referring and Reasoning Segmentation** · AAAI 2027

PRISM segments the region described by a phrase or a reasoning question. It uses Qwen3.5 as the multimodal backbone and a lightweight CNN for local detail, without a separate pretrained segmentation model.

## Method

- **Referent queries.** During training, the assistant predicts a normalized box and a `[SEG]` token. Two transformer blocks aggregate response hidden states into 32 learned queries. At inference the box comes from the generated answer, not from ground truth.
- **Referent-Adaptive Semantic Routing (RASR).** [The router](model/vision_router.py) scores five ViT depths for each referent, constructs a semantic prior and injects a gated residual into projected post-merger memory.
- **Prior-Guided Detail Pyramid (PGDP).** [The decoder](model/decoder.py) combines semantic memory, CNN detail, the semantic prior and a soft box map at strides 8, 4 and 2. The mask query modulates each scale. The first mask pools target features for a second prediction.

## Setup

Use a Linux CUDA environment with BF16 support. Install the PyTorch build matching your CUDA runtime first. The versions in [requirements.txt](requirements.txt) are reference versions, not a cross-platform lock file.

```bash
git clone https://github.com/limiaowu/PRISM.git
cd PRISM
python -m pip install torch==2.6.0 torchvision==0.21.0
python -m pip install -r requirements.txt
python -m pip install flash-attn causal-conv1d --no-build-isolation
```

Run commands from the repository root. Model YAML files use Qwen model IDs. For local backbones, change `model.qwen_model_path` in the corresponding YAML. This source distribution does not include datasets, base weights or trained PRISM checkpoints.

## Data

Set the paths in [configs/datasets.yaml](configs/datasets.yaml). The expected layout is:

```text
datasets/
  coco/train2014/                  COCO_train2014_*.jpg
  refcoco/refcoco/                 refs(unc).p, instances.json
  refcoco/refcoco+/                refs(unc).p, instances.json
  refcoco/refcocog/                refs(umd).p, instances.json
  ReasoningSeg/{train,val,test}/   paired <id>.jpg and <id>.json
```

Use trusted annotation sources: the REFER files are Python pickles. The loaders decode masks online. ReasonSeg uses a single union mask per query, even when the target is disconnected. No offline mask conversion is required.

The training mixture pools the three referring segmentation training splits and repeats ReasonSeg train 100 times. The official splits can share images and annotations across datasets. This is not a cross-dataset deduplicated protocol. Only RefCOCO validation cIoU selects the best checkpoint.

## Training

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 SIZE=4B RUN_NAME=prism-4B bash train.sh
```

| SIZE | ViT block indices (zero-based) | Batch per GPU | Accumulation | Recipe |
| --- | --- | ---: | ---: | --- |
| 0.8B | 1, 3, 6, 9, 11 | 16 | 1 | [training.yaml](configs/training.yaml) |
| 2B | 1, 3, 6, 13, 20 | 16 | 1 | [training.yaml](configs/training.yaml) |
| 4B | 1, 3, 6, 13, 20 | 16 | 1 | [training.yaml](configs/training.yaml) |
| 9B | 1, 3, 6, 13, 20 | 8 | 2 | [training_9B.yaml](configs/training_9B.yaml) |

The paper schedule uses five epochs, four GPUs, an effective batch of 64, 500 warmup steps and linear decay. Set `NPROC_PER_NODE` to the number of visible GPUs when using fewer than four. Adjust batch size and accumulation in the training YAML; `TRAINING` and `DATASETS_CONFIG` override the default paths. Reuse the same run name and settings to resume from the latest Trainer checkpoint. Choose a new name for a new experiment.

Language LoRA uses rank 64 and a learning rate of 1e-4. Vision LoRA uses rank 16 and a learning rate of 1e-5. The 0.8B variant uses shallower hooks because its vision encoder has only 12 blocks.

## Inference

Pass the **run directory**, not a standalone weight file. It must contain `configs/model.yaml`, `configs/training.yaml`, the saved `processor/` with the trained token mapping, and `best_model/PRISM.pt`. If you move a run, update any local backbone path in the saved model YAML.

```bash
CUDA_VISIBLE_DEVICES=0 python infer.py --ckpt outputs/prism-4B \
    --image example.jpg --query "Please segment the person on the left." \
    --output outputs/example
```

The command writes a binary `mask.png` and an `overlay.png` at the original display resolution. The printed IoU is the model's estimate, not a ground-truth score.

## Benchmark evaluation

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py --ckpt outputs/prism-4B \
    --datasets refcoco --splits val --batch_size 4

CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 evaluate.py \
    --ckpt outputs/prism-4B --datasets_config configs/datasets.yaml
```

Without overrides, evaluation reads the saved `configs/datasets.yaml` from the run. Results go to `eval/latest.json` and a timestamped JSON in the run directory. cIoU aggregates intersection and union over pixels; gIoU averages per-sample IoU. Distributed evaluation does not repeat tail samples. Prompt templates are sampled, so repeated evaluations may differ.

## Acknowledgments

PRISM builds on Qwen3.5, Transformers, PEFT and DeepSpeed. The box-guided design and context-query aggregation draw on Qwen3-VL-Seg and LENS, respectively. We use the REFER annotations and LISA's ReasonSeg data. Please follow the terms of the respective models and datasets.

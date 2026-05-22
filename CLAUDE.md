# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

本文件为 Claude Code 提供本仓库的工作指引。**代码为事实唯一来源**——如果本文档与代码冲突，以代码为准。

## 运行环境

Claude Code 运行在用户的本地 Windows 机器上，**这里不是训练 / 评估的运行环境**。所有训练 / 多卡评估 / 推理（含 `train.sh`、`deepspeed`、`torchrun`、`python train.py / evaluate.py / infer.py`）实际都在 Linux GPU 服务器上跑，**Claude 不要直接执行这些命令**——给出命令，由用户在服务器上代为执行。仅可在本地执行的：纯静态分析（读代码 / grep / 编辑文件）、轻量 lint / yaml-syntax 校验、`git` 操作。

仓库无单元测试套件——「跑测试」=「在服务器上跑一次 `evaluate.py` 看 cIoU/gIoU」。

## 项目背景

**PRISM** (Perception-Reasoning Instructed Segmentation Model) —— 单塔指代 / 推理分割系统。

设计目标：用 Qwen3.5 多模态大模型直接驱动一个轻量 (~17M 参数) 自研 mask decoder，避免 LISA / GSVA 等 LLM+SAM 双塔方案的推理成本。**SAM-free**，单塔可端到端导出 / 部署。

（注意：Qwen3.5 为 2026-02-16 发布的新一代通义模型，VL 版本和语言版本统一，不再带 VL 后缀。）

实现路线对齐 Qwen3-VL-Seg 论文 (arXiv 2605.07141)。9B baseline RefCOCO val cIoU ≈ **0.83**。

`references/` 下是参考资料（论文 HTML、Qwen3.5 transformers 源码、历史训练记录 `PRISM.md`），仅供阅读理解，**不是项目代码**。

## 配置驱动 (config-driven)

仓库已重构为 **yaml-driven** 模式，配置按职责拆三份：

- **`configs/qwen_*.yaml`** —— 模型结构 + LoRA。按 backbone 尺寸一份（0.8B / 2B / 9B）
- **`configs/training.yaml`** —— data 预处理 + loss + 训练超参 + deepspeed 引用。跟 backbone 解耦，多个模型可共用一份训练配方。**不再包含任何数据集相关字段**
- **`configs/datasets.yaml`** —— 数据集自描述：每个数据集一个 block，含 `class` + 路径 + `train/oversamling/val/eval` 角色字段（空 list = 该角色不启用此数据集）
- **`configs/ds_config.json`** —— DeepSpeed 配置

**CLI / bash 参数** 仅保留实验级临时 override：`--config` / `--training` / `--datasets_config` / `--run_name` / `--pretrained_ckpt` / `--base_output_dir`，以及 evaluate / infer 的 per-run 选项。

实验启动时 `train.py` 把**三份 yaml**都拷到 output_dir（`config.yaml` / `training.yaml` / `datasets.yaml`），方便回溯改了哪些参数；evaluate / infer 通过 `--ckpt` 路径**自动定位**这些拷贝。

## 常用命令

### 训练（服务器执行）
```bash
# 默认 (configs/qwen_2B.yaml)
CUDA_VISIBLE_DEVICES=0,1,2,3 bash train.sh

# 切模型尺寸 / 切 config
CONFIG=configs/qwen_0.8B.yaml bash train.sh
CONFIG=configs/qwen_9B.yaml   bash train.sh

# 自定义实验名 + 续训
RUN_NAME=baseline_v2 PRETRAINED_CKPT=outputs/baseline_v1/best_model/PRISM.pt bash train.sh
```
所有日志和 ckpt 写到 `${BASE_OUTPUT_DIR}/${RUN_NAME}/`：
- `configs/{model,training,datasets}.yaml` —— 启动时拷贝过来的三份配置（**可读性高于看 bash 参数**）
- `best_model/PRISM.pt` —— cIoU 最优权重
- `metrics/{train,val}_metrics.csv` + `metrics/val_ciou.png`（训练结束自动出图）
- `eval/eval_<ts>.json` + `eval/latest.json` —— evaluate.py 落盘的结果
- `checkpoint-XXXX/` —— HF Trainer 自动 ckpt
- `processor/`、`runs/` —— HF 默认产物（tokenizer + tensorboard）
- `logs/train_<ts>.log` —— 本次启动的完整 stdout/stderr（train.sh 通过 tee 写入）

`RUN_NAME` 留空时 `train.sh` 按 `{config 文件名}_{时间戳}` 自动生成，确保 log 一定能落到 run 目录下，而不是 outputs/ 根。

模型 config 文件名为 `model.yaml`（不是 `config.yaml`）—— 因为三份都是 config，模型那份用语义化名字更明确。`find_config_from_ckpt` 同时识别 `model.yaml`（新）和 `config.yaml`（兜底旧 run），不破坏老 ckpt 加载。

### 离线评估（服务器执行）
```bash
# 单卡
python evaluate.py --ckpt outputs/<run>/best_model/PRISM.pt

# 多卡（更快）
torchrun --nproc_per_node 4 evaluate.py --ckpt outputs/<run>/best_model/PRISM.pt \
    --datasets refcoco refcoco+ refcocog reasoning_seg
```
模型结构从 `<run>/config.yaml` 自动读，无需手动重复传 hook_layers / LoRA 参数。每次跑会生成 `<run>/eval/eval_<时间戳>.json` 保留历史，同时刷新 `eval/latest.json` 软引用最新结果。

### 推理（服务器执行）
```bash
# 交互模式 (默认): 循环 prompt 输入 (图像路径, 查询)
python infer.py --ckpt outputs/<run>/best_model/PRISM.pt

# 抽样模式: 从 RefCOCO val 随机抽 N 个跑, 同时输出 GT overlay 和 true_iou
python infer.py --ckpt outputs/<run>/best_model/PRISM.pt \
    --mode sample --dataset refcoco --split val --num_samples 10 --seed 42
```

## 架构概览

### 数据流（`model/prism.py: PRISMModel`）

```
图像 ─┬─ Qwen3.5 ViT (hook 多层 {F_vis^l})  ─→ SpatialFeatureInjector ─→ F_fuse (B,256,64,64)
      │                                                                   │
      └─ Qwen3.5 visual.merger (hook 输出 T_mm)  ─→ tmm_proj ──────────────┤
                                                                          ↓
                                              F_mem_input = F_fuse + T_mm' (+ P_mem 在 decoder 内)
                                                                          │
原图 ─→ CNNStem ─→ F_cnn ────────────────────────────────────────────────┐│
                                          ↑                              ││
                       SoftSpatialGate(bbox)                              ││
                                                                          ▼▼
文本 ─→ Qwen3.5 LLM (LoRA) ─→ assistant hidden ─→ ContextQueryExtractor ─→ t_seg
                                                                          │
                                              BoxQueryFusion(bbox, …)     │ (Eq.9)
                                                                          ↓
                                                                Q_seg^(0) → Transformer
                                                                          ↓
                                                                Query Refinement (Eq.15-18)
                                                                          ↓
                                                              mask_logits (256×256) + IoU
```

bbox 训练时从 GT mask 算（teacher-forced）；推理时由 LM 自回归生成 `{"bbox_2d": [...]}\n[SEG]`，正则提取归一化坐标，失败退化为全图 [0,0,1,1]（soft gate 退化为全 1）。

### 各子模块职责

| 模块 | 文件 | 职责 |
|---|---|---|
| `PRISMModel` | `model/prism.py` | 主模型，整合所有子模块，定义 `forward()` / `generate_with_mask()` / `save_trainable()` / `load_trainable()` |
| `Qwen35VisionFeatureExtractor` | `model/vision_neck.py` | hook ViT 多层 block 中间特征（pre-merger），喂给 `SpatialFeatureInjector` |
| `TmmExtractor` | `model/vision_neck.py` | hook `visual.merger` 的输出张量（post-merger 视觉 token，LLM 见到的那份），即论文 T_mm |
| `SpatialFeatureInjector` | `model/spatial_injector.py` | 论文 §3.2.1 Eq.2-4：L-1 个底层走 Conv1×1 + DWConv 空间偏置分支，顶层只走 Conv1×1，concat 后 φ_fuse → F_fuse；**末尾统一对齐到 (64,64)** |
| `ContextQueryExtractor` | `model/context_query.py` | LENS 风格，2 层 TransformerDecoder，把 LLM 所有 assistant hidden states 聚合到 M 个可学习 query (默认 M=32)，即论文 T_seg 通路 |
| `CNNStem` | `model/cnn_stem.py` | 论文 §3.2.3 Eq.11：2 层 stride-2 Conv 提原图浅层细节，输出步长 4 |
| `BoxGuidedMaskDecoder` | `model/decoder.py` | 论文 §3.2.2-3.2.4：box prior 注入 query → Two-way attn decoder → PixelShuffle 上采样 → soft gate + pixel fusion → 2-pass iterative refine → mask + IoU |
| `box_prior.{BoxFourierEncoder, BoxQueryFusion, SoftSpatialGate}` | `model/box_prior.py` | 论文 §3.2.2 Eq.7-9, §3.2.3 Eq.12 |
| `seg_loss` | `model/loss.py` | BCE + Dice + 0.5 × Focal |
| `PRISMTrainer` | `model/trainer.py` | 自定义 HF Trainer：覆盖 `evaluate()` 走 `generate_with_mask`，写 CSV 指标，保存 best ckpt。放 `model/` 是因为它跟 `PRISMModel.forward()` 输入签名紧耦合 |
| `is_main` | `utils/dist.py` | 单一来源的 rank-0 判断（用 `dist.get_rank()` 全局 rank，多节点也对） |
| `load_yaml / find_*_from_ckpt / str2bool / copy_configs_to_output` | `utils/config.py` | yaml 加载 + 从 ckpt 路径反查三份 config + 实验启动时拷贝 |
| `MetricsLogger` | `utils/metrics_logger.py` | rank-0 追加写 CSV 到 `output_dir/metrics/` |
| `run_eval` | `utils/eval_core.py` | 训练时 in-training eval 和离线 evaluate.py 共用的评估核心 |
| `plot_val_ciou` | `utils/plot_metrics.py` | 单 run val_ciou 折线图。训练结束自动调用 / 也可 `python -m utils.plot_metrics <metrics_dir>` 独立运行 |
| `plot_compare` | `utils/plot_compare.py` | 多 run val_ciou 对比图。`python -m utils.plot_compare outputs/baseline_0.8B outputs/baseline_2B outputs/baseline_9B --labels 0.8B 2B 9B`。每条线 best 点高亮，best 数值进图例（多线下 best 数字标在点旁极易互挤，故不画） |

### 训练目标

```python
total_loss = lm_loss + mask_loss_weight × mask_loss
mask_loss  = seg_loss(M^(2), gt) + aux_loss_weight × seg_loss(M^(1), gt) + 0.1 × iou_mse_loss
```

- `mask_loss_weight = 1.5`（yaml 默认）
- `aux_loss_weight = 0.4`：第一遍 mask M^(1) 的辅助监督（论文 Eq.15）
- IoU head 监督权重固定 0.1

**Loss 在 decoder 原生分辨率 (256×256, fp32) 上算**。GT mask 用 nearest 缩到 256×256。不要在 upsample 后的 1024×1024 上算——bilinear upsample 不增加信息，反而让小目标 Dice 极度不稳定，且 bf16 求 1M 像素和精度退化严重。

### 多尺寸 backbone 兼容

| 项 | 9B | 4B        | 2B       | 0.8B |
|---|---|-----------|----------|---|
| ViT blocks | 27 (0-26) | 24(0-23)  | 24(0-23) | 12 (0-11) |
| ViT hidden | 1152 | 1024      | 1024     | 768      |
| LLM hidden | 4096 | 2560      | 2048     | 1024  |
| `tie_word_embeddings` | False | True | True     | True     |

`PRISMModel` 内三个动态推断方法：
- `_infer_vit_hidden()` —— 读 `config.vision_config.hidden_size` 决定 `SpatialFeatureInjector(in_dim=...)`
- `_infer_llm_hidden()` —— 读 `config.text_config.hidden_size` 决定 `tmm_proj` / `ContextQueryExtractor` 维度
- `_is_word_embeddings_tied()` —— 读 `config.tie_word_embeddings`：tied 时 `trainable_token_indices` **只 wrap `embed_tokens`**（lm_head 共享权重会跟着更新）；否则两者都 wrap。否则 PEFT 的 `TrainableTokensLayer` 会在 0.8B 抛 `unknown layer type`

只有 `hook_layers` 是手写在 yaml 里的（按 backbone ViT 总层数选）：
- 9B (27 层): `[1, 3, 6, 13, 20]`
- 4B (24 层): `[1, 3, 6, 13, 20]`
- 2B (24 层): `[1, 3, 6, 13, 20]`
- 0.8B (12 层): `[1, 3, 6, 9, 11]`

### LoRA 覆盖范围

target_modules 默认 `[q_proj, k_proj, v_proj, o_proj, in_proj_qkv, out_proj]`：
- full_attention 层用 `q/k/v/o_proj`
- GatedDeltaNet（线性注意力）层用 `in_proj_qkv, out_proj`

PEFT 按名字匹配，自动覆盖全部 LLM 层，无需关心层数。ViT 完全冻结；`[SEG]` token 的 embed / lm_head 行通过 `trainable_token_indices` 单独可训练。

## 数据模块

### 目录结构

```
data/
├── base.py             # ReferringSegBase 抽象基类（统一图像 / mask / bbox / chat template / labels）
├── prompts.py          # QUESTION_TEMPLATES, ANSWER_TEMPLATES（bbox JSON 前缀格式）
├── refcoco.py          # RefCOCO / RefCOCO+ / RefCOCOg
├── reasoning_seg.py    # LISA ReasoningSeg
├── mixed.py            # MixedDataset 多数据集加权混合
├── collator.py         # collate_fn 左填充 + 透传 bbox_norm / raw_image
├── builder.py          # build_train/val/eval/sample_dataset(s)（读 datasets.yaml）
└── __init__.py
```

### 添加新数据集

1. 继承 `ReferringSegBase` 实现 `_build_sample(idx)` 返回 `{image_path, question, answer (占位), gt_mask}`
2. 在 `configs/datasets.yaml` 加 block（顶层一个 key 一个数据集）：
   ```yaml
   my_new_ds:
     class:     my_new_class      # 同 class 已有 → 仅 yaml; 新 class → 还需改 builder
     <路径字段>: ...              # yaml 字段名 = 该 class __init__ 的 kwarg 名
     train:   []        # 训练 split 列表; 空 = 不参与训练
     oversampling: 1.0        # 仅 train 非空时生效, 训练混合的过采样比例
     val:     []        # in-training val split 列表; 空 = 不进 val
     eval:    [val]      # evaluate.py 默认评估的 split 列表
   ```
3. 如果是全新 class，在 `data/builder.py` 的 `DATASET_CLASSES` 表里加一行 `"my_new_class": MyNewDataset`，并 import 该类。yaml 里 `class` 以外的非角色字段会被 `_build_one()` 直接透传给类构造函数（kwargs 对名）

**字段语义：**
- `train: [<splits...>]` 非空 → 该 dataset 进训练集，按 oversampling 跟其他 train 非空 dataset 混合（`MixedDataset` 过采样）
- `val: [<splits...>]` 非空 → 该 dataset 进 in-training val；多个 dataset 的 val 会被 `ConcatDataset` 拼成单个 val 集，整体算 cIoU/gIoU；全部为空时 in-training eval 自动关闭
- `eval: [<splits...>]` 非空 → 该 dataset 进 evaluate.py 默认评估；per-split 单独评估
- `oversampling` 仅在 train 非空时生效，纯过采样比例

### 数据格式要点

- **Answer 必须含 bbox**：模板在 `prompts.py: ANSWER_TEMPLATES`，base 自动注入整数 bbox [0, 1000]（Qwen-VL 风格）
- 图像走 Qwen `processor(max_pixels=image_size²)` 自动 smart_resize **保比例**
- GT mask resize 到 `mask_size × mask_size`（默认 1024）
- `raw_image`: stretch resize 到 `raw_image_size × raw_image_size`（默认 512，不保比例）给 CNNStem
- `collate_fn` 统一**左填充**
- `pixel_values` 的 dim-0 是 total_patches，collate 用 `cat(dim=0)` 拼接
- 验证集 `for_generation=True`：chat template 只包含 user 消息 + `add_generation_prompt=True`，labels 全 -100

## Checkpoint 格式（`PRISMModel.save_trainable`）

```python
{
    "lora":                    <LoRA weights>,
    "neck":                    <SpatialFeatureInjector state_dict>,
    "tmm_proj":                <Conv2d state_dict>,
    "context_query_extractor": <ContextQueryExtractor state_dict>,
    "mask_decoder":            <BoxGuidedMaskDecoder state_dict>,
    "cnn_stem":                <CNNStem state_dict>,
    "seg_token_idx":           <int>,
    "hook_layers":             <list>,
}
```

`load_trainable` 用 `peft.set_peft_model_state_dict` 还原 LoRA，其余直接 `load_state_dict`；遇到结构不匹配（旧 ckpt 缺字段）会跳过并打印警告，方便跨结构续训。文件名固定 `PRISM.pt`。

## 关键实现细节 / 已踩过的坑

| 关键点 | 说明 |
|---|---|
| **labels 跳 chat header** | `_build_labels` 跳过 `<|im_start|>assistant\n` 三个 token，只标 content 到 `<|im_end|>`。否则 `last_hidden[labels!=-100]` 取出的 context 序列会比推理时多 3 个 hidden state，train/infer 结构不一致 |
| **batch shape 对齐** | Qwen smart_resize 保比例 → 同 batch 各样本 grid_thw 不同。`SpatialFeatureInjector` 和 `TmmExtractor.reshape_to_2d` **都必须**末尾对齐到 `target_size=64`，否则 `torch.cat` 炸 |
| **TmmExtractor hook 在 merger 上** | 不要 hook 整个 `visual`：Qwen3.5-VL 的 `visual.forward` 返回 `BaseModelOutputWithPooling`（不是裸 tensor）。Hook `visual.merger` 拿到的是 plain Tensor |
| **Two-way attn 必须双向** | `TwoWayBlock` 的第 4 步（image → queries 更新 memory）不能省。单向 cross-attn 时 image features 是 query-无关的，cIoU 卡在 0.2 以下 |
| **训练/推理 hidden state 对齐** | `generate_with_mask` 用 `gen_steps = range(1, num_steps)` 收集 hidden（不含 step 0）。step k(k≥1) hidden state 见过 prompt+gen[0..k-1]，对应训练 `last_hidden` 在 gen[k-1] content 位置上的 hidden，语义一致 |
| **前几千步 mask_loss 高是正常的** | LM 要先学会预测 bbox 字符串（lm_loss 从 ~5 降到 ~0.1），box prior 才有意义。等 lm_loss < 0.5 后 mask 才会跟上，**别提前 abort** |
| **eval 必须走 generate** | `PRISMTrainer.evaluate()` 强制走 `generate_with_mask`。如果改回默认 `forward()` 评估，GT answer 里的 bbox 会经由 teacher forcing 喂给 decoder，cIoU 假性上涨 |
| **0.8B `tie_word_embeddings`** | 0.8B / 部分小模型 config 默认 `tie_word_embeddings=True`，lm_head 是 embed_tokens 的引用。PEFT 的 `TrainableTokensLayer` 无法 wrap 这种层 → 必须只 wrap `embed_tokens`，lm_head 会通过共享权重自动更新（`PRISMModel._is_word_embeddings_tied()` 自动处理） |
| **deepspeed `--include` 警告** | `train.sh` 不要同时设 `CUDA_VISIBLE_DEVICES` 和 `deepspeed --include`，二者冲突会触发警告。当前实现只设前者 |

## 已知未做的事（不分先后）

1. **ViT LoRA** —— 论文 Stage 1 用 ViT 0.01× LR，我们当前完全冻结（= 论文 Stage 2 设定）。加 ViT LoRA 可能再涨 1-2 个点
2. **Letterbox 保比例输入** —— 当前 raw_image stretch 到 512×512 跟 GT mask 一致，但与 ViT smart_resize 输入不一致
3. **跑齐 7 split** —— RefCOCO val/testA/testB + RefCOCO+ val/testA/testB + RefCOCOg val/test
4. **ReasoningSeg 微调** —— UniPixel / LISA / GSVA 都报这个

## 历史版本记录

详见 `references/PRISM.md`：从 448px 单塔 → 896px + CNN bypass → Context Query → 1024px + multimask + SAM2（旧 baseline 天花板 RefCOCO val cIoU 0.7995），再到当前 Qwen3-VL-Seg 风格的 clean 实现（9B cIoU 0.833）。

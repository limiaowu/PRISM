# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

本文件为 Claude Code 提供本仓库的工作指引。**代码为事实唯一来源**——如果本文档与代码冲突，以代码为准。

## 运行环境

Claude Code 运行在用户的本地 Windows 机器上，**这里不是训练 / 评估的运行环境**。所有训练 / 多卡评估 / 推理（含 `train.sh`、`deepspeed`、`torchrun`、`python train.py / evaluate.py / infer.py`）实际都在 Linux GPU 服务器上跑，**Claude 不要直接执行这些命令**——给出命令，由用户在服务器上代为执行。仅可在本地执行的：纯静态分析（读代码 / grep / 编辑文件）、轻量 lint、`git` 操作。

仓库无单元测试套件——「跑测试」=「在服务器上跑一次 `evaluate.py` 看 cIoU/gIoU」。

## 项目背景

**PRISM** (Perception-Reasoning Instructed Segmentation Model) —— 单塔指代 / 推理分割系统。

设计目标：用 Qwen3.5 多模态大模型直接驱动一个轻量 (~17M 参数) 自研 mask decoder，避免 LISA / GSVA 等 LLM+SAM 双塔方案的推理成本。**SAM-free**，单塔可端到端导出 / 部署。

（注意：Qwen3.5 为 2026-02-16 发布的新一代通义模型，VL 版本和语言版本统一，不再带 VL 后缀。）

实现路线对齐 Qwen3-VL-Seg 论文 (arXiv 2605.07141)。当前 RefCOCO val cIoU ≈ **0.82**（9B backbone，clean baseline）。

`references/` 下是参考资料（论文 HTML、Qwen3.5 transformers 源码、历史训练记录 `PRISM.md`），仅供阅读理解，**不是项目代码**。

## 常用命令

### 训练（服务器执行）
```bash
# 多卡 (DeepSpeed)
CUDA_VISIBLE_DEVICES=0,1,2,3 bash train.sh

# 从已有 ckpt 继续微调
PRETRAINED_CKPT=/path/to/qseg_weights.pt bash train.sh

# 混合数据集训练
TRAIN_DATASETS="refcoco reasoning_seg" bash train.sh
```

`train.sh` 已封装常用超参（路径、LoRA、loss 权重、eval 间隔等），首选改 `train.sh` 而非直接调 `train.py`。所有日志和 ckpt 写到 `${BASE_OUTPUT_DIR}/${RUN_NAME}/`，最优 ckpt 自动落到 `best_model/qseg_weights.pt`。

### 离线评估（服务器执行）
```bash
# 单卡
python evaluate.py --ckpt /path/qseg_weights.pt --refcoco_root ... --coco_image_root ...

# 多卡（更快，自动 DistributedSampler 切分 + all_reduce 汇总）
torchrun --nproc_per_node 4 evaluate.py --ckpt ... \
    [--datasets refcoco refcoco+ refcocog reasoning_seg]
```

结果 JSON 写到 ckpt 同目录的 `eval_<时间戳>.json`。

### 交互式推理（服务器执行）
```bash
python infer.py --ckpt /path/qseg_weights.pt
```
循环 `prompt(图像路径) → prompt(查询)`，输出可视化到 `--vis_dir`（默认 `infer_vis/`）。

## 架构概览

### 数据流（`model/qseg.py: QSegModel`）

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

bbox 在训练阶段从 GT mask 算 (teacher-forced)；推理阶段由 LM 自回归生成 `{"bbox_2d": [...]}\n[SEG]` 文本，用正则 (`_BBOX_PATTERN`) 提取归一化坐标。提取失败时退化为全图 [0,0,1,1]（soft gate 退化为全 1）。

### 各子模块职责

| 模块 | 文件 | 职责 |
|---|---|---|
| `QSegModel` | `model/qseg.py` | 主模型，整合所有子模块，定义 `forward()` / `generate_with_mask()` / `save_trainable()` / `load_trainable()` |
| `Qwen35VisionFeatureExtractor` | `model/vision_neck.py` | hook ViT 多层 block 中间特征（pre-merger），喂给 `SpatialFeatureInjector` |
| `TmmExtractor` | `model/vision_neck.py` | hook `visual.merger` 的输出张量（post-merger 视觉 token，LLM 见到的那份），即论文 T_mm |
| `SpatialFeatureInjector` | `model/spatial_injector.py` | 论文 §3.2.1 Eq.2-4：L-1 个底层走 Conv1×1 + DWConv 空间偏置分支，顶层只走 Conv1×1，concat 后 φ_fuse → F_fuse；**末尾统一对齐到 (64,64)**，避免 Qwen smart_resize 导致 batch shape 不齐 |
| `ContextQueryExtractor` | `model/context_query.py` | LENS 风格，2 层 TransformerDecoder，把 LLM 所有 assistant hidden states 聚合到 M 个可学习 query（默认 M=32），即论文 T_seg 通路 |
| `CNNStem` | `model/cnn_stem.py` | 论文 §3.2.3 Eq.11：2 层 stride-2 Conv 提原图浅层细节，输出步长 4 |
| `BoxGuidedMaskDecoder` | `model/decoder.py` | 论文 §3.2.2-3.2.4：box prior 注入 query → Two-way attn decoder → PixelShuffle 上采样 → soft gate + pixel fusion → 2-pass iterative refine → mask + IoU |
| `box_prior.{BoxFourierEncoder, BoxQueryFusion, SoftSpatialGate}` | `model/box_prior.py` | 论文 §3.2.2 Eq.7-9, §3.2.3 Eq.12 |
| `seg_loss` | `model/loss.py` | BCE + Dice + 0.5 × Focal |

### 训练目标

```python
total_loss = lm_loss + mask_loss_weight × mask_loss
mask_loss  = seg_loss(M^(2), gt) + aux_loss_weight × seg_loss(M^(1), gt) + 0.1 × iou_mse_loss
```

- `mask_loss_weight = 1.5`（默认）
- `aux_loss_weight = 0.4`：第一遍 mask M^(1) 的辅助监督（论文 Eq.15）
- IoU head 监督权重固定 0.1

**Loss 在 decoder 原生分辨率 (256×256, fp32) 上算**。GT mask 用 nearest 缩到 256×256。不要在 upsample 后的 1024×1024 上算——bilinear upsample 不增加信息，反而让小目标 Dice 极度不稳定，且 bf16 求 1M 像素和精度退化严重。

### LoRA 覆盖范围

Qwen3.5-9B 有 32 层 LLM，混合注意力：
- 8 层 full_attention：目标模块 `q_proj, k_proj, v_proj, o_proj`
- 24 层 GatedDeltaNet（线性注意力）：目标模块 `in_proj_qkv, out_proj`

LoRA 覆盖全 32 层；ViT 完全冻结；`[SEG]` token 的 embed/lm_head 行通过 `trainable_token_indices` 单独可训练。

**多尺寸模型兼容**：`QSegModel._infer_llm_hidden()` 从 `config.text_config.hidden_size` 读 LLM 维度，`tmm_proj` 和 `ContextQueryExtractor` 都用这个值，不再硬编码 4096。

### 训练流程（`train.py`）

- 自定义 `QSegTrainer(transformers.Trainer)`：
  - **`evaluate()` 被覆盖**：走 `generate_with_mask()` 自回归路径，而不是默认的 `forward()` teacher-forcing——否则 GT 文本里包含的 bbox 会让 cIoU 失真，作弊上分
  - eval 调度由 `TrainingArguments.eval_strategy` 控制：`eval_steps > 0` → `"steps"`；`eval_steps = 0` → `"epoch"`
  - cIoU 创新高时仅 rank-0 调 `model.save_trainable()` 写 `best_model/qseg_weights.pt`
  - `compute_loss` 每 `logging_steps` 步记录 lm_loss / mask_loss / EMA(mask_loss)
- `MetricsLogger`（`utils/metrics_logger.py`）：仅 rank-0 追加写 `output_dir/train_metrics.csv` 和 `val_metrics.csv`，断点续训不重置。CSV 列名固定，HF Trainer 的 `eval_ciou_*` key 会自动路由到 val 文件
- DeepSpeed：默认 `ds_config.json` 用 ZeRO stage 0 + bf16，`grad_clip=1.0`；如要 OOM 救命再改 stage

### `hook_layers` 默认值在多个文件不一致

这是历史遗留，不是 bug：`train.py` 默认 `[3,6,13,20,26]`，`train.sh` 用 `(1 3 6 8 11)`，`evaluate.py`/`infer.py` 默认 `[1,3,6,13,20]`。**实际推理时以 ckpt 里保存的 `hook_layers` 字段为准**（`save_trainable` 写入，`evaluate.py: load_model` / `infer.py: load_model` 都会读它覆盖 args）。改 `--hook_layers` 仅在裸初始化没 ckpt 时生效。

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
├── builder.py          # build_train_dataset / build_val_datasets 高层装配
└── __init__.py
```

### 添加新数据集

继承 `ReferringSegBase` 并实现 `_build_sample(idx)` 返回：
```python
{
    "image_path": str,
    "question":   str,                       # user 完整 query
    "answer":     str,                       # 占位即可, base.py 会用 bbox 重写为 ANSWER_TEMPLATES 格式
    "gt_mask":    np.ndarray (H, W) uint8,   # 原图分辨率 binary mask
}
```
然后在 `builder.py` 加分支。bbox 从 resize 后 GT mask 自动计算并注入到 answer 文本（`{"bbox_2d": [...]}\n[SEG]`）；`bbox_norm` (4 个 [0,1] float) 和 `raw_image` (3,raw_image_size,raw_image_size) 自动作为 `__getitem__` 输出字段。

### 数据格式要点

- **Answer 必须含 bbox**：模板在 `prompts.py: ANSWER_TEMPLATES`，base 自动注入整数 bbox [0, 1000]（Qwen-VL 风格）
- 图像走 Qwen `processor(max_pixels=image_size²)` 自动 smart_resize **保比例**
- GT mask resize 到 `mask_size × mask_size`（默认 1024）
- `raw_image`: stretch resize 到 `raw_image_size × raw_image_size`（默认 512，不保比例）给 CNNStem
- `collate_fn` 统一**左填充**（generate 要求右对齐，forward 左右均可）
- `pixel_values` 的 dim-0 是 total_patches，collate 用 `cat(dim=0)` 拼接
- 验证集 `for_generation=True`：chat template 只包含 user 消息 + `add_generation_prompt=True`，labels 全 -100

## Checkpoint 格式（`QSegModel.save_trainable`）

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

`load_trainable` 用 `peft.set_peft_model_state_dict` 还原 LoRA，其余直接 `load_state_dict`；遇到结构不匹配（例如旧 ckpt 缺字段）会跳过并打印警告，方便跨结构续训。

## 关键实现细节 / 已踩过的坑

| 关键点 | 说明 |
|---|---|
| **labels 跳 chat header** | `_build_labels` 跳过 `<|im_start|>assistant\n` 三个 token，只标 content 到 `<|im_end|>`。否则 `last_hidden[labels!=-100]` 取出的 context 序列会比推理时多 3 个 hidden state，train/infer 结构不一致 |
| **batch shape 对齐** | Qwen smart_resize 保比例 → 同 batch 各样本 grid_thw 不同。`SpatialFeatureInjector` 和 `TmmExtractor.reshape_to_2d` **都必须**末尾对齐到 `target_size=64`，否则 `torch.cat` 炸 |
| **TmmExtractor hook 在 merger 上** | 不要 hook 整个 `visual`：Qwen3.5-VL 的 `visual.forward` 返回 `BaseModelOutputWithPooling`（不是裸 tensor）。Hook `visual.merger` 拿到的是 plain Tensor，post-merger 维度也明确就是 LLM hidden |
| **Two-way attn 必须双向** | `TwoWayBlock` 的第 4 步（image → queries 更新 memory）不能省。单向 cross-attn 时 image features 是 query-无关的，多 query / 多目标场景 dot product 无法区分，cIoU 卡在 0.2 以下 |
| **训练/推理 hidden state 对齐** | `generate_with_mask` 用 `gen_steps = range(1, num_steps)` 收集 hidden（不含 step 0）。step k(k≥1) hidden state 见过 prompt+gen[0..k-1]，对应训练 `last_hidden` 在 gen[k-1] content 位置上的 hidden，语义一致 |
| **前几千步 mask_loss 高是正常的** | LM 要先学会预测 bbox 字符串（lm_loss 从 ~5 降到 ~0.1），box prior 才有意义；bbox 还不准时 spatial gate 会把目标 mask 掉。等 lm_loss < 0.5 后 mask 才会跟上，**别提前 abort** |
| **eval 必须走 generate** | `QSegTrainer.evaluate()` 强制走 `generate_with_mask`。如果改回默认 `forward()` 评估，GT answer 里的 bbox 会经由 teacher forcing 喂给 decoder，cIoU 假性上涨 |

## 已知未做的事（不分先后）

1. **ViT LoRA** —— 论文 Stage 1 用 ViT 0.01× LR，我们当前完全冻结（= 论文 Stage 2 设定）。加 ViT LoRA 是论文 figure 1 中 🔥 标记，可能再涨 1-2 个点
2. **Letterbox 保比例输入** —— 当前 raw_image stretch 到 512×512 跟 GT mask 一致，但与 ViT smart_resize 输入不一致。letterbox 能统一，代价是处理逻辑复杂化
3. **跑齐 7 split** —— RefCOCO val/testA/testB + RefCOCO+ val/testA/testB + RefCOCOg val/test，论文消融表需要
4. **ReasoningSeg 微调** —— UniPixel / LISA / GSVA 都报这个，做 paper table 时需要

## 历史训练记录

详见 `references/PRISM.md`：从 448px 单塔 → 896px + CNN bypass → Context Query → 1024px + multimask + SAM2（旧 baseline 天花板 RefCOCO val cIoU 0.7995），再到当前 Qwen3-VL-Seg 风格的 clean 实现（cIoU 0.8246）。

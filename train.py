# =============================================================================
# train.py — PRISM 训练入口 (config-driven, 三份 yaml).
#
# CLI:
#   --config           configs/qwen_*.yaml         (模型 + LoRA)
#   --training         configs/training.yaml       (data + train + val + loss + 训练超参)
#   --datasets_config  configs/datasets.yaml       (路径 + 数据集注册表)
#   --base_output_dir  ./outputs
#   --run_name         可选, 默认 = config 文件名 + 时间戳
#   --pretrained_ckpt  可选
#
# 启动时三份 yaml 都拷到 output_dir; 训练结束自动画 val_ciou 折线图.
# =============================================================================
import argparse
import os
from datetime import datetime
from pathlib import Path

from transformers import AutoProcessor, TrainingArguments
from transformers.trainer_utils import get_last_checkpoint

from data import SEG_TOKEN, collate_fn
from data.builder import build_train_dataset, build_val_dataset
from model.prism import PRISMModel
from model.trainer import PRISMTrainer
from utils.config import copy_configs_to_output, load_yaml
from utils.dist import is_main


# ─────────────────────────────────────────────────────────────────────────────

def _print_trainable_params(model: "PRISMModel") -> None:
    """分模块统计可训练 / 全部参数. 仅 rank-0 打印."""
    if not is_main():
        return

    submodules = {
        "Qwen (LoRA+token)": model.qwen,
        "SpatialInjector": model.neck,
        "T_mm Projector": model.tmm_proj,
        "ContextQueryExtractor": model.context_query_extractor,
        "CNNStem": model.cnn_stem,
        "BoxGuidedMaskDecoder": model.mask_decoder,
    }

    print("\n[Trainable parameters]")
    print(f"  {'Module':<24s}  {'trainable':>16s}  {'all':>16s}  {'ratio':>8s}")
    print(f"  {'-' * 70}")
    total_train, total_all = 0, 0
    for name, mod in submodules.items():
        train_p = sum(p.numel() for p in mod.parameters() if p.requires_grad)
        all_p = sum(p.numel() for p in mod.parameters())
        total_train += train_p
        total_all += all_p
        ratio = (train_p / all_p * 100) if all_p > 0 else 0.0
        print(f"  {name:<24s}  {train_p:>16,}  {all_p:>16,}  {ratio:>7.2f}%")
    print(f"  {'-' * 70}")
    overall = (total_train / total_all * 100) if total_all > 0 else 0.0
    print(f"  {'TOTAL':<24s}  {total_train:>16,}  {total_all:>16,}  {overall:>7.4f}%")
    print()


def parse_args():
    p = argparse.ArgumentParser(description="PRISM training entry (config-driven)")
    p.add_argument("--local_rank", type=int, default=-1)

    p.add_argument("--config", type=str, required=True,
                   help="模型配置, 如 configs/qwen_0.8B.yaml (model + lora)")
    p.add_argument("--training", type=str, default="configs/training.yaml",
                   help="训练配方, 默认 configs/training.yaml (data + 训练超参)")
    p.add_argument("--datasets_config", type=str, default="configs/datasets.yaml",
                   help="数据集注册表, 默认 configs/datasets.yaml")

    p.add_argument("--base_output_dir", type=str, default="./outputs")
    p.add_argument("--run_name", type=str, default=None,
                   help="实验名; 默认 = model config 文件名 + 时间戳")
    p.add_argument("--pretrained_ckpt", type=str, default=None,
                   help="从已有 PRISM.pt 继续微调")

    return p.parse_args()


def main():
    args = parse_args()
    model_cfg_root = load_yaml(args.config)
    training_cfg_root = load_yaml(args.training)
    datasets_cfg = load_yaml(args.datasets_config)

    # ── 实验目录 ─────────────────────────────────────────────────────────
    if args.run_name is None:
        stem = Path(args.config).stem
        args.run_name = f"{stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_dir = os.path.join(args.base_output_dir, args.run_name)
    best_ckpt_path = os.path.join(output_dir, "best_model", "PRISM.pt")
    os.makedirs(output_dir, exist_ok=True)

    # 拷贝三份 config 到 output_dir, 方便回溯
    copy_configs_to_output(
        args.config, args.training, args.datasets_config, output_dir,
    )

    if is_main():
        print(f"Experiment       : {args.run_name}")
        print(f"Output dir       : {output_dir}")
        print(f"Model config     : {args.config}")
        print(f"Training config  : {args.training}")
        print(f"Datasets config  : {args.datasets_config}")

    # ── 配置块 ───────────────────────────────────────────────────────────
    model_cfg = model_cfg_root["model"]
    lora_cfg = model_cfg_root["lora"]
    data_cfg = training_cfg_root["data"]
    loss_cfg = training_cfg_root["loss"]
    train_cfg = training_cfg_root["training"]
    ds_cfg = training_cfg_root.get("deepspeed", {})

    # ── Processor ────────────────────────────────────────────────────────
    processor = AutoProcessor.from_pretrained(model_cfg["qwen_model_path"])
    num_added = processor.tokenizer.add_tokens([SEG_TOKEN])
    seg_token_idx = processor.tokenizer.convert_tokens_to_ids(SEG_TOKEN)
    pad_token_id = processor.tokenizer.pad_token_id or 0
    if is_main():
        print(f"Added {num_added} token(s). [SEG] idx={seg_token_idx}, "
              f"pad_token_id={pad_token_id}")
        processor.save_pretrained(os.path.join(output_dir, "processor"))

    # ── 模型 ─────────────────────────────────────────────────────────────
    model = PRISMModel(
        qwen_model_path=model_cfg["qwen_model_path"],
        hook_layers=model_cfg["hook_layers"],
        lora_r=lora_cfg["r"],
        lora_alpha=lora_cfg["alpha"],
        lora_dropout=lora_cfg["dropout"],
        lora_target_modules=lora_cfg["target_modules"],
        seg_token_idx=seg_token_idx,
        num_queries=model_cfg["num_queries"],
        num_decoder_layers=model_cfg["num_decoder_layers"],
        mask_loss_weight=loss_cfg["mask_loss_weight"],
        aux_loss_weight=loss_cfg["aux_loss_weight"],
        cnn_stem_channels=model_cfg["cnn_stem_channels"],
        use_iterative_refine=model_cfg["use_iterative_refine"],
    )

    if args.pretrained_ckpt:
        if is_main():
            print(f"Loading pretrained weights: {args.pretrained_ckpt}")
        model.load_trainable(args.pretrained_ckpt)

    _print_trainable_params(model)

    # ── 训练集装配 ────────────────────────────────────────────────────────
    train_dataset = build_train_dataset(
        datasets_cfg=datasets_cfg,
        processor=processor,
        image_size=data_cfg["image_size"],
        mask_size=data_cfg["mask_size"],
        seg_token_idx=seg_token_idx,
        raw_image_size=data_cfg["raw_image_size"],
    )

    # ── 验证集装配 (datasets.yaml 里所有 val 非空的 dataset 拼成单个 concat) ─
    val_dataset = build_val_dataset(
        datasets_cfg=datasets_cfg,
        processor=processor,
        image_size=data_cfg["image_size"],
        mask_size=data_cfg["mask_size"],
        seg_token_idx=seg_token_idx,
        raw_image_size=data_cfg["raw_image_size"],
    )
    if val_dataset is None and is_main():
        print("[WARN] datasets.yaml 里没有 val 非空的 dataset, in-training eval 被禁用.")

    # ── TrainingArguments ────────────────────────────────────────────────
    if val_dataset is None:
        eval_strategy = "no"
        eval_steps_arg = None
    elif train_cfg["eval_steps"] > 0:
        eval_strategy = "steps"
        eval_steps_arg = train_cfg["eval_steps"]
    else:
        eval_strategy = "epoch"
        eval_steps_arg = None

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=train_cfg["num_epochs"],
        per_device_train_batch_size=train_cfg["batch_size"],
        per_device_eval_batch_size=train_cfg["eval_batch_size"],
        gradient_accumulation_steps=train_cfg["grad_accum"],
        learning_rate=train_cfg["lr"],
        weight_decay=train_cfg["weight_decay"],
        warmup_steps=train_cfg["warmup_steps"],
        max_grad_norm=train_cfg["max_grad_norm"],
        bf16=True,
        tf32=True,
        dataloader_num_workers=train_cfg["dataloader_num_workers"],
        logging_steps=train_cfg["logging_steps"],
        save_strategy="steps",
        save_steps=train_cfg["save_steps"],
        save_total_limit=2,
        eval_strategy=eval_strategy,
        eval_steps=eval_steps_arg,
        load_best_model_at_end=False,
        report_to="none",
        remove_unused_columns=False,
        deepspeed=ds_cfg.get("config"),
        gradient_checkpointing=train_cfg.get("gradient_checkpointing", False),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False,
    )

    trainer = PRISMTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=lambda b: collate_fn(b, pad_token_id=pad_token_id),
        collate_fn=collate_fn,
        best_ckpt_path=best_ckpt_path,
        mask_size=data_cfg["mask_size"],
        eval_batch_size=train_cfg["eval_batch_size"],
        pad_token_id=pad_token_id,
        tokenizer=processor.tokenizer,
    )

    last_ckpt = get_last_checkpoint(output_dir) if os.path.isdir(output_dir) else None
    if last_ckpt and is_main():
        print(f"Resuming from checkpoint: {last_ckpt}")

    trainer.train(resume_from_checkpoint=last_ckpt)
    trainer.save_model(output_dir)

    # ── 训练结束自动画 val_ciou 折线图 ───────────────────────────────────
    if is_main():
        print("Training complete.")
        try:
            from utils.plot_metrics import plot_val_ciou
            out_png = plot_val_ciou(os.path.join(output_dir, "metrics"))
            print(f"val_ciou plot saved: {out_png}")
        except Exception as e:
            print(f"[WARN] plot_val_ciou failed: {e}")


if __name__ == "__main__":
    main()

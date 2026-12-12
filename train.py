import argparse
import os
from pathlib import Path

from transformers import AutoProcessor, TrainingArguments
from transformers.trainer_utils import get_last_checkpoint

from data import SEG_TOKEN, collate_fn
from data.builder import DatasetBuilder
from model.lora import apply_lora
from model.prism import PRISMModel
from model.trainer import PRISMTrainer
from utils.config import load_yaml, run_layout, write_run_configs
from utils.dist import is_main


def _print_trainable_params(model: "PRISMModel") -> None:
    """Count disjoint parameter groups on rank zero."""
    if not is_main():
        return

    submodules = {
        "Qwen (LoRA+token)": model.qwen,
        "RASR": model.vision_router,
        "T_mm Projector": model.tmm_proj,
        "ContextQueryExtractor": model.context_query_extractor,
        "CNNPyramid": model.cnn_stem,
        "PGDP": model.mask_decoder.pyramid_decoder,
        "Mask decoder": model.mask_decoder,
    }

    print("\n[Trainable parameters]")
    print(f"  {'Module':<24s}  {'trainable':>16s}  {'all':>16s}  {'ratio':>8s}")
    print(f"  {'-' * 70}")
    total_train, total_all = 0, 0
    for name, mod in submodules.items():
        params = [p for key, p in mod.named_parameters()
                  if not key.startswith("pyramid_decoder.")]
        train_p = sum(p.numel() for p in params if p.requires_grad)
        all_p = sum(p.numel() for p in params)
        total_train += train_p
        total_all += all_p
        ratio = (train_p / all_p * 100) if all_p > 0 else 0.0
        print(f"  {name:<24s}  {train_p:>16,}  {all_p:>16,}  {ratio:>7.2f}%")
    print(f"  {'-' * 70}")
    overall = (total_train / total_all * 100) if total_all > 0 else 0.0
    print(f"  {'TOTAL':<24s}  {total_train:>16,}  {total_all:>16,}  {overall:>7.4f}%")
    addons = total_all - sum(p.numel() for p in model.qwen.parameters())
    print(f"PRISM add-ons (excluding backbone, adapters and token): {addons:,}")


def parse_args():
    p = argparse.ArgumentParser(description="PRISM training entry (config-driven)")
    p.add_argument("--local_rank", "--local-rank", type=int, default=-1)

    p.add_argument("--config", type=str, required=True,
                   help="Backbone and adapter configuration")
    p.add_argument("--training", type=str, default="configs/training.yaml",
                   help="Training recipe")
    p.add_argument("--datasets_config", type=str, default="configs/datasets.yaml",
                   help="Dataset paths and splits")

    p.add_argument("--base_output_dir", type=str, default="./outputs")
    p.add_argument("--run_name", type=str, default=None,
                   help="Run name; defaults to the model configuration stem")
    p.add_argument("--pretrained_ckpt", type=str, default=None,
                   help="Initialize adapters and segmentation layers from PRISM.pt")

    return p.parse_args()


def main():
    args = parse_args()
    model_cfg_root = load_yaml(args.config)
    training_cfg_root = load_yaml(args.training)
    datasets_cfg = load_yaml(args.datasets_config)

    if args.run_name is None:
        args.run_name = Path(args.config).stem
    output_dir = os.path.join(args.base_output_dir, args.run_name)
    layout = run_layout(output_dir)
    best_ckpt_path = str(layout.best_ckpt)
    os.makedirs(output_dir, exist_ok=True)

    if is_main():
        write_run_configs(layout, args.config, args.training, args.datasets_config)

    vit_lora_cfg = model_cfg_root.get("vit_lora", {})
    vit_lora_enabled = bool(vit_lora_cfg.get("enabled", False))
    vit_lora_lr = float(vit_lora_cfg["lr"]) if vit_lora_enabled else None

    if is_main():
        print(f"Experiment       : {args.run_name}")
        print(f"Output dir       : {output_dir}")
        print(f"Model config     : {args.config}")
        print(f"Training config  : {args.training}")
        print(f"Datasets config  : {args.datasets_config}")
        if vit_lora_enabled:
            print(f"ViT LoRA         : ON (lr={vit_lora_lr:g})")

    model_cfg = model_cfg_root["model"]
    lora_cfg = model_cfg_root["lora"]
    data_cfg = training_cfg_root["data"]
    loss_cfg = training_cfg_root["loss"]
    train_cfg = training_cfg_root["training"]
    ds_cfg = training_cfg_root.get("deepspeed", {})
    if is_main():
        enabled = train_cfg.get("gradient_checkpointing", False)
        print(f"Gradient checkpointing: {'ON' if enabled else 'OFF'}")

    processor = AutoProcessor.from_pretrained(
        model_cfg["qwen_model_path"],
        max_pixels=data_cfg["max_pixels"],
        min_pixels=data_cfg["min_pixels"],
    )
    num_added = processor.tokenizer.add_tokens([SEG_TOKEN])
    seg_token_idx = processor.tokenizer.convert_tokens_to_ids(SEG_TOKEN)
    pad_token_id = processor.tokenizer.pad_token_id or 0
    if is_main():
        print(f"Added {num_added} token(s). [SEG] idx={seg_token_idx}, "
              f"pad_token_id={pad_token_id}")
        processor.save_pretrained(str(layout.processor_dir))

    model = PRISMModel(
        qwen_model_path=model_cfg["qwen_model_path"],
        hook_layers=model_cfg["hook_layers"],
        seg_token_idx=seg_token_idx,
        num_queries=model_cfg["num_queries"],
        num_decoder_layers=model_cfg["num_decoder_layers"],
        mask_loss_weight=loss_cfg["mask_loss_weight"],
        focal_weight=loss_cfg["focal_weight"],
        aux_loss_weight=loss_cfg["aux_loss_weight"],
        use_iterative_refine=model_cfg["use_iterative_refine"],
        attn_implementation=train_cfg.get("attn_implementation", "flash_attention_2"),
        pyramid_channels=tuple(model_cfg.get("pyramid_channels", [64, 96, 128])),
        semantic_aux_loss_weight=loss_cfg.get("semantic_aux_loss_weight", 0.0),
    )
    apply_lora(model, lora_cfg=lora_cfg, vit_lora_cfg=vit_lora_cfg)

    if args.pretrained_ckpt:
        if is_main():
            print(f"Loading pretrained weights: {args.pretrained_ckpt}")
        model.load_trainable(args.pretrained_ckpt)

    _print_trainable_params(model)

    builder = DatasetBuilder(
        processor=processor,
        mask_size=data_cfg["mask_size"],
        seg_token_idx=seg_token_idx,
        cnn_input_size=data_cfg["cnn_input_size"],
    )
    train_dataset = builder.train(datasets_cfg)

    val_dataset = builder.val(datasets_cfg)
    if val_dataset is None and is_main():
        print("No validation split configured; skipping validation.")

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
        lr_scheduler_type=train_cfg.get("lr_scheduler_type", "linear"),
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
        vit_lr=vit_lora_lr,
        eval_max_new_tokens=train_cfg.get("eval_max_new_tokens", 256),
    )

    last_ckpt = get_last_checkpoint(output_dir)
    if last_ckpt and is_main():
        print(f"Resuming from checkpoint: {last_ckpt}")

    trainer.train(resume_from_checkpoint=last_ckpt)
    trainer.save_model(output_dir)

    if is_main():
        print("Training complete.")


if __name__ == "__main__":
    main()

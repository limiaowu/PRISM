"""Restore a training run for both single-image and benchmark inference."""

import torch
from transformers import AutoProcessor

from data import SEG_TOKEN
from utils.config import load_yaml, run_layout
from .lora import apply_lora
from .prism import PRISMModel


def load_model(run_dir, device):
    layout = run_layout(run_dir)
    cfg = load_yaml(str(layout.model_config))
    training_cfg = load_yaml(str(layout.training_config))
    model_cfg = cfg["model"]
    lora_cfg = cfg["lora"]
    vit_lora_cfg = cfg.get("vit_lora", {})
    data_cfg = training_cfg["data"]
    processor = AutoProcessor.from_pretrained(
        str(layout.processor_dir),
        max_pixels=data_cfg["max_pixels"],
        min_pixels=data_cfg["min_pixels"],
    )
    seg_token_idx = processor.tokenizer.convert_tokens_to_ids(SEG_TOKEN)
    hook_layers = model_cfg["hook_layers"]
    model = PRISMModel(
        qwen_model_path=model_cfg["qwen_model_path"],
        hook_layers=hook_layers,
        seg_token_idx=seg_token_idx,
        num_queries=model_cfg["num_queries"],
        num_decoder_layers=model_cfg["num_decoder_layers"],
        attn_implementation=training_cfg["training"].get("attn_implementation", "flash_attention_2"),
        use_iterative_refine=model_cfg["use_iterative_refine"],
        pyramid_channels=tuple(model_cfg.get("pyramid_channels", [64, 96, 128])),
        semantic_aux_loss_weight=training_cfg.get("loss", {}).get(
            "semantic_aux_loss_weight", 0.0),
    )
    apply_lora(model, lora_cfg=lora_cfg, vit_lora_cfg=vit_lora_cfg)
    model.load_trainable(str(layout.best_ckpt))
    model = model.eval().to(device)
    return model, processor, seg_token_idx, data_cfg

"""Attach language and vision adapters, including the visual merger."""

from typing import Optional

from peft import LoraConfig, TaskType, get_peft_model

from utils.dist import is_main as _is_main

_DEFAULT_LORA_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "in_proj_qkv", "out_proj",
]

_DEFAULT_VIT_LORA_MODULES = ["qkv", "attn.proj", "merger.linear_fc1", "merger.linear_fc2"]


def _is_word_embeddings_tied(qwen) -> bool:
    """Check embedding sharing before attaching PEFT adapters."""
    cfg = qwen.config
    if getattr(cfg, "tie_word_embeddings", None) is True:
        return True
    text_cfg = getattr(cfg, "text_config", None)
    if text_cfg is not None and getattr(text_cfg, "tie_word_embeddings", False):
        return True
    return False


def apply_lora(model, lora_cfg: dict, vit_lora_cfg: Optional[dict] = None) -> None:
    """Adapt the configured projections and train the [SEG] token."""
    r = int(lora_cfg.get("r", 64))
    alpha = int(lora_cfg.get("alpha", 128))
    dropout = float(lora_cfg.get("dropout", 0.05))
    target_modules = list(lora_cfg.get("target_modules") or _DEFAULT_LORA_MODULES)

    vit_cfg = vit_lora_cfg or {}
    vit_enabled = bool(vit_cfg.get("enabled", False))
    model.vit_lora_enabled = vit_enabled

    for param in model.qwen.model.visual.parameters():
        param.requires_grad = False
    if _is_main():
        print(f"[LoRA] Vision encoder base weights frozen "
              f"(ViT LoRA {'ON' if vit_enabled else 'OFF'}).")

    seg_token_idx = model.seg_token_idx
    if seg_token_idx is None:
        tt_indices = None
    elif _is_word_embeddings_tied(model.qwen):
        tt_indices = {"embed_tokens": [seg_token_idx]}
        if _is_main():
            print("[LoRA] tie_word_embeddings=True, only wrapping embed_tokens.")
    else:
        tt_indices = {"embed_tokens": [seg_token_idx], "lm_head": [seg_token_idx]}

    rank_pattern, alpha_pattern = {}, {}
    vit_alpha = None
    if vit_enabled:
        vit_modules = list(vit_cfg.get("target_modules") or _DEFAULT_VIT_LORA_MODULES)
        target_modules = target_modules + vit_modules
        vit_r = vit_cfg.get("r")
        if vit_r is not None:
            vit_r = int(vit_r)
            vit_alpha = int(vit_cfg["alpha"]) if vit_cfg.get("alpha") is not None else 2 * vit_r
            for m in vit_modules:
                leaf = m.split(".")[-1]
                rank_pattern[leaf] = vit_r
                alpha_pattern[leaf] = vit_alpha
        if _is_main():
            if rank_pattern:
                print(f"[LoRA] ViT LoRA enabled, target += {vit_modules}; "
                      f"ViT r={vit_r} alpha={vit_alpha} (rank_pattern={rank_pattern})")
            else:
                print(f"[LoRA] ViT LoRA enabled, target += {vit_modules}; "
                      f"ViT reuse LLM r={r} alpha={alpha}")

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=target_modules,
        rank_pattern=rank_pattern,
        alpha_pattern=alpha_pattern,
        bias="none",
        trainable_token_indices=tt_indices,
    )
    model.qwen = get_peft_model(model.qwen, lora_config)

    if _is_main():
        model.qwen.print_trainable_parameters()
        if vit_enabled:
            n_vit = sum(p.numel() for n, p in model.qwen.named_parameters()
                        if p.requires_grad and ".visual." in n)
            print(f"[LoRA] ViT LoRA trainable params: {n_vit:,}")

#!/usr/bin/env python3
# =============================================================================
# evaluate.py
# PRISM 离线评估 (RefCOCO 系列 / ReasoningSeg).
# CUDA_VISIBLE_DEVICES=0,1,2,3 python evaluate.py --ckpt outputs/<run>/best_model/PRISM.pt --datasets refcoco refcoco+ refcocog
# 单卡:   python evaluate.py --ckpt outputs/<run>/best_model/PRISM.pt
# 多卡:   torchrun --nproc_per_node 4 evaluate.py --ckpt ... --datasets refcoco refcoco+ refcocog
#
# 模型结构 (hook_layers / num_queries / LoRA / ...) 从 ckpt 同级 config.yaml
# 自动读取; CLI 仅控制评估行为 (跑哪些数据集 / batch_size / max_new_tokens / ...).
#
# 评估结果落到 <run>/eval/eval_<时间戳>.json + eval/latest.json (软链覆盖).
# =============================================================================
import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import torch
import torch.distributed as dist
from transformers import AutoProcessor

from data import SEG_TOKEN, collate_fn
from data.builder import build_eval_datasets
from model.prism import PRISMModel
from utils.config import (
    find_config_from_ckpt,
    find_datasets_config_from_ckpt,
    find_training_config_from_ckpt,
    load_yaml,
)
from utils.dist import is_main
from utils.eval_core import run_eval


# ─────────────────────────────────────────────────────────────────────────────
# 分布式
# ─────────────────────────────────────────────────────────────────────────────

def setup_dist():
    if "RANK" not in os.environ:
        return 0, 1
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return rank, dist.get_world_size()


def cleanup_dist():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


# ─────────────────────────────────────────────────────────────────────────────
# 参数
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="PRISM benchmark evaluation")
    p.add_argument("--ckpt", type=str, required=True,
                   help="PRISM.pt 路径; 自动从同级 model.yaml 读模型结构")
    p.add_argument("--config", type=str, default=None,
                   help="显式指定模型 config.yaml (覆盖 auto-detect)")
    p.add_argument("--training", type=str, default=None,
                   help="显式指定 training.yaml (仅用其 data 块; 默认从 ckpt 旁找)")
    p.add_argument("--datasets_config", type=str, default=None,
                   help="显式指定 datasets.yaml (默认从 ckpt 旁边找, 找不到用 configs/datasets.yaml)")

    # 评估范围 (per-run 决策, 不进 yaml)
    p.add_argument("--datasets", nargs="+", default=None,
                   help="只评估这些 dataset (引用 datasets.yaml top-level key); "
                        "默认评估所有 datasets.yaml 中有非空 eval 字段的 dataset")
    p.add_argument("--splits", nargs="+", default=None,
                   help="覆盖 yaml 里每个 dataset 的 eval 字段 (跨 dataset 共用一份 splits)")

    # 推理参数
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=16)
    p.add_argument("--max_new_tokens", type=int, default=256)

    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────

def load_model_from_config(args, rank):
    """从 ckpt 旁的 config.yaml + training.yaml 装配模型并加载权重."""
    cfg_path = args.config or find_config_from_ckpt(args.ckpt)
    if cfg_path is None:
        raise FileNotFoundError(
            f"无法定位 config.yaml. ckpt={args.ckpt}; "
            "请显式 --config 传入, 或确认 ckpt 在 <run>/best_model/ 下."
        )
    training_path = args.training or find_training_config_from_ckpt(args.ckpt)
    if training_path is None:
        raise FileNotFoundError(
            f"无法定位 training.yaml. ckpt={args.ckpt}; 请显式 --training 传入."
        )
    if is_main():
        print(f"Loading model config    : {cfg_path}")
        print(f"Loading training config : {training_path}")
    cfg = load_yaml(cfg_path)
    training_cfg = load_yaml(training_path)
    model_cfg = cfg["model"]
    lora_cfg = cfg["lora"]
    data_cfg = training_cfg["data"]

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device(f"cuda:{local_rank}")

    if is_main():
        print(f"Loading processor from {model_cfg['qwen_model_path']} ...")
    processor = AutoProcessor.from_pretrained(model_cfg["qwen_model_path"])
    processor.tokenizer.add_tokens([SEG_TOKEN])
    seg_token_idx = processor.tokenizer.convert_tokens_to_ids(SEG_TOKEN)

    # 从 ckpt 读 hook_layers, 覆盖 config (ckpt 内字段是真实跑训练时用的)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    hook_layers = list(ckpt.get("hook_layers", model_cfg["hook_layers"]))

    model = PRISMModel(
        qwen_model_path=model_cfg["qwen_model_path"],
        hook_layers=hook_layers,
        lora_r=lora_cfg["r"],
        lora_alpha=lora_cfg["alpha"],
        seg_token_idx=seg_token_idx,
        num_queries=model_cfg["num_queries"],
        num_decoder_layers=model_cfg["num_decoder_layers"],
        attn_implementation="sdpa",
        cnn_stem_channels=model_cfg["cnn_stem_channels"],
        use_iterative_refine=model_cfg["use_iterative_refine"],
    )
    model.load_trainable(args.ckpt)
    model = model.eval().to(device)
    if is_main():
        ws = dist.get_world_size() if dist.is_initialized() else 1
        print(f"  Model on {device} (world_size={ws}), hook_layers={hook_layers}")
    return model, processor, seg_token_idx, data_cfg


def _is_main_with(rank):
    return rank == 0


def main():
    args = parse_args()
    rank, world_size = setup_dist()

    model, processor, seg_token_idx, data_cfg = load_model_from_config(args, rank)
    pad_token_id = processor.tokenizer.pad_token_id or 0

    # ── datasets.yaml ───────────────────────────────────────────────────
    ds_cfg_path = (
            args.datasets_config
            or find_datasets_config_from_ckpt(args.ckpt)
            or "configs/datasets.yaml"
    )
    if rank == 0: print(f"Datasets config: {ds_cfg_path}")
    datasets_cfg = load_yaml(ds_cfg_path)

    # ── 装配 (name, split) 列表 ─────────────────────────────────────────
    eval_datasets = build_eval_datasets(
        datasets_cfg=datasets_cfg,
        processor=processor,
        image_size=data_cfg["image_size"],
        mask_size=data_cfg["mask_size"],
        seg_token_idx=seg_token_idx,
        raw_image_size=data_cfg["raw_image_size"],
        dataset_filter=args.datasets,
        splits_override=args.splits,
    )

    # ── 逐个 split 评估 ─────────────────────────────────────────────────
    results: Dict = {}
    for key, ds in eval_datasets.items():
        ds_name, split = key.split("/", 1)
        if rank == 0:
            print(f"\n{'=' * 60}\nEvaluating {key} (n={len(ds)}) ...")
        if world_size > 1:
            dist.barrier()

        metrics = run_eval(
            model, ds, collate_fn=collate_fn,
            mask_size=data_cfg["mask_size"],
            batch_size=args.batch_size,
            pad_token_id=pad_token_id,
            tokenizer=processor.tokenizer,
            num_workers=args.num_workers,
            max_new_tokens=args.max_new_tokens,
            desc=f"[rank{rank}] {key}",
        )
        results[(ds_name, split)] = metrics
        if rank == 0:
            print(f"  cIoU={metrics['ciou']:.4f}  gIoU={metrics['giou']:.4f}  "
                  f"[SEG]={metrics['seg_rate']:.3f}  n={metrics['n_samples']}  "
                  f"time={metrics['elapsed']:.0f}s")

    if rank != 0:
        cleanup_dist()
        return

    # ── 汇总打印 ────────────────────────────────────────────────────────
    print(f"\n{'=' * 60}\n  PRISM Evaluation Results")
    print(f"  Checkpoint: {args.ckpt}")
    print(f"  mask_size={data_cfg['mask_size']}  batch_size={args.batch_size}  "
          f"world_size={world_size}")
    print(f"{'=' * 60}")
    for (d, s), m in results.items():
        print(f"  {d:<14s} {s:<8s}  cIoU={m['ciou']:.4f}  gIoU={m['giou']:.4f}")

    # ── 落盘到 <run>/eval/eval_<ts>.json + eval/latest.json ─────────────
    ckpt_path = Path(args.ckpt).resolve()
    run_dir = ckpt_path.parent.parent  # <run>/best_model/PRISM.pt -> <run>/
    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = eval_dir / f"eval_{ts}.json"
    latest_path = eval_dir / "latest.json"

    json_data = {
        "timestamp": ts,
        "checkpoint": str(args.ckpt),
        "mask_size": data_cfg["mask_size"],
        "batch_size": args.batch_size,
        "world_size": world_size,
        "results": {
            f"{d}/{s}": {
                "ciou": round(m["ciou"], 6),
                "giou": round(m["giou"], 6),
                "n_samples": m["n_samples"],
                "seg_rate": round(m["seg_rate"], 4),
                "elapsed_s": round(m["elapsed"], 1),
            }
            for (d, s), m in results.items()
        },
    }
    with open(out_path, "w") as f:
        json.dump(json_data, f, indent=2)
    with open(latest_path, "w") as f:
        json.dump(json_data, f, indent=2)
    print(f"\nResults saved to: {out_path}")
    print(f"Latest snapshot : {latest_path}\n")

    cleanup_dist()


if __name__ == "__main__":
    main()

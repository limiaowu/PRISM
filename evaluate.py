#!/usr/bin/env python3
# =============================================================================
# evaluate.py
# 离线评估 RefCOCO / RefCOCO+ / RefCOCOg / ReasoningSeg 等数据集.
#
# 单卡:   python evaluate.py --ckpt ... --refcoco_root ...
# 多卡:   torchrun --nproc_per_node 4 evaluate.py --ckpt ... --refcoco_root ...
# =============================================================================
import argparse
import json
import os
from datetime import datetime
from typing import Dict, List

import torch
import torch.distributed as dist
from transformers import AutoProcessor

from data import SEG_TOKEN, build_val_datasets, collate_fn
from model.qseg import QSegModel
from utils.eval_core import run_eval


# ─────────────────────────────────────────────────────────────────────────────
# 分布式工具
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


def is_main(rank): return rank == 0


# ─────────────────────────────────────────────────────────────────────────────
# 参数
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="QSeg benchmark evaluation")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--qwen_model_path", type=str,
                   default="/chenmei/Models/Qwen/Qwen3.5-9B")

    # 数据
    p.add_argument("--refcoco_root", type=str, default="/chenmei/Datasets/refcoco")
    p.add_argument("--coco_image_root", type=str, default="/chenmei/Datasets/coco/train2014")
    p.add_argument("--reasoning_seg_root", type=str, default="/chenmei/Projects/Qwen3Seg/ReasoningSeg")

    # 评估哪些数据集
    p.add_argument("--datasets", nargs="+",
                   default=["refcoco", "refcoco+", "refcocog"],
                   choices=["refcoco", "refcoco+", "refcocog", "reasoning_seg"])
    p.add_argument("--refcoco_splits", nargs="+",
                   default=["val", "testA", "testB"], help="RefCOCO/RefCOCO+ 评估的 split. RefCOCOg 自动用 [val, test]")
    p.add_argument("--reasoning_splits", nargs="+", default=["val", "test"])

    # 推理参数
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--image_size", type=int, default=1024)
    p.add_argument("--mask_size", type=int, default=1024)
    p.add_argument("--max_new_tokens", type=int, default=32)

    # 模型结构（必须与 ckpt 一致）
    p.add_argument("--hook_layers", type=int, nargs="+",
                   default=[1, 3, 6, 13, 20])
    p.add_argument("--num_queries", type=int, default=32)
    p.add_argument("--num_decoder_layers", type=int, default=2)
    p.add_argument("--lora_r", type=int, default=64)
    p.add_argument("--lora_alpha", type=int, default=128)

    # Qwen3-VL-Seg decoder
    p.add_argument("--cnn_stem_channels", type=int, default=32)
    p.add_argument("--no_iterative_refine", action="store_true")
    p.add_argument("--raw_image_size", type=int, default=512)

    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# 模型加载
# ─────────────────────────────────────────────────────────────────────────────

def load_model(args, rank):
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device(f"cuda:{local_rank}")

    if is_main(rank):
        print(f"Loading processor from {args.qwen_model_path} ...")
    processor = AutoProcessor.from_pretrained(args.qwen_model_path)
    processor.tokenizer.add_tokens([SEG_TOKEN])
    seg_token_idx = processor.tokenizer.convert_tokens_to_ids(SEG_TOKEN)

    # 从 ckpt 读 hook_layers, 覆盖 args
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    hook_layers = list(ckpt.get("hook_layers", args.hook_layers))

    model = QSegModel(
        qwen_model_path=args.qwen_model_path,
        hook_layers=hook_layers,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        seg_token_idx=seg_token_idx,
        num_queries=args.num_queries,
        num_decoder_layers=args.num_decoder_layers,
        attn_implementation="sdpa",
        cnn_stem_channels=args.cnn_stem_channels,
        use_iterative_refine=not args.no_iterative_refine,
    )

    model.load_trainable(args.ckpt)

    model = model.eval().to(device)
    if is_main(rank):
        ws = dist.get_world_size() if dist.is_initialized() else 1
        print(f"  Model on {device} (world_size={ws}), hook_layers={hook_layers}")
    return model, processor, seg_token_idx


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def _build_dataset(args, dataset_name: str, split: str, processor, seg_token_idx):
    """单个 (dataset_name, split) 装配."""
    shared = dict(
        processor=processor,
        image_size=args.image_size, mask_size=args.mask_size,
        seg_token_idx=seg_token_idx,
        raw_image_size=args.raw_image_size,
    )
    if dataset_name in ("refcoco", "refcoco+", "refcocog"):
        if not args.refcoco_root or not args.coco_image_root:
            return None
        cfgs = build_val_datasets(
            refcoco={
                "root": args.refcoco_root,
                "image_root": args.coco_image_root,
                "names": [dataset_name],
                "splits": [split],
            },
            **shared,
        )
        return cfgs.get(f"{dataset_name}/{split}")
    elif dataset_name == "reasoning_seg":
        if not args.reasoning_seg_root:
            return None
        cfgs = build_val_datasets(
            reasoning_seg={
                "root": args.reasoning_seg_root,
                "splits": [split],
            },
            **shared,
        )
        return cfgs.get(f"reasoning_seg/{split}")
    return None


def _splits_for(dataset_name: str, args) -> List[str]:
    if dataset_name == "refcocog":
        return ["val", "test"]
    if dataset_name in ("refcoco", "refcoco+"):
        return args.refcoco_splits
    if dataset_name == "reasoning_seg":
        return args.reasoning_splits
    return []


def main():
    args = parse_args()
    rank, world_size = setup_dist()

    model, processor, seg_token_idx = load_model(args, rank)
    pad_token_id = processor.tokenizer.pad_token_id or 0

    results: Dict = {}
    for ds_name in args.datasets:
        for split in _splits_for(ds_name, args):
            if is_main(rank):
                print(f"\n{'=' * 60}\nEvaluating {ds_name}/{split} ...")
            if world_size > 1:
                dist.barrier()

            ds = _build_dataset(args, ds_name, split, processor, seg_token_idx)
            if ds is None or len(ds) == 0:
                if is_main(rank):
                    print(f"  [{ds_name}/{split}] skipped (no samples / paths not set)")
                continue

            metrics = run_eval(
                model, ds, collate_fn=collate_fn,
                mask_size=args.mask_size,
                batch_size=args.batch_size,
                pad_token_id=pad_token_id,
                tokenizer=processor.tokenizer,
                num_workers=args.num_workers,
                max_new_tokens=args.max_new_tokens,
                desc=f"[rank{rank}] {ds_name}/{split}",
            )
            results[(ds_name, split)] = metrics

            if is_main(rank):
                print(f"  cIoU={metrics['ciou']:.4f}  gIoU={metrics['giou']:.4f}  "
                      f"[SEG]={metrics['seg_rate']:.3f}  n={metrics['n_samples']}  "
                      f"time={metrics['elapsed']:.0f}s")

    if not is_main(rank):
        cleanup_dist()
        return

    # ── 汇总 ─────────────────────────────────────────────────────────────
    print(f"\n{'=' * 60}\n  QSeg Evaluation Results")
    print(f"  Checkpoint: {args.ckpt}")
    print(f"  mask_size={args.mask_size}  batch_size={args.batch_size}  "
          f"world_size={world_size}")
    print(f"{'=' * 60}")
    for (d, s), m in results.items():
        print(f"  {d:<14s} {s:<8s}  cIoU={m['ciou']:.4f}  gIoU={m['giou']:.4f}")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(
        os.path.dirname(os.path.abspath(args.ckpt)), f"eval_{ts}.json",
    )
    json_data = {
        "timestamp":  ts,
        "checkpoint": args.ckpt,
        "mask_size":  args.mask_size,
        "batch_size": args.batch_size,
        "world_size": world_size,
        "results": {
            f"{d}/{s}": {
                "ciou":      round(m["ciou"], 6),
                "giou":      round(m["giou"], 6),
                "n_samples": m["n_samples"],
                "seg_rate":  round(m["seg_rate"], 4),
                "elapsed_s": round(m["elapsed"], 1),
            }
            for (d, s), m in results.items()
        },
    }
    with open(out_path, "w") as f:
        json.dump(json_data, f, indent=2)
    print(f"\nResults saved to: {out_path}\n")

    cleanup_dist()


if __name__ == "__main__":
    main()

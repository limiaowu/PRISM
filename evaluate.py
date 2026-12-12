import argparse
import json
import os
from datetime import datetime
from typing import Dict

import torch
import torch.distributed as dist
from data import collate_fn
from data.builder import DatasetBuilder
from model.loading import load_model
from utils.config import load_yaml, run_layout
from utils.eval_core import run_eval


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


def parse_args():
    p = argparse.ArgumentParser(description="PRISM benchmark evaluation")
    p.add_argument("--ckpt", type=str, required=True,
                   help="Training run directory")
    p.add_argument("--datasets_config", type=str, default=None,
                   help="Override the saved dataset configuration")

    p.add_argument("--datasets", nargs="+", default=None,
                   help="Evaluate only these dataset names")
    p.add_argument("--splits", nargs="+", default=None,
                   help="Use the same splits for all selected datasets")

    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=16)
    p.add_argument("--max_new_tokens", type=int, default=256)

    return p.parse_args()
def main():
    args = parse_args()
    rank, world_size = setup_dist()

    model, processor, seg_token_idx, data_cfg = load_model(
        args.ckpt, torch.device("cuda", torch.cuda.current_device()),
    )
    pad_token_id = processor.tokenizer.pad_token_id or 0

    ds_cfg_path = args.datasets_config or str(run_layout(args.ckpt).datasets_config)
    if rank == 0: print(f"Datasets config: {ds_cfg_path}")
    datasets_cfg = load_yaml(ds_cfg_path)

    builder = DatasetBuilder(
        processor=processor,
        mask_size=data_cfg["mask_size"],
        seg_token_idx=seg_token_idx,
        cnn_input_size=data_cfg["cnn_input_size"],
    )
    eval_datasets = builder.eval(
        datasets_cfg,
        dataset_filter=args.datasets,
        splits_override=args.splits,
    )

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
                  f"P@0.5/0.7/0.9={metrics['p_at_05']:.3f}/"
                  f"{metrics['p_at_07']:.3f}/{metrics['p_at_09']:.3f}  "
                  f"[SEG]={metrics['seg_rate']:.3f}  n={metrics['n_samples']}  "
                  f"time={metrics['elapsed']:.0f}s")

    if rank != 0:
        cleanup_dist()
        return

    print(f"\n{'=' * 60}\n  PRISM Evaluation Results")
    print(f"  Run dir: {args.ckpt}")
    print(f"  mask_size={data_cfg['mask_size']}  batch_size={args.batch_size}  "
          f"world_size={world_size}")
    print(f"{'=' * 60}")
    for (d, s), m in results.items():
        print(f"  {d:<14s} {s:<8s}  cIoU={m['ciou']:.4f}  gIoU={m['giou']:.4f}  "
              f"P@0.9={m['p_at_09']:.3f}")

    layout = run_layout(args.ckpt)
    eval_dir = layout.eval_dir
    eval_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = eval_dir / f"eval_{ts}.json"
    latest_path = eval_dir / "latest.json"

    json_data = {
        "timestamp": ts,
        "run_dir": str(layout.root),
        "checkpoint": str(layout.best_ckpt),
        "mask_size": data_cfg["mask_size"],
        "batch_size": args.batch_size,
        "world_size": world_size,
        "results": {
            f"{d}/{s}": {
                "ciou": round(m["ciou"], 6),
                "giou": round(m["giou"], 6),
                "p_at_05": round(m["p_at_05"], 6),
                "p_at_07": round(m["p_at_07"], 6),
                "p_at_09": round(m["p_at_09"], 6),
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

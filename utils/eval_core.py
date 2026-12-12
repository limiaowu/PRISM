"""Shard samples without padding and reduce intersection and union globally."""

import time
from tqdm import tqdm
from typing import Dict

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler

from data.base import IGNORE_INDEX
from utils.dist import is_main as _is_main


class DistributedEvalSampler(Sampler):
    """Shard evaluation without padding or duplicating tail samples."""

    def __init__(self, dataset, num_replicas: int, rank: int):
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank

    def __iter__(self):
        return iter(range(self.rank, len(self.dataset), self.num_replicas))

    def __len__(self):
        remaining = len(self.dataset) - self.rank
        return max(0, (remaining + self.num_replicas - 1) // self.num_replicas)


@torch.no_grad()
def run_eval(
        model,
        dataset,
        collate_fn,
        mask_size: int,
        batch_size: int,
        pad_token_id: int,
        tokenizer,
        num_workers: int = 4,
        max_new_tokens: int = 32,
        desc: str = "",
        show_progress: bool = True,
) -> Dict[str, float]:
    """Evaluate generated masks at the supervision resolution, excluding void pixels."""

    device = model.get_main_device()
    distributed = dist.is_available() and dist.is_initialized()

    if distributed:
        sampler = DistributedEvalSampler(
            dataset, num_replicas=dist.get_world_size(), rank=dist.get_rank(),
        )
        loader = DataLoader(
            dataset, batch_size=batch_size, sampler=sampler,
            num_workers=num_workers, pin_memory=True,
            collate_fn=lambda b: collate_fn(b, pad_token_id=pad_token_id),
        )
    else:
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=True,
            collate_fn=lambda b: collate_fn(b, pad_token_id=pad_token_id),
            drop_last=False,
        )

    total_inter = torch.tensor(0.0, device=device)
    total_union = torch.tensor(0.0, device=device)
    total_giou = torch.tensor(0.0, device=device)
    precision_thresholds = (0.5, 0.7, 0.9)
    total_precision = torch.zeros(len(precision_thresholds), device=device)
    total_seg = 0
    total_samples = 0
    t0 = time.time()

    iter_loader = (
        tqdm(loader, desc=desc or "[Eval]", dynamic_ncols=True,
             disable=not (show_progress and _is_main()))
    )

    for batch in iter_loader:
        mm_ttids = batch.get("mm_token_type_ids")
        outputs = model.generate(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            pixel_values=batch["pixel_values"].to(device),
            image_grid_thw=batch["image_grid_thw"].to(device),
            raw_image=batch["raw_image"].to(device),
            mm_token_type_ids=mm_ttids.to(device) if mm_ttids is not None else None,
            mask_target_size=(mask_size, mask_size),
            max_new_tokens=max_new_tokens,
            tokenizer=tokenizer,
        )

        pred = (torch.sigmoid(outputs["pred_masks"].float()) > 0.5).float()
        gt = batch["gt_masks"].to(device).float()
        if gt.shape[-2:] != pred.shape[-2:]:
            gt = F.interpolate(
                gt.unsqueeze(1), size=pred.shape[-2:], mode="nearest",
            ).squeeze(1)

        valid = (gt != IGNORE_INDEX)
        tgt = ((gt > 0) & valid).float()
        pred = pred * valid.float()

        total_inter += (pred * tgt).sum()
        total_union += ((pred + tgt) > 0).float().sum()
        for i in range(pred.shape[0]):
            inter_i = (pred[i] * tgt[i]).sum()
            union_i = ((pred[i] + tgt[i]) > 0).float().sum()
            iou_i = inter_i / (union_i + 1e-6)
            total_giou += iou_i
            for threshold_index, threshold in enumerate(precision_thresholds):
                total_precision[threshold_index] += (iou_i >= threshold).float()
        total_seg += sum(outputs["seg_found"])
        total_samples += pred.shape[0]

        if show_progress and _is_main():
            sps = total_samples / max(time.time() - t0, 1e-6)
            iter_loader.set_postfix(
                cIoU=f"{(total_inter / (total_union + 1e-6)).item():.4f}",
                gIoU=f"{(total_giou / max(total_samples, 1)).item():.4f}",
                seg=f"{total_seg}/{total_samples}",
                sps=f"{sps:.2f}",
            )

    if distributed:
        dist.all_reduce(total_inter, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_union, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_giou, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_precision, op=dist.ReduceOp.SUM)
        seg_t = torch.tensor([total_seg, total_samples], dtype=torch.long, device=device)
        dist.all_reduce(seg_t, op=dist.ReduceOp.SUM)
        total_seg, total_samples = seg_t[0].item(), seg_t[1].item()

    elapsed = time.time() - t0
    return {
        "ciou":      (total_inter / (total_union + 1e-6)).item(),
        "giou":      (total_giou / max(total_samples, 1)).item(),
        "p_at_05":   (total_precision[0] / max(total_samples, 1)).item(),
        "p_at_07":   (total_precision[1] / max(total_samples, 1)).item(),
        "p_at_09":   (total_precision[2] / max(total_samples, 1)).item(),
        "n_samples": total_samples,
        "seg_rate":  total_seg / max(total_samples, 1),
        "elapsed":   elapsed,
    }

# =============================================================================
# utils/eval_core.py
# 单一评估核心函数，train.py 和 evaluate.py 共用.
# 自动适配单卡 / 多卡（DistributedSampler + all_reduce 汇总）.
# =============================================================================
import os
import time
from typing import Dict

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, DistributedSampler


def _is_main() -> bool:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank() == 0
    return int(os.environ.get("LOCAL_RANK", 0)) == 0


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
    """
    在 dataset 上跑全量评估，返回 {ciou, giou, n_samples, seg_rate, elapsed}.

    Args:
        model         : 已 unwrap、已 .eval() 的 QSegModel
        dataset       : 任意 ReferringSegBase 子类
        collate_fn    : data.collate_fn（外层注入以避免循环依赖）
        mask_size     : 推理 / GT 对比时的统一分辨率
        batch_size    : 推理 batch 大小
        pad_token_id  : tokenizer 的 pad token
        tokenizer     : 用于 generate 时的 eos / pad 配置
        num_workers   : DataLoader workers 数
        max_new_tokens: generate 上限
        desc          : tqdm 描述
        show_progress : 是否显示 tqdm 进度条

    Returns:
        {
            "ciou":      float,
            "giou":      float,
            "n_samples": int,
            "seg_rate":  float,
            "elapsed":   float (秒),
        }
    """
    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = None

    device = model.get_main_device()
    distributed = dist.is_available() and dist.is_initialized()

    if distributed:
        sampler = DistributedSampler(
            dataset, num_replicas=dist.get_world_size(),
            rank=dist.get_rank(), shuffle=False, drop_last=False,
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
    total_seg = 0
    total_samples = 0
    t0 = time.time()

    iter_loader = (
        tqdm(loader, desc=desc or "[Eval]", dynamic_ncols=True,
             disable=not (show_progress and _is_main()))
        if tqdm is not None else loader
    )

    for batch in iter_loader:
        mm_ttids = batch.get("mm_token_type_ids")
        outputs = model.generate_with_mask(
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

        total_inter += (pred * gt).sum()
        total_union += ((pred + gt) > 0).float().sum()
        for i in range(pred.shape[0]):
            inter_i = (pred[i] * gt[i]).sum()
            union_i = ((pred[i] + gt[i]) > 0).float().sum()
            total_giou += inter_i / (union_i + 1e-6)
        total_seg += sum(outputs["seg_found"])
        total_samples += pred.shape[0]

        if tqdm is not None and show_progress and _is_main():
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
        seg_t = torch.tensor([total_seg, total_samples], dtype=torch.long, device=device)
        dist.all_reduce(seg_t, op=dist.ReduceOp.SUM)
        total_seg, total_samples = seg_t[0].item(), seg_t[1].item()

    elapsed = time.time() - t0
    return {
        "ciou":      (total_inter / (total_union + 1e-6)).item(),
        "giou":      (total_giou / max(total_samples, 1)).item(),
        "n_samples": total_samples,
        "seg_rate":  total_seg / max(total_samples, 1),
        "elapsed":   elapsed,
    }

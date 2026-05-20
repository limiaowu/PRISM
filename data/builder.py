# =============================================================================
# data/builder.py
# 高层数据集装配函数. train.py / evaluate.py 通过这里组装多数据集.
#
# Qwen3-VL-Seg 风格: bbox + raw_image 始终启用 (无开关).
# =============================================================================
from typing import Dict, Optional

from torch.utils.data import Dataset

from .mixed import MixedDataset
from .reasoning_seg import ReasoningSegDataset
from .refcoco import RefCOCODataset


def _shared(
        processor, image_size, mask_size, seg_token_idx, for_generation,
        raw_image_size=512,
):
    return dict(
        processor=processor,
        image_size=image_size,
        mask_size=mask_size,
        seg_token_idx=seg_token_idx,
        for_generation=for_generation,
        raw_image_size=raw_image_size,
    )


def build_train_dataset(
        processor,
        image_size: int = 1024,
        mask_size: int = 1024,
        seg_token_idx: Optional[int] = None,
        refcoco: Optional[Dict] = None,
        reasoning_seg: Optional[Dict] = None,
        raw_image_size: int = 512,
) -> Dataset:
    """
    refcoco dict 字段:
        root, image_root, names: 默认 [refcoco, refcoco+, refcocog], weight: 默认 1.0
    reasoning_seg dict 字段:
        root, weight: 默认 1.0
    """
    parts, weights = [], []
    shared = _shared(
        processor, image_size, mask_size, seg_token_idx,
        for_generation=False, raw_image_size=raw_image_size,
    )

    if refcoco:
        parts.append(RefCOCODataset(
            refcoco_root=refcoco["root"],
            coco_image_root=refcoco["image_root"],
            dataset_names=refcoco.get("names", ["refcoco", "refcoco+", "refcocog"]),
            split="train",
            **shared,
        ))
        weights.append(float(refcoco.get("weight", 1.0)))

    if reasoning_seg:
        parts.append(ReasoningSegDataset(
            root=reasoning_seg["root"], split="train", **shared,
        ))
        weights.append(float(reasoning_seg.get("weight", 1.0)))

    if not parts:
        raise ValueError("build_train_dataset: 至少需要启用一个数据集")
    if len(parts) == 1 and weights[0] == 1.0:
        return parts[0]
    return MixedDataset(parts, weights)


def build_val_datasets(
        processor,
        image_size: int = 1024,
        mask_size: int = 1024,
        seg_token_idx: Optional[int] = None,
        refcoco: Optional[Dict] = None,
        reasoning_seg: Optional[Dict] = None,
        raw_image_size: int = 512,
) -> Dict[str, Dataset]:
    """
    返回 {name → Dataset} 字典. 训练时验证可取其中一个, 离线评估遍历全部.
    """
    out: Dict[str, Dataset] = {}
    shared = _shared(
        processor, image_size, mask_size, seg_token_idx,
        for_generation=True, raw_image_size=raw_image_size,
    )

    if refcoco:
        names = refcoco.get("names", ["refcoco"])
        splits = refcoco.get("splits", ["val"])
        for name in names:
            for split in splits:
                ds = RefCOCODataset(
                    refcoco_root=refcoco["root"],
                    coco_image_root=refcoco["image_root"],
                    dataset_names=[name],
                    split=split,
                    **shared,
                )
                if len(ds) > 0:
                    out[f"{name}/{split}"] = ds

    if reasoning_seg:
        splits = reasoning_seg.get("splits", ["val"])
        for split in splits:
            ds = ReasoningSegDataset(
                root=reasoning_seg["root"], split=split, **shared,
            )
            if len(ds) > 0:
                out[f"reasoning_seg/{split}"] = ds

    return out

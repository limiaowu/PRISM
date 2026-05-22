# =============================================================================
# data/builder.py
# 装配训练 / 验证 / 评估数据集. 单一数据源: configs/datasets.yaml.
#
# 用法:
#   datasets_cfg = load_yaml("configs/datasets.yaml")
#   train_ds  = build_train_dataset(datasets_cfg, processor, image_size, ...)
#   val_ds    = build_val_dataset(datasets_cfg, processor, ...)   # in-training, concat
#   eval_dict = build_eval_datasets(datasets_cfg, processor, ...) # 离线, per-split
#   sample_ds = build_sample_dataset(datasets_cfg, "refcoco", "val", ...) # infer
#
# yaml 字段的 class 决定走哪个 Python 类 (查 DATASET_CLASSES 表),
# 其余非角色字段 (排除 class/train/oversampling/val/eval) 直接透传给类构造函数.
# 因此 yaml 字段名 == 类 __init__ kwarg 名, 无翻译层.
#
# 新增数据集:
#   - 同 class: yaml 加一个 block 即可
#   - 新 class: 在下方 DATASET_CLASSES 加注册行 + 定义新 Dataset 子类
# =============================================================================
from typing import Any, Dict, List, Optional

from torch.utils.data import ConcatDataset, Dataset

from .mixed import MixedDataset
from .reasoning_seg import ReasoningSegDataset
from .refcoco import RefCOCODataset

# yaml 里 `class:` 字段 → Python 类. 新 class 在这里加一行.
DATASET_CLASSES: Dict[str, type] = {
    "refcoco":       RefCOCODataset,
    "reasoning_seg": ReasoningSegDataset,
}

# 这些 key 是 builder 自用的角色/调度字段, 不透传给 dataset 构造函数.
_ROLE_FIELDS = frozenset({"class", "train", "oversampling", "val", "eval"})


def _shared_kwargs(
        processor, image_size, mask_size, seg_token_idx,
        for_generation, raw_image_size,
) -> Dict[str, Any]:
    return dict(
        processor=processor,
        image_size=image_size,
        mask_size=mask_size,
        seg_token_idx=seg_token_idx,
        for_generation=for_generation,
        raw_image_size=raw_image_size,
    )


def _build_one(
        name: str,
        entry: Dict[str, Any],
        split: str,
        shared: Dict[str, Any],
) -> Optional[Dataset]:
    """根据 entry 装配单个 (name, split) 数据集; 样本为 0 时返回 None."""
    class_name = entry.get("class")
    cls = DATASET_CLASSES.get(class_name)
    if cls is None:
        raise ValueError(
            f"Unknown dataset class {class_name!r} for {name!r}. "
            f"Available classes: {list(DATASET_CLASSES)}"
        )
    init_kwargs = {k: v for k, v in entry.items() if k not in _ROLE_FIELDS}
    ds = cls(**init_kwargs, split=split, **shared)
    return ds if len(ds) > 0 else None


# ─────────────────────────────────────────────────────────────────────────────
# 训练集
# ─────────────────────────────────────────────────────────────────────────────

def build_train_dataset(
        datasets_cfg: Dict[str, Any],
        processor,
        image_size: int,
        mask_size: int,
        seg_token_idx: Optional[int],
        raw_image_size: int,
) -> Dataset:
    """
    扫描 datasets.yaml 中所有 train 非空的 dataset, 按 oversampling 混合.

    单个数据集 + weight=1.0 → 直接返回 (无 MixedDataset 开销).
    多个 → MixedDataset 按权重过采样.
    """
    shared = _shared_kwargs(
        processor, image_size, mask_size, seg_token_idx,
        for_generation=False, raw_image_size=raw_image_size,
    )
    parts: List[Dataset] = []
    oversampling_list: List[float] = []
    for name, entry in datasets_cfg.items():
        train_splits = entry.get("train") or []
        if not train_splits:
            continue
        weight = float(entry.get("oversampling", 1.0))
        for split in train_splits:
            ds = _build_one(name, entry, split, shared)
            if ds is not None:
                parts.append(ds)
                oversampling_list.append(weight)

    if not parts:
        raise ValueError(
            "build_train_dataset: 没有任何 dataset 配置了非空 train. "
            "请在 datasets.yaml 中至少给一个 dataset 配 `train: [<split>]`."
        )
    if len(parts) == 1 and oversampling_list[0] == 1.0:
        return parts[0]
    return MixedDataset(parts, oversampling_list)


# ─────────────────────────────────────────────────────────────────────────────
# In-training 验证集 (concat 成一个)
# ─────────────────────────────────────────────────────────────────────────────

def build_val_dataset(
        datasets_cfg: Dict[str, Any],
        processor,
        image_size: int,
        mask_size: int,
        seg_token_idx: Optional[int],
        raw_image_size: int,
) -> Optional[Dataset]:
    """
    扫描 datasets.yaml 中所有 val 非空的 dataset, 拼成单个 ConcatDataset 给
    in-training eval 用 (评估为单一 cIoU/gIoU; 不区分来源 dataset).

    所有 val 都空时返回 None, 调用方据此关闭 in-training eval.
    """
    shared = _shared_kwargs(
        processor, image_size, mask_size, seg_token_idx,
        for_generation=True, raw_image_size=raw_image_size,
    )
    parts: List[Dataset] = []
    for name, entry in datasets_cfg.items():
        val_splits = entry.get("val") or []
        for split in val_splits:
            ds = _build_one(name, entry, split, shared)
            if ds is not None:
                parts.append(ds)

    if not parts:
        return None
    if len(parts) == 1:
        return parts[0]
    return ConcatDataset(parts)


# ─────────────────────────────────────────────────────────────────────────────
# 离线评估 (per-split 单独评估)
# ─────────────────────────────────────────────────────────────────────────────

def build_eval_datasets(
        datasets_cfg: Dict[str, Any],
        processor,
        image_size: int,
        mask_size: int,
        seg_token_idx: Optional[int],
        raw_image_size: int,
        dataset_filter: Optional[List[str]] = None,
        splits_override: Optional[List[str]] = None,
) -> Dict[str, Dataset]:
    """
    evaluate.py 用. 按每个 dataset 的 eval 字段展开 (name, split) 列表, 单独评估.

    Args:
        dataset_filter  : 只评估这几个 dataset (None = 所有有非空 eval 的 dataset)
        splits_override : 覆盖每个 dataset 的 eval 字段, 强制用这份 splits
    """
    shared = _shared_kwargs(
        processor, image_size, mask_size, seg_token_idx,
        for_generation=True, raw_image_size=raw_image_size,
    )
    out: Dict[str, Dataset] = {}
    for name, entry in datasets_cfg.items():
        if dataset_filter is not None and name not in dataset_filter:
            continue
        splits = (splits_override
                  if splits_override is not None
                  else (entry.get("eval") or []))
        for split in splits:
            ds = _build_one(name, entry, split, shared)
            if ds is not None:
                out[f"{name}/{split}"] = ds
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 单数据集装配 (infer.py 抽样模式用)
# ─────────────────────────────────────────────────────────────────────────────

def build_sample_dataset(
        datasets_cfg: Dict[str, Any],
        dataset_name: str,
        split: str,
        processor,
        image_size: int,
        mask_size: int,
        seg_token_idx: Optional[int],
        raw_image_size: int,
) -> Optional[Dataset]:
    """装配单个 (name, split) 数据集, 用于 infer.py 随机抽样模式."""
    if dataset_name not in datasets_cfg:
        raise KeyError(
            f"Dataset {dataset_name!r} not in datasets.yaml. "
            f"Available: {list(datasets_cfg.keys())}"
        )
    shared = _shared_kwargs(
        processor, image_size, mask_size, seg_token_idx,
        for_generation=True, raw_image_size=raw_image_size,
    )
    return _build_one(dataset_name, datasets_cfg[dataset_name], split, shared)

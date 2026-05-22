# =============================================================================
# data/__init__.py — 对外统一入口
# =============================================================================
from .base import SEG_TOKEN, ReferringSegBase
from .builder import (
    DATASET_CLASSES,
    build_eval_datasets,
    build_sample_dataset,
    build_train_dataset,
    build_val_dataset,
)
from .collator import collate_fn
from .mixed import MixedDataset
from .reasoning_seg import ReasoningSegDataset
from .refcoco import RefCOCODataset

__all__ = [
    "SEG_TOKEN",
    "ReferringSegBase",
    "RefCOCODataset",
    "ReasoningSegDataset",
    "MixedDataset",
    "DATASET_CLASSES",
    "build_train_dataset",
    "build_val_dataset",
    "build_eval_datasets",
    "build_sample_dataset",
    "collate_fn",
]

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from torch.utils.data import ConcatDataset, Dataset

from .mixed import MixedDataset
from .reasoning_seg import ReasoningSegDataset
from .refcoco import RefCOCODataset

DATASET_CLASSES: Dict[str, type] = {
    "refcoco":       RefCOCODataset,
    "reasoning_seg": ReasoningSegDataset,
}

_ROLE_FIELDS = frozenset({"class", "train", "oversampling", "val", "eval"})


@dataclass(frozen=True)
class DatasetBuilder:
    """Build splits with shared preprocessing settings."""

    processor: Any
    mask_size: int
    seg_token_idx: Optional[int]
    cnn_input_size: int

    def _one(
            self,
            name: str,
            entry: Dict[str, Any],
            split: str,
            *,
            for_generation: bool,
    ) -> Optional[Dataset]:
        """Construct a dataset for a single split."""
        class_name = entry.get("class")
        cls = DATASET_CLASSES.get(class_name)
        if cls is None:
            raise ValueError(
                f"Unknown dataset class {class_name!r} for {name!r}. "
                f"Available classes: {list(DATASET_CLASSES)}"
            )
        init_kwargs = {k: v for k, v in entry.items() if k not in _ROLE_FIELDS}
        ds = cls(
            **init_kwargs,
            split=split,
            for_generation=for_generation,
            processor=self.processor,
            mask_size=self.mask_size,
            seg_token_idx=self.seg_token_idx,
            cnn_input_size=self.cnn_input_size,
        )
        return ds if len(ds) > 0 else None

    def _collect(
            self,
            datasets_cfg: Dict[str, Any],
            role: str,
            *,
            for_generation: bool,
            dataset_filter: Optional[List[str]] = None,
            splits_override: Optional[List[str]] = None,
    ) -> List[Tuple[str, str, Dataset]]:
        """Resolve the requested role and split overrides."""
        out: List[Tuple[str, str, Dataset]] = []
        for name, entry in datasets_cfg.items():
            if dataset_filter is not None and name not in dataset_filter:
                continue
            splits = (splits_override
                      if splits_override is not None
                      else (entry.get(role) or []))
            for split in splits:
                ds = self._one(name, entry, split, for_generation=for_generation)
                if ds is not None:
                    out.append((name, split, ds))
        return out

    def train(self, datasets_cfg: Dict[str, Any]) -> Dataset:
        """Mix training sets at their configured sampling rates."""
        items = self._collect(datasets_cfg, "train", for_generation=False)
        if not items:
            raise ValueError(
                "No training samples. Check the train splits in datasets.yaml."
            )
        parts = [ds for _, _, ds in items]
        weights = [
            float(datasets_cfg[name].get("oversampling", 1.0))
            for name, _, _ in items
        ]
        if len(parts) == 1 and weights[0] == 1.0:
            return parts[0]
        return MixedDataset(parts, weights)

    def val(self, datasets_cfg: Dict[str, Any]) -> Optional[Dataset]:
        """Combine validation splits for checkpoint selection."""
        parts = [ds for _, _, ds in self._collect(datasets_cfg, "val",
                                                   for_generation=True)]
        if not parts:
            return None
        return parts[0] if len(parts) == 1 else ConcatDataset(parts)

    def eval(
            self,
            datasets_cfg: Dict[str, Any],
            *,
            dataset_filter: Optional[List[str]] = None,
            splits_override: Optional[List[str]] = None,
    ) -> Dict[str, Dataset]:
        """Keep benchmark splits separate."""
        items = self._collect(
            datasets_cfg, "eval", for_generation=True,
            dataset_filter=dataset_filter, splits_override=splits_override,
        )
        return {f"{name}/{split}": ds for name, split, ds in items}

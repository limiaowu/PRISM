# =============================================================================
# data/mixed.py
# 多数据集混合器，按指定权重拼接多个 Dataset.
#
# 示例（RefCOCO 1× + ReasoningSeg 5×，过采样到大致接近规模）:
#   MixedDataset(
#       datasets=[refcoco_ds, reasoning_ds],
#       weights=[1.0, 5.0],
#   )
# =============================================================================
import math
import os
import random
from typing import List, Optional

from torch.utils.data import Dataset


def _is_main() -> bool:
    import torch.distributed as _dist
    if _dist.is_available() and _dist.is_initialized():
        return _dist.get_rank() == 0
    return int(os.environ.get("LOCAL_RANK", 0)) == 0


class MixedDataset(Dataset):
    """
    将多个 Dataset 按权重拼接.

    每个 dataset 的样本数为 ceil(len(ds) × weight)，权重 > 1 时循环过采样.
    Trainer 后续会再 shuffle，这里的初始打乱仅为让不同数据集样本交错.
    """

    def __init__(
            self,
            datasets: List[Dataset],
            weights: Optional[List[float]] = None,
            seed: int = 42,
    ):
        assert len(datasets) > 0, "至少需要一个数据集"
        if weights is None:
            weights = [1.0] * len(datasets)
        assert len(datasets) == len(weights), "datasets 和 weights 长度须一致"

        self._datasets = datasets
        self._index_map: List[tuple] = []
        for ds_idx, (ds, w) in enumerate(zip(datasets, weights)):
            n = math.ceil(len(ds) * float(w))
            ds_len = len(ds)
            for i in range(n):
                self._index_map.append((ds_idx, i % ds_len))

        random.Random(seed).shuffle(self._index_map)

        if _is_main():
            parts = [f"{ds.__class__.__name__}×{w}" for ds, w in zip(datasets, weights)]
            print(f"[MixedDataset] {' + '.join(parts)} → total {len(self._index_map)} samples")

    def __len__(self) -> int:
        return len(self._index_map)

    def __getitem__(self, idx: int) -> dict:
        ds_idx, item_idx = self._index_map[idx]
        return self._datasets[ds_idx][item_idx]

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
import random
from typing import List, Optional

from torch.utils.data import Dataset

from utils.dist import is_main as _is_main


class MixedDataset(Dataset):
    """
    将多个 Dataset 按权重拼接.

    每个 dataset 的样本数为 ceil(len(ds) × weight)，权重 > 1 时循环过采样.
    Trainer 后续会再 shuffle，这里的初始打乱仅为让不同数据集样本交错.
    """

    def __init__(
            self,
            datasets: List[Dataset],
            oversampling_list: Optional[List[float]] = None,
            seed: int = 42,
    ):
        assert len(datasets) > 0, "At least one dataset is required."
        if oversampling_list is None:
            oversampling_list = [1.0] * len(datasets)
        assert len(datasets) == len(oversampling_list), "The lengths of datasets and weights must be consistent."

        self._datasets = datasets
        self._index_map: List[tuple] = []
        for ds_idx, (ds, w) in enumerate(zip(datasets, oversampling_list)):
            n = math.ceil(len(ds) * float(w))
            ds_len = len(ds)
            for i in range(n):
                self._index_map.append((ds_idx, i % ds_len))

        random.Random(seed).shuffle(self._index_map)

        if _is_main():
            parts = [f"{ds.__class__.__name__}×{w}" for ds, w in zip(datasets, oversampling_list)]
            print(f"[MixedDataset] {' + '.join(parts)} → total {len(self._index_map)} samples")

    def __len__(self) -> int:
        return len(self._index_map)

    def __getitem__(self, idx: int) -> dict:
        ds_idx, item_idx = self._index_map[idx]
        return self._datasets[ds_idx][item_idx]

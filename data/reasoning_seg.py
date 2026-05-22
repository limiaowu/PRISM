# =============================================================================
# data/reasoning_seg.py
# LISA ReasoningSeg 数据集.
#
# 目录结构:
#   root/{train,val,test}/image_*.jpg + image_*.json
#
# JSON 字段:
#   "text":        str 或 [str, ...]
#   "is_sentence": bool
#   "shapes":      [{"label": "target"/"ignore", "shape_type": "polygon",
#                    "points": [[x,y], ...]}, ...]
# =============================================================================
import json
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from utils.dist import is_main as _is_main
from .base import ReferringSegBase


class ReasoningSegDataset(ReferringSegBase):
    """LISA ReasoningSeg 数据集."""

    def __init__(
            self,
            data_root: str,
            split: str = "train",
            **base_kwargs,
    ):
        super().__init__(**base_kwargs)
        self.data_root = data_root
        self.split = split
        self._load_samples()

        if _is_main():
            mode = "generation" if self.for_generation else "training"
            print(f"[ReasoningSeg] split={split} mode={mode}: {len(self.samples)} samples")

    def _load_samples(self):
        split_dir = Path(self.data_root) / self.split
        if not split_dir.is_dir():
            if _is_main():
                print(f"[ReasoningSeg] dir not found: {split_dir}")
            return

        for json_path in sorted(split_dir.glob("*.json")):
            img_path = json_path.with_suffix(".jpg")
            if not img_path.exists():
                continue
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    ann = json.load(f)
            except Exception:
                continue

            shapes = ann.get("shapes", [])
            if not any(s.get("label") == "target" for s in shapes):
                continue
            texts = ann.get("text", [])
            if isinstance(texts, str):
                texts = [texts]
            if not texts:
                continue

            self.samples.append({
                "image_path": str(img_path),
                "texts":      texts,
                "shapes":     shapes,
            })

    # ── 基类接口 ───────────────────────────────────────────────────────────

    def _build_sample(self, idx: int) -> dict:
        raw = self.samples[idx]

        # 仅读图像尺寸（PIL 的 .size 只解析 header，不解码像素）
        with Image.open(raw["image_path"]) as img:
            w, h = img.size

        gt_mask = np.zeros((h, w), dtype=np.uint8)
        for shape in raw["shapes"]:
            if shape.get("label") != "target":
                continue
            pts = np.array(shape["points"], dtype=np.int32).reshape(-1, 2)
            cv2.fillPoly(gt_mask, [pts], 1)

        # ReasoningSeg 的文本本身就是 query，不再套模板
        question = random.choice(raw["texts"])

        return {
            "image_path": raw["image_path"],
            "question":   question,
            "answer":     "",   # 由 base 根据 bbox 重写, 此处占位
            "gt_mask":    gt_mask,
        }

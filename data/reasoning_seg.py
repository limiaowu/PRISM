import json
import random
from pathlib import Path

import cv2
import numpy as np

from utils.dist import is_main as _is_main
from utils.image_io import exif_size
from .base import IGNORE_INDEX, ReferringSegBase
from .prompts import QUESTION_TEMPLATES, SENTENCE_TEMPLATES


class ReasoningSegDataset(ReferringSegBase):
    """Load ReasonSeg images and polygon annotations."""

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
            raise FileNotFoundError(split_dir)

        for json_path in sorted(split_dir.glob("*.json")):
            img_path = json_path.with_suffix(".jpg")
            with open(json_path, "r", encoding="utf-8") as f:
                ann = json.load(f)

            shapes = ann.get("shapes", [])
            if not any(s.get("label") == "target" for s in shapes):
                continue
            texts = ann.get("text", [])
            if isinstance(texts, str):
                texts = [texts]
            if not texts:
                continue

            self.samples.append({
                "image_path":  str(img_path),
                "texts":       texts,
                "shapes":      shapes,
                "is_sentence": bool(ann.get("is_sentence", False)),
            })

    @staticmethod
    def _render_mask(shapes, h: int, w: int) -> np.ndarray:
        """Draw large polygons first so smaller ignore regions remain void (255)."""
        polys = []
        for s in shapes:
            label = str(s.get("label", "")).lower()
            if "flag" == label:
                continue
            pts = np.array(s["points"], dtype=np.int32).reshape(1, -1, 2)
            tmp = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(tmp, pts, 1)
            polys.append((int(tmp.sum()), pts, IGNORE_INDEX if "ignore" in label else 1))

        mask = np.zeros((h, w), dtype=np.uint8)
        for _, pts, value in sorted(polys, key=lambda x: x[0], reverse=True):
            cv2.polylines(mask, pts, isClosed=True, color=value, thickness=1)
            cv2.fillPoly(mask, pts, value)
        return mask

    def _build_sample(self, idx: int) -> dict:
        raw = self.samples[idx]

        w, h = exif_size(raw["image_path"])

        mask = self._render_mask(raw["shapes"], h, w)
        if self.for_generation:
            gt_mask = mask
        else:
            gt_mask = (mask == 1).astype(np.uint8)

        text = random.choice(raw["texts"]).strip()
        pool = SENTENCE_TEMPLATES if raw["is_sentence"] else QUESTION_TEMPLATES
        question = random.choice(pool).format(description=text)

        return {
            "image_path": raw["image_path"],
            "question":   question,
            "answer":     "",
            "gt_mask":    gt_mask,
        }

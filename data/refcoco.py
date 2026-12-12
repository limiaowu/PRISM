import json
import os
import pickle
import random

import cv2
import numpy as np
from pycocotools import mask as mask_utils

from utils.dist import is_main as _is_main
from .base import ReferringSegBase
from .prompts import QUESTION_TEMPLATES

_VALID_SPLIT_BY = ("unc", "umd", "google")


class RefCOCODataset(ReferringSegBase):
    """Load a REFER split and its COCO instance masks."""

    def __init__(
            self,
            refcoco_path: str,
            image_root: str,
            split: str = "train",
            split_by: str = "unc",
            **base_kwargs,
    ):
        super().__init__(**base_kwargs)
        self.refcoco_path = refcoco_path
        self.image_root = image_root
        self.split = split
        if split_by not in _VALID_SPLIT_BY:
            raise ValueError(
                f"Unsupported split_by={split_by!r}; expected one of {_VALID_SPLIT_BY}."
            )
        self.split_by = split_by
        self.name = os.path.basename(refcoco_path.rstrip("/\\")) or refcoco_path

        self._load(split)

        if _is_main():
            mode = "generation" if self.for_generation else "training"
            print(f"[RefCOCO] {self.name}/{split} (split_by={split_by}) "
                  f"mode={mode}: {len(self.samples)} samples")

    def _load(self, split: str):
        refs_file = os.path.join(self.refcoco_path, f"refs({self.split_by}).p")

        with open(refs_file, "rb") as f:
            refs = pickle.load(f)
        with open(os.path.join(self.refcoco_path, "instances.json"), "r") as f:
            instances = json.load(f)

        ann_map = {ann["id"]: ann for ann in instances["annotations"]}
        img_map = {img["id"]: img for img in instances["images"]}

        for ref in refs:
            if ref["split"] != split:
                continue
            ann = ann_map.get(ref["ann_id"])
            img_info = img_map.get(ref["image_id"])
            if ann is None or img_info is None:
                continue
            for sent in ref["sentences"]:
                self.samples.append({
                    "image_path":   os.path.join(self.image_root, img_info["file_name"]),
                    "description":  sent["sent"].strip(),
                    "segmentation": ann["segmentation"],
                    "image_h":      img_info["height"],
                    "image_w":      img_info["width"],
                })

    def _build_sample(self, idx: int) -> dict:
        raw = self.samples[idx]
        h, w = raw["image_h"], raw["image_w"]

        seg = raw["segmentation"]
        gt_mask = np.zeros((h, w), dtype=np.uint8)
        if isinstance(seg, list):
            for poly in seg:
                pts = np.array(poly, dtype=np.int32).reshape(-1, 2)
                cv2.fillPoly(gt_mask, [pts], 1)
        elif isinstance(seg, dict):
            rle = seg
            if isinstance(rle.get("counts"), list):
                rle = mask_utils.frPyObjects(rle, h, w)
            gt_mask = mask_utils.decode(rle).astype(np.uint8)

        question = random.choice(QUESTION_TEMPLATES).format(description=raw["description"])

        return {
            "image_path": raw["image_path"],
            "question":   question,
            "answer":     "",
            "gt_mask":    gt_mask,
        }

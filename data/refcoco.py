# =============================================================================
# data/refcoco.py
# RefCOCO / RefCOCO+ / RefCOCOg 数据集（三个共用同一格式，合并加载）.
#
# 目录结构:
#   refcoco_root/
#     refcoco/   refs(unc).p   instances.json
#     refcoco+/  refs(unc).p   instances.json
#     refcocog/  refs(umd).p   instances.json
#   coco_image_root/    ← COCO 2014 train images
# =============================================================================
import json
import os
import pickle
import random
from typing import List, Optional

import cv2
import numpy as np
from pycocotools import mask as mask_utils

from .base import ReferringSegBase, _is_main
from .prompts import QUESTION_TEMPLATES

# refs 文件可能的命名（不同 split 标注源）
_REFS_FILE_CANDIDATES = ["refs(unc).p", "refs(umd).p", "refs(google).p"]


class RefCOCODataset(ReferringSegBase):
    """RefCOCO 系列加载器（refcoco / refcoco+ / refcocog 任选组合）."""

    def __init__(
            self,
            refcoco_root: str,
            coco_image_root: str,
            dataset_names: Optional[List[str]] = None,
            split: str = "train",
            **base_kwargs,
    ):
        super().__init__(**base_kwargs)
        if dataset_names is None:
            dataset_names = ["refcoco", "refcoco+", "refcocog"]

        for name in dataset_names:
            self._load_one(refcoco_root, coco_image_root, name, split)

        if _is_main():
            mode = "generation" if self.for_generation else "training"
            print(f"[RefCOCO] split={split} mode={mode}: {len(self.samples)} samples "
                  f"from {dataset_names}")

    def _load_one(self, root: str, image_root: str, name: str, split: str):
        try:
            dataset_dir = os.path.join(root, name)
            refs_file = None
            for cand in _REFS_FILE_CANDIDATES:
                p = os.path.join(dataset_dir, cand)
                if os.path.exists(p):
                    refs_file = p
                    break
            if refs_file is None:
                if _is_main():
                    print(f"[RefCOCO] {name}: refs file not found, skipping")
                return

            with open(refs_file, "rb") as f:
                refs = pickle.load(f)
            with open(os.path.join(dataset_dir, "instances.json"), "r") as f:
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
                        "image_path":   os.path.join(image_root, img_info["file_name"]),
                        "description":  sent["sent"].strip(),
                        "segmentation": ann["segmentation"],
                        "image_h":      img_info["height"],
                        "image_w":      img_info["width"],
                    })
        except Exception as e:
            if _is_main():
                print(f"[RefCOCO] Failed to load {name}: {e}")

    # ── 基类接口 ───────────────────────────────────────────────────────────

    def _build_sample(self, idx: int) -> dict:
        raw = self.samples[idx]
        h, w = raw["image_h"], raw["image_w"]

        # 解码 COCO segmentation 为原图分辨率 binary mask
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
            "answer":     "",   # 由 base 根据 bbox 重写, 此处占位
            "gt_mask":    gt_mask,
        }

# =============================================================================
# data/refcoco.py
# RefCOCO / RefCOCO+ / RefCOCOg 数据集 (三者目录结构同构).
#
# 每个 dataset 单独实例化, 由 builder 按 configs/datasets.yaml 装配:
#     refcoco_path/   refs(unc).p / refs(umd).p / refs(google).p
#                     instances.json
#     image_root/     COCO 2014 train 图像目录
# =============================================================================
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

# refs 文件可能的命名（不同 split 标注源）
_REFS_FILE_CANDIDATES = ["refs(unc).p", "refs(umd).p", "refs(google).p"]


class RefCOCODataset(ReferringSegBase):
    """单个 RefCOCO 系列数据集 (refcoco / refcoco+ / refcocog 任一)."""

    def __init__(
            self,
            refcoco_path: str,
            image_root: str,
            split: str = "train",
            **base_kwargs,
    ):
        super().__init__(**base_kwargs)
        self.refcoco_path = refcoco_path
        self.image_root = image_root
        self.split = split
        self.name = os.path.basename(refcoco_path.rstrip("/\\")) or refcoco_path

        self._load(split)

        if _is_main():
            mode = "generation" if self.for_generation else "training"
            print(f"[RefCOCO] {self.name}/{split} mode={mode}: {len(self.samples)} samples")

    def _load(self, split: str):
        try:
            refs_file = None
            for cand in _REFS_FILE_CANDIDATES:
                p = os.path.join(self.refcoco_path, cand)
                if os.path.exists(p):
                    refs_file = p
                    break
            if refs_file is None:
                if _is_main():
                    print(f"[RefCOCO] {self.name}: refs file not found in {self.refcoco_path}")
                return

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
        except Exception as e:
            if _is_main():
                print(f"[RefCOCO] Failed to load {self.name}: {e}")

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

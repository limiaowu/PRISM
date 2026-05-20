# =============================================================================
# data/base.py
# 所有指代/推理分割数据集的抽象基类.
#
# 子类只需实现 _build_sample(idx) 返回:
#     {
#         "image_path": str,
#         "question":   str,                    # user 完整 query 文本（已套模板）
#         "answer":     str,                    # assistant 回答（含 [SEG]）
#         "gt_mask":    np.ndarray (H, W) uint8, # 原图 binary mask
#     }
#
# 基类处理:
#   - 图像加载 + processor (Qwen smart_resize 保比例)
#   - GT mask resize 到 mask_size × mask_size
#   - chat template + labels（only assistant content tokens 参与 LM loss）
#   - mm_token_type_ids 透传（M-RoPE 必需）
#   - bbox 计算: 从 resize 后 GT mask 算 bbox, 同时注入 answer 文本 +
#     输出 bbox_norm 字段, 供 BoxGuidedMaskDecoder 的 box prior / spatial gate
#   - raw_image: 输出 (3, raw_image_size, raw_image_size) 拉伸后的图像 tensor,
#     供 CNNStem 提取浅层细节特征
# =============================================================================
import os
import random
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .prompts import ANSWER_TEMPLATES

SEG_TOKEN = "[SEG]"

# Qwen-VL 风格的 bbox 坐标空间: 整数 [0, BBOX_COORD_SCALE]
BBOX_COORD_SCALE = 1000


def _is_main() -> bool:
    import torch.distributed as _dist
    if _dist.is_available() and _dist.is_initialized():
        return _dist.get_rank() == 0
    return int(os.environ.get("LOCAL_RANK", 0)) == 0


class ReferringSegBase(Dataset):
    """
    所有指代分割数据集的抽象基类 (Qwen3-VL-Seg 风格, bbox + raw_image 始终启用).
    """

    def __init__(
            self,
            processor,
            image_size: int = 1024,
            mask_size: int = 1024,
            for_generation: bool = False,
            seg_token_idx: Optional[int] = None,
            raw_image_size: int = 512,
    ):
        super().__init__()
        self.processor = processor
        self.image_size = image_size
        self.mask_size = mask_size
        self.for_generation = for_generation
        self.seg_token_idx = seg_token_idx
        self.raw_image_size = raw_image_size
        self.samples: List[Any] = []  # 子类填充

    def __len__(self) -> int:
        return len(self.samples)

    # ── 子类必须实现 ───────────────────────────────────────────────────────

    def _build_sample(self, idx: int) -> Dict[str, Any]:
        """返回 image_path / question / answer / gt_mask 四个字段."""
        raise NotImplementedError

    # ── 通用 __getitem__ ───────────────────────────────────────────────────

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self._build_sample(idx)

        # ── 加载图像 ─────────────────────────────────────────────────────
        image = Image.open(sample["image_path"]).convert("RGB")

        # ── GT mask resize ───────────────────────────────────────────────
        gt_mask = sample["gt_mask"]
        if gt_mask.shape != (self.mask_size, self.mask_size):
            gt_mask = cv2.resize(
                gt_mask.astype(np.uint8),
                (self.mask_size, self.mask_size),
                interpolation=cv2.INTER_NEAREST,
            )
        gt_mask_tensor = torch.from_numpy(gt_mask).float()

        # ── bbox: 从 resize 后 GT mask 计算, 注入 answer 文本 ─────────────
        bbox_norm, bbox_text = self._compute_bbox(gt_mask)
        sample["answer"] = random.choice(ANSWER_TEMPLATES).format(
            bbox_str=bbox_text,
        )

        # ── Chat template ────────────────────────────────────────────────
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": sample["question"]},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": sample["answer"]}],
            },
        ]

        if self.for_generation:
            text = self.processor.apply_chat_template(
                [messages[0]], tokenize=False,
                add_generation_prompt=True, enable_thinking=False,
            )
        else:
            text = self.processor.apply_chat_template(
                messages, tokenize=False,
                add_generation_prompt=False, enable_thinking=False,
            )

        # ── Processor (smart_resize 保比例) ──────────────────────────────
        inputs = self.processor(
            text=[text],
            images=[image],
            return_tensors="pt",
            max_pixels=self.image_size * self.image_size,
        )

        input_ids = inputs["input_ids"].squeeze(0)
        attention_mask = inputs["attention_mask"].squeeze(0)
        pixel_values = inputs["pixel_values"]
        image_grid_thw = inputs["image_grid_thw"].squeeze(0)
        labels = self._build_labels(input_ids)

        item = {
            "input_ids":      input_ids,
            "attention_mask": attention_mask,
            "pixel_values":   pixel_values,
            "image_grid_thw": image_grid_thw,
            "labels":         labels,
            "gt_masks":       gt_mask_tensor,
            "image_path":     sample["image_path"],
            "bbox_norm":      torch.tensor(bbox_norm, dtype=torch.float32),
            "raw_image":      self._build_raw_image(image),
        }
        if "mm_token_type_ids" in inputs:
            item["mm_token_type_ids"] = inputs["mm_token_type_ids"].squeeze(0)
        return item

    # ── bbox 工具 ──────────────────────────────────────────────────────────

    def _compute_bbox(self, gt_mask: np.ndarray):
        """
        从 (mask_size, mask_size) binary mask 算 bbox.
        若 mask 全空, 退化为全图 [0, 1, 0, 1] (gate 退化成全 1).
        Returns:
            bbox_norm : list[float] [x1, y1, x2, y2] ∈ [0, 1]
            bbox_text : str  Qwen-VL 风格整数列表 "[x1, y1, x2, y2]"
        """
        H, W = gt_mask.shape
        ys, xs = np.where(gt_mask > 0)
        if len(xs) == 0:
            bbox_norm = [0.0, 0.0, 1.0, 1.0]
        else:
            x1, x2 = int(xs.min()), int(xs.max()) + 1
            y1, y2 = int(ys.min()), int(ys.max()) + 1
            bbox_norm = [x1 / W, y1 / H, x2 / W, y2 / H]
        coords_int = [int(round(v * BBOX_COORD_SCALE)) for v in bbox_norm]
        bbox_text = f"[{coords_int[0]}, {coords_int[1]}, {coords_int[2]}, {coords_int[3]}]"
        return bbox_norm, bbox_text

    def _build_raw_image(self, pil_image: Image.Image) -> torch.Tensor:
        """
        PIL 图像 → (3, raw_image_size, raw_image_size) tensor ∈ [0, 1].
        注意: 直接拉伸 (不保比例), 与 GT mask 的处理一致, 空间上对齐.
        """
        img = pil_image.resize(
            (self.raw_image_size, self.raw_image_size), Image.BILINEAR,
        )
        arr = np.asarray(img, dtype=np.float32) / 255.0    # (H, W, 3)
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()

    # ── labels 构建 ────────────────────────────────────────────────────────

    def _build_labels(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        只标 assistant content 部分（含 <|im_end|>），其余 -100.

        重要: 跳过 <|im_start|>assistant\\n 这 3 个 header token —— 它们是 chat template
        在 inference 时由 add_generation_prompt=True 自动注入的固定前缀, 模型不需要学习
        预测它们; 更关键的是, forward() 用 labels!=-100 提取 context hidden states, 若
        包含 header 位置, 训练 context 序列会比推理多 3 个 header hidden state, 训练/
        推理结构不一致.
        """
        labels = input_ids.clone()
        labels[:] = -100
        if self.for_generation:
            return labels

        tok = self.processor.tokenizer
        im_start_id = tok.convert_tokens_to_ids("<|im_start|>")
        im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
        assistant_id = tok.encode("assistant", add_special_tokens=False)[0]
        newline_id = tok.encode("\n", add_special_tokens=False)[0]

        i, n = 0, len(input_ids)
        while i < n:
            if (input_ids[i] == im_start_id
                    and i + 1 < n
                    and input_ids[i + 1] == assistant_id):
                j = i
                while j < n and input_ids[j] != im_end_id:
                    j += 1
                content_start = i + 2
                while content_start < j and input_ids[content_start] == newline_id:
                    content_start += 1
                if content_start <= j:
                    labels[content_start: j + 1] = input_ids[content_start: j + 1]
                i = j + 1
            else:
                i += 1
        return labels

import random
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from utils.image_io import load_image
from .prompts import ANSWER_TEMPLATES

SEG_TOKEN = "[SEG]"

BBOX_COORD_SCALE = 1000

IGNORE_INDEX = 255


class ReferringSegBase(Dataset):
    """Build multimodal prompts, box targets and aligned binary masks."""

    def __init__(
            self,
            processor,
            mask_size: int = 1024,
            for_generation: bool = False,
            seg_token_idx: Optional[int] = None,
            cnn_input_size: int = 512,
    ):
        super().__init__()
        self.processor = processor
        self.mask_size = mask_size
        self.for_generation = for_generation
        self.seg_token_idx = seg_token_idx
        self.cnn_input_size = cnn_input_size
        self.samples: List[Any] = []

    def __len__(self) -> int:
        return len(self.samples)

    def _build_sample(self, idx: int) -> Dict[str, Any]:
        """Return the image path, question, answer and ground-truth mask."""
        raise NotImplementedError

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self._build_sample(idx)

        image = load_image(sample["image_path"])

        gt_mask = sample["gt_mask"]
        if gt_mask.shape != (self.mask_size, self.mask_size):
            gt_mask = cv2.resize(
                gt_mask.astype(np.uint8),
                (self.mask_size, self.mask_size),
                interpolation=cv2.INTER_NEAREST,
            )
        gt_mask_tensor = torch.from_numpy(gt_mask).float()

        bbox_norm, bbox_text = self._compute_bbox(gt_mask)
        sample["answer"] = random.choice(ANSWER_TEMPLATES).format(
            bbox_str=bbox_text,
        )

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

        inputs = self.processor(
            text=[text],
            images=[image],
            return_tensors="pt",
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

    def _compute_bbox(self, gt_mask: np.ndarray):
        """Return normalized xyxy and its 0-1000 answer representation."""
        H, W = gt_mask.shape
        ys, xs = np.where((gt_mask > 0) & (gt_mask != IGNORE_INDEX))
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
        """Stretch the image to the square canvas used for mask supervision."""
        img = pil_image.resize(
            (self.cnn_input_size, self.cnn_input_size), Image.BILINEAR,
        )
        arr = np.asarray(img, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()

    def _build_labels(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Exclude the assistant header from both supervision and context pooling."""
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

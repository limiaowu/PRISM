"""Qwen3.5 with referent-adaptive routing and prior-guided detail recovery."""

import os
import re
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Qwen3_5ForConditionalGeneration

from utils.dist import is_main as _is_main
from .cnn_stem import CNNPyramidEncoder
from .context_query import ContextQueryExtractor
from .decoder import BoxGuidedMaskDecoder
from .loss import seg_loss
from .vision_neck import Qwen35VisionFeatureExtractor, TmmExtractor
from .vision_router import QueryConditionedVisionRouter

_BBOX_PATTERN = re.compile(
    r'(?:"bbox_2d"\s*:\s*)?\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]',
)
_BBOX_COORD_SCALE = 1000.0


class PRISMModel(nn.Module):
    """PRISM with a Qwen3.5 backbone, RASR and PGDP."""

    def __init__(
            self,
            qwen_model_path: str,
            hook_layers: List[int],
            seg_token_idx: Optional[int] = None,
            num_queries: int = 32,
            num_decoder_layers: int = 2,
            mask_loss_weight: float = 2.0,
            aux_loss_weight: float = 0.4,
            use_iterative_refine: bool = True,
            attn_implementation: str = "flash_attention_2",
            merge_size: int = 2,
            pyramid_channels: Tuple[int, int, int] = (64, 96, 128),
            semantic_aux_loss_weight: float = 0.0,
            focal_weight: float = 0.5,
    ):
        super().__init__()
        self.mask_loss_weight = mask_loss_weight
        self.aux_loss_weight = aux_loss_weight
        self.merge_size = merge_size
        self.seg_token_idx = seg_token_idx
        self.semantic_aux_loss_weight = semantic_aux_loss_weight
        self.focal_weight = focal_weight
        self.vit_lora_enabled = False
        self.hook_layers = hook_layers

        self.qwen = Qwen3_5ForConditionalGeneration.from_pretrained(
            qwen_model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn_implementation,
        )

        visual = self.qwen.model.visual
        self.feature_extractor = Qwen35VisionFeatureExtractor(
            visual_model=visual, hook_layers=hook_layers,
        )
        self.tmm_extractor = TmmExtractor(visual_model=visual)

        self.mem_size = 64
        self.vision_router = QueryConditionedVisionRouter(
            hook_layers=hook_layers,
            in_dim=self.qwen.config.vision_config.hidden_size,
            embed_dim=256,
            target_size=self.mem_size,
        )
        llm_hidden = self.qwen.config.text_config.hidden_size
        if _is_main():
            print(f"[PRISM] llm_hidden = {llm_hidden}")
        self.tmm_proj = nn.Conv2d(llm_hidden, 256, kernel_size=1, bias=False)

        self.context_query_extractor = ContextQueryExtractor(
            llm_dim=llm_hidden, embed_dim=256,
            num_queries=num_queries, num_heads=4, num_layers=2,
        )

        self.cnn_stem = CNNPyramidEncoder(channels=pyramid_channels)

        self.mask_decoder = BoxGuidedMaskDecoder(
            embed_dim=256, num_heads=8, num_layers=num_decoder_layers,
            mem_size=self.mem_size,
            use_iterative_refine=use_iterative_refine,
            pyramid_channels=pyramid_channels,
        )

        self.vision_router = self.vision_router.bfloat16()
        self.tmm_proj = self.tmm_proj.bfloat16()
        self.context_query_extractor = self.context_query_extractor.bfloat16()
        self.cnn_stem = self.cnn_stem.bfloat16()
        self.mask_decoder = self.mask_decoder.bfloat16()

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.qwen.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=gradient_checkpointing_kwargs
        )

    def gradient_checkpointing_disable(self):
        self.qwen.gradient_checkpointing_disable()

    def get_main_device(self) -> torch.device:
        return next(self.tmm_proj.parameters()).device

    def _build_fused_memory(
            self,
            vit_feats: Dict[int, torch.Tensor],
            grid_thw: torch.Tensor,
            device: torch.device,
            target_queries: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Route pre-merger features into projected post-merger memory."""
        grid_thw = grid_thw.to(device)
        memory = TmmExtractor.reshape_to_2d(
            self.tmm_extractor.get().to(device), grid_thw,
            merge_size=self.merge_size, target_size=self.mem_size,
        )
        return self.vision_router(
            {k: v.to(device) for k, v in vit_feats.items()},
            grid_thw, target_queries, self.tmm_proj(memory.bfloat16()),
        )

    def forward(
            self,
            input_ids: torch.LongTensor,
            attention_mask: torch.Tensor,
            pixel_values: torch.Tensor,
            image_grid_thw: torch.Tensor,
            mm_token_type_ids: Optional[torch.Tensor] = None,
            labels: Optional[torch.LongTensor] = None,
            gt_masks: Optional[torch.Tensor] = None,
            mask_target_size: Optional[Tuple[int, int]] = None,
            bbox_norm: Optional[torch.Tensor] = None,
            raw_image: Optional[torch.Tensor] = None,
            **kwargs,
    ) -> Dict[str, torch.Tensor]:

        device = self.get_main_device()
        self.feature_extractor.clear()
        self.tmm_extractor.clear()

        qwen_outputs = self.qwen(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            labels=labels,
            output_hidden_states=True,
            return_dict=True,
            use_cache=False,
        )

        last_hidden = qwen_outputs.hidden_states[-1]
        B = last_hidden.shape[0]

        context_list, max_ctx = [], 0
        for b in range(B):
            if labels is not None:
                ctx = last_hidden[b][labels[b] != -100]
            else:
                seg_pos = (input_ids[b] == self.seg_token_idx).nonzero(as_tuple=True)[0]
                idx = seg_pos[0].item() if len(seg_pos) > 0 else -1
                ctx = last_hidden[b, idx:idx + 1, :]
            if ctx.shape[0] == 0:
                ctx = last_hidden[b, -1:, :]
            context_list.append(ctx)
            max_ctx = max(max_ctx, ctx.shape[0])

        padded = torch.zeros(B, max_ctx, last_hidden.shape[-1],
                             device=device, dtype=torch.bfloat16)
        ctx_pad_mask = torch.ones(B, max_ctx, dtype=torch.bool, device=device)
        for b, c in enumerate(context_list):
            L = c.shape[0]
            padded[b, :L] = c.bfloat16()
            ctx_pad_mask[b, :L] = False
        t_seg = self.context_query_extractor(padded, ctx_pad_mask)

        f_mem_input, semantic_logits, layer_weights = self._build_fused_memory(
            self.feature_extractor.get_features(), image_grid_thw, device,
            target_queries=t_seg,
        )

        f_cnn = self.cnn_stem(raw_image.to(device).bfloat16())

        out = self.mask_decoder(
            f_fuse=f_mem_input, f_cnn=f_cnn,
            t_seg=t_seg, bbox_norm=bbox_norm.to(device),
            semantic_logits=semantic_logits,
        )
        mask_logits_low = out["mask_logits"]
        mask_logits_aux = out["mask_logits_aux"]
        iou_pred = out["iou_pred"]

        if mask_target_size is None:
            mask_target_size = mask_logits_low.shape[-2:]
        if mask_logits_low.shape[-2:] != tuple(mask_target_size):
            pred_masks = F.interpolate(
                mask_logits_low.unsqueeze(1),
                size=mask_target_size, mode="bilinear", align_corners=False,
            ).squeeze(1)
        else:
            pred_masks = mask_logits_low

        result = {"pred_masks": pred_masks, "iou_predictions": iou_pred}

        if labels is not None:
            result["lm_loss"] = qwen_outputs.loss

        if gt_masks is not None:
            pred_lo_fp32 = mask_logits_low.float()
            gt_lo = gt_masks.to(device=device, dtype=torch.float32)
            if gt_lo.shape[-2:] != pred_lo_fp32.shape[-2:]:
                gt_lo = F.interpolate(
                    gt_lo.unsqueeze(1), size=pred_lo_fp32.shape[-2:], mode="nearest",
                ).squeeze(1)

            mask_loss = seg_loss(pred_lo_fp32, gt_lo, self.focal_weight)

            aux_fp32 = mask_logits_aux.float()
            aux_loss = seg_loss(aux_fp32, gt_lo, self.focal_weight)
            mask_loss = mask_loss + self.aux_loss_weight * aux_loss
            result["aux_mask_loss"] = aux_loss

            if semantic_logits is not None and self.semantic_aux_loss_weight > 0:
                gt_semantic = gt_masks.to(device=device, dtype=torch.float32)
                if gt_semantic.shape[-2:] != semantic_logits.shape[-2:]:
                    gt_semantic = F.interpolate(
                        gt_semantic.unsqueeze(1),
                        size=semantic_logits.shape[-2:], mode="nearest",
                    ).squeeze(1)
                semantic_loss = seg_loss(semantic_logits.float(), gt_semantic, self.focal_weight)
                mask_loss = mask_loss + self.semantic_aux_loss_weight * semantic_loss
                result["semantic_mask_loss"] = semantic_loss
                result["vision_layer_weights"] = layer_weights.detach()

            with torch.no_grad():
                p_bin = (torch.sigmoid(pred_lo_fp32) > 0.5).float()
                inter = (p_bin * gt_lo).sum(dim=(-2, -1))
                union = (p_bin + gt_lo - p_bin * gt_lo).sum(dim=(-2, -1))
                true_iou = inter / (union + 1e-6)
            iou_mse_loss = F.mse_loss(iou_pred.float(), true_iou)

            result["mask_loss"] = mask_loss + 0.1 * iou_mse_loss

        if "lm_loss" in result and "mask_loss" in result:
            result["loss"] = result["lm_loss"] + self.mask_loss_weight * result["mask_loss"]
        elif "lm_loss" in result:
            result["loss"] = result["lm_loss"]
        elif "mask_loss" in result:
            result["loss"] = result["mask_loss"]

        return result

    @staticmethod
    def _parse_bbox_norm(text: str) -> Optional[List[float]]:
        """Parse the first coordinate tuple into normalized xyxy coordinates."""
        m = _BBOX_PATTERN.search(text)
        if m is None:
            return None
        coords = [int(m.group(i)) for i in range(1, 5)]
        norm = [c / _BBOX_COORD_SCALE for c in coords]
        x1, y1, x2, y2 = [max(0.0, min(1.0, v)) for v in norm]
        if x2 <= x1 or y2 <= y1:
            return None
        return [x1, y1, x2, y2]

    @torch.no_grad()
    def generate(
            self,
            input_ids: torch.LongTensor,
            attention_mask: torch.Tensor,
            pixel_values: torch.Tensor,
            image_grid_thw: torch.Tensor,
            raw_image: torch.Tensor,
            mm_token_type_ids: Optional[torch.Tensor] = None,
            mask_target_size: Tuple[int, int] = (1024, 1024),
            max_new_tokens: int = 256,
            tokenizer=None,
    ) -> dict:
        """Generate the answer, then decode a mask from left-padded prompts."""
        device = self.get_main_device()
        B = input_ids.shape[0]
        self.feature_extractor.clear()
        self.tmm_extractor.clear()

        eos_ids, pad_id = [], None
        if tokenizer is not None:
            pad_id = tokenizer.pad_token_id
            if tokenizer.eos_token_id is not None:
                eos_ids.append(tokenizer.eos_token_id)
            im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
            if im_end_id not in (eos_ids + [tokenizer.unk_token_id]):
                eos_ids.append(im_end_id)

        gen_kwargs = dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            max_new_tokens=max_new_tokens,
            output_hidden_states=True,
            return_dict_in_generate=True,
            use_cache=True,
        )
        if eos_ids:
            gen_kwargs["eos_token_id"] = eos_ids
        if pad_id is not None:
            gen_kwargs["pad_token_id"] = pad_id
        if mm_token_type_ids is not None:
            gen_kwargs["mm_token_type_ids"] = mm_token_type_ids

        outputs = self.qwen.generate(**gen_kwargs)
        prompt_len = input_ids.shape[1]
        generated_ids = outputs.sequences[:, prompt_len:]
        num_steps = len(outputs.hidden_states)

        gen_texts = None
        if tokenizer is not None:
            gen_texts = [
                tokenizer.decode(generated_ids[b], skip_special_tokens=True)
                for b in range(B)
            ]
        seg_founds = [
            bool((generated_ids[b] == self.seg_token_idx).any().item())
            for b in range(B)
        ]

        # Prefill predicts the first response token; subsequent states encode the response.
        gen_steps = list(range(1, num_steps)) or [0]
        all_step_hiddens = [
            outputs.hidden_states[s][-1][:, -1, :].detach().clone()
            for s in gen_steps
        ]
        context_hidden = torch.stack(all_step_hiddens, dim=1)

        ctx_pad_mask = torch.zeros(B, len(gen_steps), dtype=torch.bool, device=device)
        if eos_ids:
            for b in range(B):
                is_eos = torch.zeros(generated_ids.shape[1], dtype=torch.bool, device=device)
                for eid in eos_ids:
                    is_eos |= (generated_ids[b] == eid)
                eos_pos = is_eos.nonzero(as_tuple=True)[0]
                if len(eos_pos) > 0:
                    first_eos = eos_pos[0].item()
                    for i, s in enumerate(gen_steps):
                        if s - 1 > first_eos:
                            ctx_pad_mask[b, i:] = True
                            break

        t_seg = self.context_query_extractor(
            context_hidden.to(device).bfloat16(), ctx_pad_mask,
        )
        f_mem_input, semantic_logits, _ = self._build_fused_memory(
            self.feature_extractor.get_features(), image_grid_thw, device,
            target_queries=t_seg,
        )

        bbox_parsed: List[Optional[List[float]]] = []
        bbox_list = []
        for b in range(B):
            txt = gen_texts[b] if gen_texts is not None else ""
            parsed = self._parse_bbox_norm(txt)
            bbox_parsed.append(parsed)
            bbox_list.append(parsed if parsed is not None else [0.0, 0.0, 1.0, 1.0])
        bbox_norm = torch.tensor(bbox_list, dtype=torch.float32, device=device)

        f_cnn = self.cnn_stem(raw_image.to(device).bfloat16())

        out = self.mask_decoder(
            f_fuse=f_mem_input, f_cnn=f_cnn,
            t_seg=t_seg, bbox_norm=bbox_norm,
            semantic_logits=semantic_logits,
        )
        mask_logits_low = out["mask_logits"]
        iou_pred = out["iou_pred"]

        pred_masks = F.interpolate(
            mask_logits_low.unsqueeze(1),
            size=mask_target_size, mode="bilinear", align_corners=False,
        ).squeeze(1)

        result = {
            "generated_ids":   generated_ids,
            "generated_text":  gen_texts,
            "pred_masks":      pred_masks,
            "iou_predictions": iou_pred,
            "seg_found":       seg_founds,
            "bbox_parsed":     bbox_parsed,
        }
        return result

    def load_trainable(self, path: str):
        """Restore a Full checkpoint after attaching the adapters."""
        from peft import set_peft_model_state_dict
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if ckpt["hook_layers"] != self.hook_layers or ckpt["seg_token_idx"] != self.seg_token_idx:
            raise ValueError("Checkpoint, model configuration and tokenizer must match.")
        set_peft_model_state_dict(self.qwen, ckpt["lora"])
        for key in ("vision_router", "tmm_proj", "context_query_extractor", "cnn_stem"):
            getattr(self, key).load_state_dict(ckpt[key])

        # Original Full checkpoints also stored two unused decoder branches.
        decoder = {k: v for k, v in ckpt["mask_decoder"].items()
                   if not k.startswith(("upsample.", "pixel_fuse."))}
        self.mask_decoder.load_state_dict(decoder)

    def save_trainable(self, path: str):
        from peft import get_peft_model_state_dict
        os.makedirs(os.path.dirname(path), exist_ok=True)
        state = {
            "lora":                    get_peft_model_state_dict(self.qwen),
            "tmm_proj":                self.tmm_proj.state_dict(),
            "context_query_extractor": self.context_query_extractor.state_dict(),
            "mask_decoder":            self.mask_decoder.state_dict(),
            "cnn_stem":                self.cnn_stem.state_dict(),
            "seg_token_idx":           self.seg_token_idx,
            "hook_layers":             self.hook_layers,
        }
        state["vision_router"] = self.vision_router.state_dict()
        torch.save(state, path)
        if _is_main():
            print(f"[PRISM] Saved weights → {path}")

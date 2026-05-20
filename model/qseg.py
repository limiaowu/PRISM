# =============================================================================
# model/qseg.py
# QSegModel — Qwen3-VL-Seg 风格单塔指代分割模型.
#
# 数据流 (对应论文图 1 + 图 2):
#   图像 ─→ Qwen3.5 ViT (hook 多层 {F_vis^l}) ─→ SpatialFeatureInjector ─→ F_fuse
#       ─→ Qwen3.5 visual merger (post-merger T_mm)
#                                                       \                  /
#                                                        F_mem = F_fuse + T_mm' + P_mem   (Eq.6)
#                                                                  ↓
#   原图 ─→ CNNStem ─→ F_cnn ──────────────────────→ Pixel Fusion ─→ F_pixel
#                                            ↑                       ↓
#                          Soft Spatial Gate (bbox)                   |
#                                                                     |
#   文本 ─→ Qwen3.5 LLM (LoRA) ─→ assistant hidden ─→ ContextQueryExtractor ─→ t_seg
#                                                                     ↓
#                                              BoxQueryFusion (Eq.9)
#                                                                     ↓
#                                                            Q_seg^(0) → Transformer
#                                                                     ↓
#                                                  Query Refinement (Eq.15-18) → Mask + IoU
#
# Trainable (按论文 Stage 2 规格):
#   LLM LoRA (32 层) + [SEG] token row + SpatialFeatureInjector + T_mm projector +
#   ContextQueryExtractor + BoxGuidedMaskDecoder + CNNStem
#   ViT 完全冻结 (后续 ablation 可加 ViT LoRA).
# =============================================================================
import os
import re
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from transformers import Qwen3_5ForConditionalGeneration

from .cnn_stem import CNNStem
from .context_query import ContextQueryExtractor
from .decoder import BoxGuidedMaskDecoder
from .loss import seg_loss
from .spatial_injector import SpatialFeatureInjector
from .vision_neck import Qwen35VisionFeatureExtractor, TmmExtractor

SEG_TOKEN = "[SEG]"

# 默认 LoRA 覆盖全 32 层 LLM:
#   - 8 层 full_attention: q_proj, k_proj, v_proj, o_proj
#   - 24 层 GatedDeltaNet: in_proj_qkv, out_proj
_DEFAULT_LORA_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "in_proj_qkv", "out_proj",
]

# 解析生成文本里的 bbox: {"bbox_2d": [x1, y1, x2, y2]} 或裸 [x1, y1, x2, y2]
_BBOX_PATTERN = re.compile(
    r'(?:"bbox_2d"\s*:\s*)?\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]',
)
_BBOX_COORD_SCALE = 1000.0


def _is_main() -> bool:
    import torch.distributed as _dist
    if _dist.is_available() and _dist.is_initialized():
        return _dist.get_rank() == 0
    return int(os.environ.get("LOCAL_RANK", 0)) == 0


class QSegModel(nn.Module):
    """Qwen3-VL-Seg 风格单塔指代分割模型."""

    def __init__(
            self,
            qwen_model_path: str,
            hook_layers: Optional[List[int]] = None,
            lora_r: int = 64,
            lora_alpha: int = 128,
            lora_dropout: float = 0.05,
            lora_target_modules: Optional[List[str]] = None,
            seg_token_idx: Optional[int] = None,
            num_queries: int = 32,
            num_decoder_layers: int = 2,
            mask_loss_weight: float = 1.5,
            aux_loss_weight: float = 0.4,
            cnn_stem_channels: int = 32,
            use_iterative_refine: bool = True,
            attn_implementation: str = "sdpa",
            merge_size: int = 2,
    ):
        super().__init__()
        self.mask_loss_weight = mask_loss_weight
        self.aux_loss_weight = aux_loss_weight
        self.merge_size = merge_size
        if hook_layers is None:
            hook_layers = [3, 6, 13, 20, 26]
        self.hook_layers = hook_layers

        # ── 1. Qwen3.5 backbone ──────────────────────────────────────────
        self.qwen = Qwen3_5ForConditionalGeneration.from_pretrained(
            qwen_model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn_implementation,
        )

        # ── 2. ViT 全量冻结 (Stage 2 规格) ────────────────────────────────
        for param in self.qwen.model.visual.parameters():
            param.requires_grad = False
        if _is_main():
            print("[QSeg] Vision encoder fully frozen.")
            print(self.qwen)

        # ── 3. LoRA + TrainableTokens([SEG] 行) ───────────────────────────
        # tie_word_embeddings=True 时（0.8B 等小模型常见），lm_head 是 embed_tokens 的引用，
        # PEFT 的 TrainableTokensLayer 无法包装这种 tied 层（会抛 "unknown layer type"）.
        # 此时只 wrap embed_tokens, lm_head 会自动跟着更新（权重共享）.
        if seg_token_idx is None:
            tt_indices = None
        else:
            tied = self._is_word_embeddings_tied()
            if tied:
                tt_indices = {"embed_tokens": [seg_token_idx]}
                if _is_main():
                    print("[QSeg] tie_word_embeddings=True, only wrapping embed_tokens.")
            else:
                tt_indices = {"embed_tokens": [seg_token_idx], "lm_head": [seg_token_idx]}
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=lora_target_modules or _DEFAULT_LORA_MODULES,
            bias="none",
            trainable_token_indices=tt_indices,
        )
        self.qwen = get_peft_model(self.qwen, lora_config)
        self.seg_token_idx = seg_token_idx
        if _is_main():
            self.qwen.print_trainable_parameters()

        # ── 4. Vision hooks ──────────────────────────────────────────────
        visual = self.qwen.base_model.model.model.visual
        # 多层中间特征 {F_vis^l}
        self.feature_extractor = Qwen35VisionFeatureExtractor(
            visual_model=visual, hook_layers=hook_layers,
        )
        # 视觉编码器最终输出 T_mm (post-merger)
        self.tmm_extractor = TmmExtractor(visual_model=visual)

        # ── 5. SpatialFeatureInjector (§3.2.1 Eq.2-4) ─────────────────────
        # ViT hidden 从 config.vision_config 动态读 (9B=1152, 0.8B=768).
        vit_hidden = self._infer_vit_hidden()
        if _is_main():
            print(f"[QSeg] vit_hidden = {vit_hidden}")
        self.neck = SpatialFeatureInjector(
            hook_layers=hook_layers, in_dim=vit_hidden, embed_dim=256,
        )

        # ── 6. T_mm Projector (§3.2.1 Eq.5: W_mm·T_mm) ────────────────────
        # LLM hidden_dim → 256 (decoder dim), 1×1 conv on (B, llm_hidden, H, W).
        # 从 config 动态读 llm_hidden, 避免硬编码 4096 对其他 Qwen 尺寸失配.
        llm_hidden = self._infer_llm_hidden()
        if _is_main():
            print(f"[QSeg] llm_hidden = {llm_hidden}")
        self.tmm_proj = nn.Conv2d(llm_hidden, 256, kernel_size=1, bias=False)

        # ── 7. ContextQueryExtractor (T_seg 通路) ─────────────────────────
        self.context_query_extractor = ContextQueryExtractor(
            llm_dim=llm_hidden, embed_dim=256,
            num_queries=num_queries, num_heads=4, num_layers=2,
        )

        # ── 8. CNN Stem (§3.2.3 Eq.11) ────────────────────────────────────
        self.cnn_stem = CNNStem(out_channels=cnn_stem_channels)

        # ── 9. BoxGuidedMaskDecoder (§3.2.2-3.2.4) ────────────────────────
        self.mask_decoder = BoxGuidedMaskDecoder(
            embed_dim=256, num_heads=8, num_layers=num_decoder_layers,
            mem_size=64, cnn_channels=cnn_stem_channels,
            use_iterative_refine=use_iterative_refine,
        )

        # ── 10. 统一 dtype (除 qwen 主体外都置 bf16) ──────────────────────
        self.neck = self.neck.bfloat16()
        self.tmm_proj = self.tmm_proj.bfloat16()
        self.context_query_extractor = self.context_query_extractor.bfloat16()
        self.cnn_stem = self.cnn_stem.bfloat16()
        self.mask_decoder = self.mask_decoder.bfloat16()

    def _infer_llm_hidden(self) -> int:
        """从 (PEFT 包裹后的) qwen config 拿 LLM hidden_size, 适配多个 Qwen 尺寸."""
        base_cfg = self.qwen.base_model.model.config
        # Qwen3.5-VL 风格: config.text_config.hidden_size
        if hasattr(base_cfg, "text_config") and hasattr(base_cfg.text_config, "hidden_size"):
            return int(base_cfg.text_config.hidden_size)
        # 普通模型
        if hasattr(base_cfg, "hidden_size"):
            return int(base_cfg.hidden_size)
        # 兜底 (Qwen3.5-9B)
        return 4096

    def _infer_vit_hidden(self) -> int:
        """从 (PEFT 包裹后的) qwen config 拿 ViT hidden_size (9B=1152, 0.8B=768)."""
        base_cfg = self.qwen.base_model.model.config
        if hasattr(base_cfg, "vision_config") and hasattr(base_cfg.vision_config, "hidden_size"):
            return int(base_cfg.vision_config.hidden_size)
        # 兜底 (Qwen3.5-9B)
        return 1152

    def _is_word_embeddings_tied(self) -> bool:
        """检查 word embedding 与 lm_head 是否共享权重 (在 get_peft_model 之前调用)."""
        cfg = self.qwen.config
        # 顶层优先 (Qwen3.5-VL 的 Qwen3_5Config 直接挂了 tie_word_embeddings)
        if getattr(cfg, "tie_word_embeddings", None) is True:
            return True
        # text_config 兜底
        text_cfg = getattr(cfg, "text_config", None)
        if text_cfg is not None and getattr(text_cfg, "tie_word_embeddings", False):
            return True
        return False

    # ── Trainer 兼容 ──────────────────────────────────────────────────────

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.qwen.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=gradient_checkpointing_kwargs
        )

    def gradient_checkpointing_disable(self):
        self.qwen.gradient_checkpointing_disable()

    def get_main_device(self) -> torch.device:
        return next(self.neck.parameters()).device

    # ── 共享内部: 构造 F_mem 输入 (F_fuse + T_mm') ────────────────────────

    def _build_fused_memory(
            self,
            vit_feats: Dict[int, torch.Tensor],
            grid_thw: torch.Tensor,
            device: torch.device,
    ) -> torch.Tensor:
        """
        实现论文 Eq.6 的 F_mem 主体: F_fuse + T_mm' (P_mem 在 decoder 内加).

        SpatialFeatureInjector 和 TmmExtractor.reshape_to_2d 都会把各样本对齐到
        统一的 target_size (默认 64×64), 因此这里可以直接相加, 无需额外 resize.

        Returns:
            (B, 256, 64, 64) bf16
        """
        # F_fuse: 多层 ViT pre-merger 特征 + 空间注入 + 拼接融合, 对齐到 64×64
        f_fuse = self.neck(
            {k: v.to(device) for k, v in vit_feats.items()},
            grid_thw.to(device),
        ).bfloat16()                                          # (B, 256, 64, 64)

        # T_mm': post-merger 视觉 token → reshape & 对齐到 64×64 → 1×1 投影
        tmm = self.tmm_extractor.get()
        if tmm is not None:
            tmm_2d = TmmExtractor.reshape_to_2d(
                tmm.to(device), grid_thw.to(device),
                merge_size=self.merge_size,
                target_size=self.neck.target_size,
            ).bfloat16()                                       # (B, 4096, 64, 64)
            tmm_p = self.tmm_proj(tmm_2d)                      # (B, 256, 64, 64)
            return f_fuse + tmm_p
        return f_fuse

    # ── Forward (训练) ────────────────────────────────────────────────────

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
        assert bbox_norm is not None, "Qwen3-VL-Seg forward 必须传 bbox_norm"
        assert raw_image is not None, "Qwen3-VL-Seg forward 必须传 raw_image"

        device = self.get_main_device()
        self.feature_extractor.clear()
        self.tmm_extractor.clear()

        # ── Qwen forward ────────────────────────────────────────────────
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

        # ── 抽 assistant token hidden states → ContextQueryExtractor ─────
        last_hidden = qwen_outputs.hidden_states[-1]              # (B, S, 4096)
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
        t_seg = self.context_query_extractor(padded, ctx_pad_mask)   # (B, M, 256)

        # ── F_fuse + T_mm' → 喂给 decoder ────────────────────────────────
        f_mem_input = self._build_fused_memory(
            self.feature_extractor.get_features(), image_grid_thw, device,
        )                                                            # (B, 256, H, W)

        # ── CNN stem on 原图 ─────────────────────────────────────────────
        f_cnn = self.cnn_stem(raw_image.to(device).bfloat16())

        # ── Mask decoder ─────────────────────────────────────────────────
        out = self.mask_decoder(
            f_fuse=f_mem_input, f_cnn=f_cnn,
            t_seg=t_seg, bbox_norm=bbox_norm.to(device),
        )
        mask_logits_low = out["mask_logits"]
        mask_logits_aux = out["mask_logits_aux"]
        iou_pred = out["iou_pred"]

        # ── pred_masks 输出 (按 mask_target_size 上采样, 仅供 vis/eval) ──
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

        # ── Loss (在 decoder 原生分辨率上算, fp32) ────────────────────────
        if labels is not None:
            result["lm_loss"] = qwen_outputs.loss

        if gt_masks is not None:
            pred_lo_fp32 = mask_logits_low.float()
            gt_lo = gt_masks.to(device=device, dtype=torch.float32)
            if gt_lo.shape[-2:] != pred_lo_fp32.shape[-2:]:
                gt_lo = F.interpolate(
                    gt_lo.unsqueeze(1), size=pred_lo_fp32.shape[-2:], mode="nearest",
                ).squeeze(1)

            mask_loss = seg_loss(pred_lo_fp32, gt_lo)

            # 第一遍 mask 的 aux 监督
            aux_fp32 = mask_logits_aux.float()
            aux_loss = seg_loss(aux_fp32, gt_lo)
            mask_loss = mask_loss + self.aux_loss_weight * aux_loss
            result["aux_mask_loss"] = aux_loss

            # IoU head 监督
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

    # ── 推理 ──────────────────────────────────────────────────────────────

    @staticmethod
    def _parse_bbox_norm(text: str) -> Optional[List[float]]:
        """从生成文本里抓第一个 bbox, 返回归一化 [x1, y1, x2, y2] ∈ [0, 1]."""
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
    def generate_with_mask(
            self,
            input_ids: torch.LongTensor,
            attention_mask: torch.Tensor,
            pixel_values: torch.Tensor,
            image_grid_thw: torch.Tensor,
            raw_image: torch.Tensor,
            mm_token_type_ids: Optional[torch.Tensor] = None,
            mask_target_size: Tuple[int, int] = (1024, 1024),
            max_new_tokens: int = 32,
            tokenizer=None,
    ) -> dict:
        """
        自回归生成 + mask 解码. input_ids 必须左填充.

        流程:
            1) LLM 自回归生成 `{"bbox_2d": [...]}` + `[SEG]`
            2) 正则提取归一化 bbox; 提取失败 → 退化为全图 [0,0,1,1]
            3) bbox + raw_image + F_fuse + T_mm + t_seg → BoxGuidedMaskDecoder
        """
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

        # 收集生成步骤的 hidden states (训练 / 推理对齐说明见 forward 注释)
        gen_steps = list(range(1, num_steps)) or [0]
        all_step_hiddens = [
            outputs.hidden_states[s][-1][:, -1, :].detach().clone()
            for s in gen_steps
        ]
        context_hidden = torch.stack(all_step_hiddens, dim=1)

        # 屏蔽每个样本 EOS 之后的步骤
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

        # F_fuse + T_mm'  (ViT / merger 在 prefill 时已跑过, hook 已存)
        f_mem_input = self._build_fused_memory(
            self.feature_extractor.get_features(), image_grid_thw, device,
        )

        # ContextQueryExtractor
        t_seg = self.context_query_extractor(
            context_hidden.to(device).bfloat16(), ctx_pad_mask,
        )

        # 解析 bbox
        bbox_parsed: List[Optional[List[float]]] = []
        bbox_list = []
        for b in range(B):
            txt = gen_texts[b] if gen_texts is not None else ""
            parsed = self._parse_bbox_norm(txt)
            bbox_parsed.append(parsed)
            bbox_list.append(parsed if parsed is not None else [0.0, 0.0, 1.0, 1.0])
        bbox_norm = torch.tensor(bbox_list, dtype=torch.float32, device=device)

        # CNN stem on raw_image
        f_cnn = self.cnn_stem(raw_image.to(device).bfloat16())

        # Mask decoder
        out = self.mask_decoder(
            f_fuse=f_mem_input, f_cnn=f_cnn,
            t_seg=t_seg, bbox_norm=bbox_norm,
        )
        mask_logits_low = out["mask_logits"]
        iou_pred = out["iou_pred"]

        pred_masks = F.interpolate(
            mask_logits_low.unsqueeze(1),
            size=mask_target_size, mode="bilinear", align_corners=False,
        ).squeeze(1)

        return {
            "generated_ids":   generated_ids,
            "generated_text":  gen_texts,
            "pred_masks":      pred_masks,
            "iou_predictions": iou_pred,
            "seg_found":       seg_founds,
            "bbox_parsed":     bbox_parsed,
        }

    # ── Checkpoint ────────────────────────────────────────────────────────

    def load_trainable(self, path: str):
        """加载 save_trainable 保存的 .pt (结构需与当前一致)."""
        from peft import set_peft_model_state_dict
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        set_peft_model_state_dict(self.qwen, ckpt["lora"])

        def _try_load(module, key, name):
            if key not in ckpt:
                if _is_main():
                    print(f"[QSeg] ckpt 缺少 {key}, {name} 保留 init.")
                return
            try:
                module.load_state_dict(ckpt[key])
            except RuntimeError as e:
                if _is_main():
                    print(f"[QSeg] {name} 结构不匹配, 跳过加载: {e}")

        _try_load(self.neck, "neck", "neck")
        _try_load(self.tmm_proj, "tmm_proj", "tmm_proj")
        self.context_query_extractor.load_state_dict(ckpt["context_query_extractor"])
        _try_load(self.mask_decoder, "mask_decoder", "mask_decoder")
        _try_load(self.cnn_stem, "cnn_stem", "cnn_stem")

        if _is_main():
            print(f"[QSeg] Loaded weights from {path}")

    def save_trainable(self, path: str):
        from peft import get_peft_model_state_dict
        os.makedirs(os.path.dirname(path), exist_ok=True)
        state = {
            "lora":                    get_peft_model_state_dict(self.qwen),
            "neck":                    self.neck.state_dict(),
            "tmm_proj":                self.tmm_proj.state_dict(),
            "context_query_extractor": self.context_query_extractor.state_dict(),
            "mask_decoder":            self.mask_decoder.state_dict(),
            "cnn_stem":                self.cnn_stem.state_dict(),
            "seg_token_idx":           self.seg_token_idx,
            "hook_layers":             self.hook_layers,
        }
        torch.save(state, path)
        if _is_main():
            print(f"[QSeg] Saved weights → {path}")

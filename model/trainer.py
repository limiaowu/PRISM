# =============================================================================
# model/trainer.py
# PRISMTrainer —— 自定义 HF Trainer.
#
# 关键点:
#   - 覆盖 evaluate(): 走 generate_with_mask 自回归路径而不是 forward (teacher-forcing).
#     否则 GT 文本里的 bbox 会经由 teacher forcing 喂给 decoder, cIoU 假性上涨.
#   - val 由 builder 拼成单个 ConcatDataset 经由标准 eval_dataset 入参传入,
#     evaluate() 直接读 self.eval_dataset, 不再维护额外的 val_datasets/primary_key.
#   - compute_loss 每 logging_steps 记录 lm_loss / mask_loss / EMA(mask_loss) 到 CSV.
#   - cIoU 新高时仅 rank-0 调 model.save_trainable() 写 best 权重.
# =============================================================================
from typing import Dict, Optional

import torch
from transformers import Trainer

from utils.dist import is_main
from utils.eval_core import run_eval
from utils.metrics_logger import MetricsLogger


class PRISMTrainer(Trainer):

    def __init__(
            self,
            *args,
            best_ckpt_path: str,
            collate_fn,
            mask_size: int = 1024,
            eval_batch_size: int = 16,
            pad_token_id: int = 0,
            tokenizer=None,
            **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.best_ciou = -1.0
        self.best_ckpt_path = best_ckpt_path
        self._collate_fn = collate_fn
        self._mask_size = mask_size
        self._eval_batch_size = eval_batch_size
        self._pad_token_id = pad_token_id
        self._tokenizer = tokenizer

        self._ema_mask_loss: Optional[float] = None
        self._ema_alpha = 0.05

        self._metrics_logger = (
            MetricsLogger(self.args.output_dir) if is_main() else None
        )

    def evaluate(
            self,
            eval_dataset=None,
            ignore_keys=None,
            metric_key_prefix: str = "eval",
    ) -> Dict[str, float]:
        """覆盖 Trainer.evaluate, 走 generate_with_mask 全量评估 val (concat)."""
        val_ds = eval_dataset if eval_dataset is not None else self.eval_dataset
        if val_ds is None:
            return {}

        self.model.eval()
        unwrapped = self.model.module if hasattr(self.model, "module") else self.model
        metrics = run_eval(
            unwrapped, val_ds, collate_fn=self._collate_fn,
            mask_size=self._mask_size,
            batch_size=self._eval_batch_size,
            pad_token_id=self._pad_token_id,
            tokenizer=self._tokenizer,
            desc="[Val]",
        )
        self.model.train()

        ciou, giou = metrics["ciou"], metrics["giou"]
        if is_main():
            print(f"  [Eval] cIoU={ciou:.4f}  gIoU={giou:.4f}  "
                  f"seg={metrics['seg_rate']:.3f}  n={metrics['n_samples']}  "
                  f"time={metrics['elapsed']:.0f}s")

        log_dict = {
            f"{metric_key_prefix}_ciou_val":     round(ciou, 4),
            f"{metric_key_prefix}_giou_val":     round(giou, 4),
            f"{metric_key_prefix}_seg_rate_val": round(metrics["seg_rate"], 4),
        }
        self.log(log_dict)

        if ciou > self.best_ciou and is_main():
            self.best_ciou = ciou
            unwrapped.save_trainable(self.best_ckpt_path)
            print(f"  [Step {self.state.global_step}] New best cIoU={ciou:.4f}, "
                  f"saved → {self.best_ckpt_path}")
        return log_dict

    def log(self, logs, start_time=None):
        if start_time is not None:
            super().log(logs, start_time)
        else:
            super().log(logs)
        if self._metrics_logger is not None:
            self._metrics_logger.record(self.state.global_step, logs)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            pixel_values=inputs["pixel_values"],
            image_grid_thw=inputs["image_grid_thw"],
            mm_token_type_ids=inputs.get("mm_token_type_ids"),
            labels=inputs["labels"],
            gt_masks=inputs["gt_masks"],
            mask_target_size=(self._mask_size, self._mask_size),
            bbox_norm=inputs.get("bbox_norm"),
            raw_image=inputs.get("raw_image"),
        )
        loss = outputs["loss"]

        step = self.state.global_step
        if step % self.args.logging_steps == 0:
            mask_loss_val = outputs.get("mask_loss", torch.tensor(0.)).item()
            lm_loss_val = outputs.get("lm_loss", torch.tensor(0.)).item()

            if self._ema_mask_loss is None:
                new_ema = mask_loss_val
            else:
                new_ema = (self._ema_alpha * mask_loss_val
                           + (1 - self._ema_alpha) * self._ema_mask_loss)
            self._ema_mask_loss = new_ema
            self.log({
                "lm_loss":       round(lm_loss_val, 4),
                "mask_loss":     round(mask_loss_val, 4),
                "mask_loss_ema": round(new_ema, 4),
            })

        return (loss, outputs) if return_outputs else loss

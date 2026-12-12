"""Optimize adapters and segmentation layers, selecting checkpoints by validation cIoU."""

import json
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
from transformers import Trainer
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
from transformers.trainer_pt_utils import get_parameter_names

from utils.config import BEST_METRIC_FILENAME
from utils.dist import is_main
from utils.eval_core import run_eval
from utils.metrics_logger import MetricsLogger


class PRISMTrainer(Trainer):
    # Trainer handles accumulation for the joint language and mask objective.
    loss_is_scaled_for_ga = False

    def __init__(
            self,
            *args,
            best_ckpt_path: str,
            collate_fn,
            mask_size: int = 1024,
            eval_batch_size: int = 16,
            pad_token_id: int = 0,
            tokenizer=None,
            vit_lr: Optional[float] = None,
            eval_max_new_tokens: int = 256,
            **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.model_accepts_loss_kwargs = False
        self.best_ckpt_path = best_ckpt_path
        self._best_metric_path = (
            Path(best_ckpt_path).parent / BEST_METRIC_FILENAME
        )
        self.best_ciou, best_source = self._restore_best_ciou()
        if is_main() and best_source is not None:
            print(f"[PRISM] Restored best cIoU={self.best_ciou:.6f} "
                  f"from {best_source}")
        self._collate_fn = collate_fn
        self._mask_size = mask_size
        self._eval_batch_size = eval_batch_size
        self._pad_token_id = pad_token_id
        self._tokenizer = tokenizer
        self._eval_max_new_tokens = eval_max_new_tokens
        self._vit_lr = vit_lr

        self._ema_mask_loss: Optional[float] = None
        self._ema_alpha = 0.05

        self._last_eval_step = -1
        self._last_eval_metrics: Dict[str, float] = {}

        self._metrics_logger = (
            MetricsLogger(self.args.output_dir) if is_main() else None
        )

    def _restore_best_ciou(self) -> Tuple[float, Optional[str]]:
        if not is_main() or not Path(self.best_ckpt_path).is_file():
            return -1.0, None
        if not self._best_metric_path.is_file():
            return float("inf"), "untracked best checkpoint (preserved)"
        with self._best_metric_path.open(encoding="utf-8") as file:
            return float(json.load(file)["best_ciou"]), str(self._best_metric_path)

    def _save_best_metric(self, ciou: float, giou: float) -> None:
        """Atomically persist the metric paired with ``best_ckpt_path``."""
        self._best_metric_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "best_ciou": float(ciou),
            "giou_at_best": float(giou),
            "global_step": int(self.state.global_step),
            "checkpoint": str(Path(self.best_ckpt_path).resolve()),
        }
        temp_path = self._best_metric_path.with_suffix(
            self._best_metric_path.suffix + ".tmp"
        )
        try:
            with temp_path.open("w", encoding="utf-8") as file:
                json.dump(payload, file, indent=2)
                file.write("\n")
                file.flush()
                os.fsync(file.fileno())
            os.replace(temp_path, self._best_metric_path)
        finally:
            if temp_path.exists():
                temp_path.unlink()

    def create_optimizer(self):
        """Use a separate learning rate for visual LoRA parameters."""
        if self.optimizer is not None:
            return self.optimizer

        opt_model = self.model
        decay_parameters = get_parameter_names(opt_model, ALL_LAYERNORM_LAYERS)
        decay_parameters = {n for n in decay_parameters if "bias" not in n}

        base_lr = self.args.learning_rate
        wd = self.args.weight_decay
        vit_lr = self._vit_lr

        groups: Dict[tuple, dict] = {}
        for name, param in opt_model.named_parameters():
            if not param.requires_grad:
                continue
            is_vit = (vit_lr is not None) and (".visual." in name)
            lr = vit_lr if is_vit else base_lr
            this_wd = wd if name in decay_parameters else 0.0
            key = (lr, this_wd)
            groups.setdefault(key, {"params": [], "lr": lr, "weight_decay": this_wd})
            groups[key]["params"].append(param)
        param_groups = list(groups.values())

        optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args, opt_model)
        self.optimizer = optimizer_cls(param_groups, **optimizer_kwargs)

        if is_main():
            for g in param_groups:
                n = sum(p.numel() for p in g["params"])
                print(f"[PRISM] optim group: n_tensors={len(g['params'])} "
                      f"n_params={n:,} lr={g['lr']:.2e} wd={g['weight_decay']}")
        return self.optimizer

    def evaluate(
            self,
            eval_dataset=None,
            ignore_keys=None,
            metric_key_prefix: str = "eval",
    ) -> Dict[str, float]:
        """Evaluate generated masks and save the best validation checkpoint."""
        val_ds = eval_dataset if eval_dataset is not None else self.eval_dataset
        if val_ds is None:
            return {}

        if self.state.global_step == self._last_eval_step:
            if is_main():
                print(f"  [Eval] skip duplicate eval at step "
                      f"{self.state.global_step}")
            return self._last_eval_metrics
        self._last_eval_step = self.state.global_step

        self.model.eval()
        unwrapped = self.model.module if hasattr(self.model, "module") else self.model
        metrics = run_eval(
            unwrapped, val_ds, collate_fn=self._collate_fn,
            mask_size=self._mask_size,
            batch_size=self._eval_batch_size,
            pad_token_id=self._pad_token_id,
            tokenizer=self._tokenizer,
            max_new_tokens=self._eval_max_new_tokens,
            desc="[Val]",
        )
        self.model.train()

        ciou, giou = metrics["ciou"], metrics["giou"]
        if is_main():
            print(f"  [Eval] cIoU={ciou:.4f}  gIoU={giou:.4f}  "
                  f"P@0.9={metrics['p_at_09']:.3f}  "
                  f"seg={metrics['seg_rate']:.3f}  n={metrics['n_samples']}  "
                  f"time={metrics['elapsed']:.0f}s")

        log_dict = {
            f"{metric_key_prefix}_ciou_val":     round(ciou, 4),
            f"{metric_key_prefix}_giou_val":     round(giou, 4),
            f"{metric_key_prefix}_p_at_05_val":  round(metrics["p_at_05"], 4),
            f"{metric_key_prefix}_p_at_07_val":  round(metrics["p_at_07"], 4),
            f"{metric_key_prefix}_p_at_09_val":  round(metrics["p_at_09"], 4),
            f"{metric_key_prefix}_seg_rate_val": round(metrics["seg_rate"], 4),
        }
        self.log(log_dict)

        if ciou > self.best_ciou and is_main():
            unwrapped.save_trainable(self.best_ckpt_path)
            self._save_best_metric(ciou, giou)
            self.best_ciou = ciou
            print(f"  [Step {self.state.global_step}] New best cIoU={ciou:.4f}, "
                  f"saved → {self.best_ckpt_path}")

        self._last_eval_metrics = log_dict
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
            semantic_loss_val = outputs.get(
                "semantic_mask_loss", torch.tensor(0.)).item()

            if self._ema_mask_loss is None:
                new_ema = mask_loss_val
            else:
                new_ema = (self._ema_alpha * mask_loss_val
                           + (1 - self._ema_alpha) * self._ema_mask_loss)
            self._ema_mask_loss = new_ema
            log_values = {
                "lm_loss":       round(lm_loss_val, 4),
                "mask_loss":     round(mask_loss_val, 4),
                "mask_loss_ema": round(new_ema, 4),
                "semantic_mask_loss": round(semantic_loss_val, 4),
            }
            layer_weights = outputs.get("vision_layer_weights")
            if layer_weights is not None:
                mean_weights = layer_weights.float().mean(dim=0).tolist()
                for index, value in enumerate(mean_weights):
                    log_values[f"vision_layer_weight_{index}"] = round(value, 4)
            self.log(log_values)

        return (loss, outputs) if return_outputs else loss

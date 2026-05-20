# =============================================================================
# train.py
# 单塔指代分割训练入口. DeepSpeed + HuggingFace Trainer.
# =============================================================================
import argparse
import os
from datetime import datetime
from typing import Dict, Optional

import torch
import torch.distributed as dist
from torch.utils.data import Dataset
from transformers import AutoProcessor, Trainer, TrainingArguments
from transformers.trainer_utils import get_last_checkpoint

from data import (
    SEG_TOKEN,
    build_train_dataset,
    build_val_datasets,
    collate_fn,
)
from model.qseg import QSegModel
from utils.eval_core import run_eval
from utils.metrics_logger import MetricsLogger


# ─────────────────────────────────────────────────────────────────────────────

def _is_main() -> bool:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank() == 0
    return int(os.environ.get("LOCAL_RANK", 0)) == 0


def _print_trainable_params(model: "QSegModel") -> None:
    """分模块统计可训练 / 全部参数. 仅 rank-0 打印."""
    if not _is_main():
        return

    submodules = {
        "Qwen (LoRA+token)":     model.qwen,
        "SpatialInjector":       model.neck,
        "T_mm Projector":        model.tmm_proj,
        "ContextQueryExtractor": model.context_query_extractor,
        "CNNStem":               model.cnn_stem,
        "BoxGuidedMaskDecoder":  model.mask_decoder,
    }

    print("\n[Trainable parameters]")
    print(f"  {'Module':<24s}  {'trainable':>16s}  {'all':>16s}  {'ratio':>8s}")
    print(f"  {'-' * 70}")
    total_train, total_all = 0, 0
    for name, mod in submodules.items():
        train_p = sum(p.numel() for p in mod.parameters() if p.requires_grad)
        all_p = sum(p.numel() for p in mod.parameters())
        total_train += train_p
        total_all += all_p
        ratio = (train_p / all_p * 100) if all_p > 0 else 0.0
        print(f"  {name:<24s}  {train_p:>16,}  {all_p:>16,}  {ratio:>7.2f}%")
    print(f"  {'-' * 70}")
    overall = (total_train / total_all * 100) if total_all > 0 else 0.0
    print(f"  {'TOTAL':<24s}  {total_train:>16,}  {total_all:>16,}  {overall:>7.4f}%")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# 自定义 Trainer
#
# 覆盖 evaluate()：因为评估指标 (cIoU/gIoU) 需要走 generate_with_mask 自回归路径,
# 而 Trainer 默认 evaluate 走 model.forward (teacher-forcing) 会拿 GT 文本作弊.
# 由 TrainingArguments.eval_strategy 控制调度（"epoch" / "steps"），不再手写回调.
# ─────────────────────────────────────────────────────────────────────────────

class QSegTrainer(Trainer):

    def __init__(
            self,
            *args,
            best_ckpt_path: str,
            val_datasets: Optional[Dict[str, Dataset]] = None,
            primary_val_key: Optional[str] = None,
            mask_size: int = 1024,
            eval_batch_size: int = 16,
            pad_token_id: int = 0,
            tokenizer=None,
            **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.best_ciou = -1.0
        self.best_ckpt_path = best_ckpt_path
        self._val_datasets = val_datasets or {}
        self._primary_val_key = primary_val_key
        self._mask_size = mask_size
        self._eval_batch_size = eval_batch_size
        self._pad_token_id = pad_token_id
        self._tokenizer = tokenizer

        self._ema_mask_loss: Optional[float] = None
        self._ema_alpha = 0.05

        self._metrics_logger = (
            MetricsLogger(self.args.output_dir) if _is_main() else None
        )

    def evaluate(
            self,
            eval_dataset=None,
            ignore_keys=None,
            metric_key_prefix: str = "eval",
    ) -> Dict[str, float]:
        """
        覆盖 Trainer.evaluate：跑 generate_with_mask 全量评估.
        由 TrainingArguments.eval_strategy 自动触发（epoch / steps）.
        """
        if not self._val_datasets:
            return {}
        key = self._primary_val_key or next(iter(self._val_datasets))
        val_ds = self._val_datasets.get(key)
        if val_ds is None:
            return {}

        self.model.eval()
        unwrapped = self.model.module if hasattr(self.model, "module") else self.model
        metrics = run_eval(
            unwrapped, val_ds, collate_fn=collate_fn,
            mask_size=self._mask_size,
            batch_size=self._eval_batch_size,
            pad_token_id=self._pad_token_id,
            tokenizer=self._tokenizer,
            desc=f"[Val {key}]",
        )
        self.model.train()

        ciou, giou = metrics["ciou"], metrics["giou"]
        if _is_main():
            print(f"  [Eval {key}] cIoU={ciou:.4f}  gIoU={giou:.4f}  "
                  f"seg={metrics['seg_rate']:.3f}  n={metrics['n_samples']}  "
                  f"time={metrics['elapsed']:.0f}s")

        log_dict = {
            f"{metric_key_prefix}_ciou_{key}":     round(ciou, 4),
            f"{metric_key_prefix}_giou_{key}":     round(giou, 4),
            f"{metric_key_prefix}_seg_rate_{key}": round(metrics["seg_rate"], 4),
        }
        self.log(log_dict)

        # 保存最优
        if ciou > self.best_ciou and _is_main():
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


# ─────────────────────────────────────────────────────────────────────────────
# 参数
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--local_rank", type=int, default=-1)

    # 路径
    p.add_argument("--qwen_model_path", type=str,
                   default="/chenmei/Models/Qwen/Qwen3.5-9B")
    p.add_argument("--refcoco_root", type=str,
                   default="/chenmei/Datasets/refcoco")
    p.add_argument("--coco_image_root", type=str,
                   default="/chenmei/Datasets/coco/train2014")
    p.add_argument("--reasoning_seg_root", type=str, default=None,
                   help="ReasoningSeg 根目录（含 train/val 子目录）")
    p.add_argument("--base_output_dir", type=str,
                   default="/chenmei/Projects/Qwen3Seg/outputs")
    p.add_argument("--run_name", type=str, default=None)
    p.add_argument("--pretrained_ckpt", type=str, default=None,
                   help="从已有 .pt 权重继续微调（需与当前结构一致）")

    # 数据集选择 + 混合权重
    p.add_argument("--train_datasets", nargs="+",
                   default=["refcoco"], choices=["refcoco", "reasoning_seg"],
                   help="参与训练的数据集（可多选）")
    p.add_argument("--refcoco_names", nargs="+",
                   default=["refcoco", "refcoco+", "refcocog"],
                   help="RefCOCO 子集选择")
    p.add_argument("--refcoco_weight", type=float, default=1.0,
                   help="RefCOCO 的混合权重")
    p.add_argument("--reasoning_weight", type=float, default=1.0,
                   help="ReasoningSeg 的混合权重（样本少时调高过采样）")

    # 验证集（in-training eval 只在 primary 上做）
    p.add_argument("--val_dataset", type=str, default="refcoco",
                   choices=["refcoco", "reasoning_seg"])
    p.add_argument("--val_refcoco_name", type=str, default="refcoco",
                   help="val_dataset=refcoco 时使用哪个子集做评估")
    p.add_argument("--val_split", type=str, default="val")

    # 数据分辨率
    p.add_argument("--image_size", type=int, default=1024)
    p.add_argument("--mask_size", type=int, default=1024)

    # 模型结构
    p.add_argument("--hook_layers", type=int, nargs="+",
                   default=[3, 6, 13, 20, 26])
    p.add_argument("--num_queries", type=int, default=32)
    p.add_argument("--num_decoder_layers", type=int, default=2)

    # LoRA
    p.add_argument("--lora_r", type=int, default=64)
    p.add_argument("--lora_alpha", type=int, default=128)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--lora_target_modules", nargs="+", default=None,
                   help="LoRA 作用模块名，默认覆盖全 32 层 LLM")

    # 损失
    p.add_argument("--mask_loss_weight", type=float, default=1.5)
    p.add_argument("--aux_loss_weight", type=float, default=0.4,
                   help="第一遍 mask (Eq.15) 的 aux loss 权重")

    # Qwen3-VL-Seg decoder
    p.add_argument("--cnn_stem_channels", type=int, default=32)
    p.add_argument("--no_iterative_refine", action="store_true",
                   help="关闭 2-pass mask 迭代精化 (Eq.16-18)")
    p.add_argument("--raw_image_size", type=int, default=512,
                   help="CNNStem 输入图像 resize 目标 (拉伸不保比例)")

    # 训练
    p.add_argument("--num_epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--warmup_steps", type=int, default=200)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--save_steps", type=int, default=500)
    p.add_argument("--logging_steps", type=int, default=10)
    p.add_argument("--eval_steps", type=int, default=0,
                   help="0 表示禁用步级验证，仅 epoch-end 触发；全量 val 评估")
    p.add_argument("--eval_batch_size", type=int, default=16)
    p.add_argument("--no_gradient_checkpointing", action="store_true")

    # DeepSpeed
    p.add_argument("--deepspeed", type=str, default=None)

    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    run_name = args.run_name or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.base_output_dir, run_name)
    best_ckpt_path = os.path.join(output_dir, "best_model", "qseg_weights.pt")
    os.makedirs(output_dir, exist_ok=True)

    if _is_main():
        print(f"Experiment : {run_name}")
        print(f"Output dir : {output_dir}")

    # ── Processor ────────────────────────────────────────────────────────
    processor = AutoProcessor.from_pretrained(args.qwen_model_path)
    num_added = processor.tokenizer.add_tokens([SEG_TOKEN])
    seg_token_idx = processor.tokenizer.convert_tokens_to_ids(SEG_TOKEN)
    pad_token_id = processor.tokenizer.pad_token_id or 0
    if _is_main():
        print(f"Added {num_added} token(s). [SEG] idx={seg_token_idx}, "
              f"pad_token_id={pad_token_id}")
        processor.save_pretrained(os.path.join(output_dir, "processor"))

    # ── 模型 ─────────────────────────────────────────────────────────────
    model = QSegModel(
        qwen_model_path=args.qwen_model_path,
        hook_layers=args.hook_layers,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_target_modules=args.lora_target_modules,
        seg_token_idx=seg_token_idx,
        num_queries=args.num_queries,
        num_decoder_layers=args.num_decoder_layers,
        mask_loss_weight=args.mask_loss_weight,
        aux_loss_weight=args.aux_loss_weight,
        cnn_stem_channels=args.cnn_stem_channels,
        use_iterative_refine=not args.no_iterative_refine,
    )

    if args.pretrained_ckpt:
        if _is_main():
            print(f"Loading pretrained weights: {args.pretrained_ckpt}")
        model.load_trainable(args.pretrained_ckpt)

    # ── 打印全模型可训练参数（Qwen+LoRA / Neck / CQE / Decoder 分别统计）──
    _print_trainable_params(model)

    # ── 训练集装配 ────────────────────────────────────────────────────────
    train_cfg = {}
    if "refcoco" in args.train_datasets:
        train_cfg["refcoco"] = {
            "root":       args.refcoco_root,
            "image_root": args.coco_image_root,
            "names":      args.refcoco_names,
            "weight":     args.refcoco_weight,
        }
    if "reasoning_seg" in args.train_datasets:
        if not args.reasoning_seg_root:
            raise ValueError("--reasoning_seg_root 未指定")
        train_cfg["reasoning_seg"] = {
            "root":   args.reasoning_seg_root,
            "weight": args.reasoning_weight,
        }

    train_dataset = build_train_dataset(
        processor=processor,
        image_size=args.image_size,
        mask_size=args.mask_size,
        seg_token_idx=seg_token_idx,
        raw_image_size=args.raw_image_size,
        **train_cfg,
    )

    # ── 验证集装配（仅装 primary，其它评估走 evaluate.py）───────────────
    val_cfg = {}
    primary_val_key = None
    if args.val_dataset == "refcoco":
        val_cfg["refcoco"] = {
            "root":       args.refcoco_root,
            "image_root": args.coco_image_root,
            "names":      [args.val_refcoco_name],
            "splits":     [args.val_split],
        }
        primary_val_key = f"{args.val_refcoco_name}/{args.val_split}"
    elif args.val_dataset == "reasoning_seg":
        if not args.reasoning_seg_root:
            raise ValueError("val_dataset=reasoning_seg 但 --reasoning_seg_root 未指定")
        val_cfg["reasoning_seg"] = {
            "root":   args.reasoning_seg_root,
            "splits": [args.val_split],
        }
        primary_val_key = f"reasoning_seg/{args.val_split}"

    val_datasets = build_val_datasets(
        processor=processor,
        image_size=args.image_size,
        mask_size=args.mask_size,
        seg_token_idx=seg_token_idx,
        raw_image_size=args.raw_image_size,
        **val_cfg,
    )

    # ── TrainingArguments ────────────────────────────────────────────────
    # eval_strategy 由 eval_steps 控制:
    #   eval_steps > 0 → "steps"，每 N step 评估
    #   eval_steps = 0 → "epoch"，每个 epoch 末评估
    if args.eval_steps > 0:
        eval_strategy = "steps"
        eval_steps_arg = args.eval_steps
    else:
        eval_strategy = "epoch"
        eval_steps_arg = None

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        max_grad_norm=args.max_grad_norm,
        bf16=True,
        tf32=True,
        dataloader_num_workers=16,
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        eval_strategy=eval_strategy,
        eval_steps=eval_steps_arg,
        load_best_model_at_end=False,
        report_to="tensorboard",
        remove_unused_columns=False,
        deepspeed=args.deepspeed,
        gradient_checkpointing=False,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False,
    )

    # primary val dataset 同时传给 Trainer（自动 eval 时它需要一个 eval_dataset，
    # 虽然我们在 evaluate() 里覆盖了实际使用的数据集）
    primary_val_ds = val_datasets.get(primary_val_key) if primary_val_key else None

    trainer = QSegTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=primary_val_ds,
        data_collator=lambda b: collate_fn(b, pad_token_id=pad_token_id),
        best_ckpt_path=best_ckpt_path,
        val_datasets=val_datasets,
        primary_val_key=primary_val_key,
        mask_size=args.mask_size,
        eval_batch_size=args.eval_batch_size,
        pad_token_id=pad_token_id,
        tokenizer=processor.tokenizer,
    )

    last_ckpt = get_last_checkpoint(output_dir) if os.path.isdir(output_dir) else None
    if last_ckpt and _is_main():
        print(f"Resuming from checkpoint: {last_ckpt}")

    trainer.train(resume_from_checkpoint=last_ckpt)
    trainer.save_model(output_dir)
    if _is_main():
        print("Training complete.")


if __name__ == "__main__":
    main()

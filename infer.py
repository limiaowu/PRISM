#!/usr/bin/env python3
# =============================================================================
# infer.py
# PRISM 推理脚本, 两种模式:
#
#   1. interactive (默认): 循环 prompt 用户输入 (图像路径, 查询).
#      python infer.py --ckpt outputs/<run>/best_model/PRISM.pt
#
#   2. sample: 随机从 datasets.yaml 注册的 RefCOCO 系列抽样推理, 自动跑完.
#      python infer.py --ckpt ... --mode sample --dataset refcoco --split val \
#          --num_samples 10 --seed 42
#
# 模型结构从 ckpt 同级 config.yaml 自动读, CLI 仅控制推理模式 / 可视化.
# =============================================================================
import argparse
import os
import random
import re
import traceback
from datetime import datetime
from pathlib import Path

try:
    import readline  # noqa: F401 — 让 input() 支持退格/方向键
except ImportError:
    pass

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor

from data import SEG_TOKEN
from data.builder import build_sample_dataset
from model.prism import PRISMModel
from utils.config import (
    find_config_from_ckpt,
    find_datasets_config_from_ckpt,
    find_training_config_from_ckpt,
    load_yaml,
)


def _prompt(msg: str) -> str:
    try:
        raw = input(f"\001\033[96m\002{msg}\001\033[0m\002")
        while '\x08' in raw or '\x7f' in raw:
            raw = re.sub(r'[^\x08\x7f][\x08\x7f]', '', raw)
            raw = re.sub(r'^[\x08\x7f]', '', raw)
        return raw.strip()
    except EOFError:
        return "quit"


def load_model(ckpt_path: str, config_path: str = None, training_path: str = None):
    cfg_path = config_path or find_config_from_ckpt(ckpt_path)
    if cfg_path is None:
        raise FileNotFoundError(
            f"无法定位 config.yaml. ckpt={ckpt_path}; 请显式 --config 传入."
        )
    training_p = training_path or find_training_config_from_ckpt(ckpt_path)
    if training_p is None:
        raise FileNotFoundError(
            f"无法定位 training.yaml. ckpt={ckpt_path}; 请显式 --training 传入."
        )
    print(f"Loading model config    : {cfg_path}")
    print(f"Loading training config : {training_p}")
    cfg = load_yaml(cfg_path)
    training_cfg = load_yaml(training_p)
    model_cfg = cfg["model"]
    lora_cfg  = cfg["lora"]
    data_cfg  = training_cfg["data"]

    processor = AutoProcessor.from_pretrained(model_cfg["qwen_model_path"])
    processor.tokenizer.add_tokens([SEG_TOKEN])
    seg_token_idx = processor.tokenizer.convert_tokens_to_ids(SEG_TOKEN)
    print(f"seg_token_idx={seg_token_idx}")

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"ckpt not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hook_layers = list(ckpt.get("hook_layers", model_cfg["hook_layers"]))

    model = PRISMModel(
        qwen_model_path=model_cfg["qwen_model_path"],
        seg_token_idx=seg_token_idx,
        hook_layers=hook_layers,
        lora_r=lora_cfg["r"],
        lora_alpha=lora_cfg["alpha"],
        num_queries=model_cfg["num_queries"],
        num_decoder_layers=model_cfg["num_decoder_layers"],
        attn_implementation="sdpa",
        cnn_stem_channels=model_cfg["cnn_stem_channels"],
        use_iterative_refine=model_cfg["use_iterative_refine"],
    ).eval().cuda()
    model.load_trainable(ckpt_path)
    print(f"Loaded checkpoint: {ckpt_path}")

    return model, processor, cfg, data_cfg


@torch.no_grad()
def infer_single(model, processor, image: Image.Image, query: str,
                 mask_size: int = 1024, max_new_tokens: int = 32,
                 raw_image_size: int = 512):
    """对单张 PIL 图推理, 返回 (pred_mask_float_0_1, iou_pred, response, seg_found)."""
    device = model.get_main_device()

    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": query},
        ],
    }]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    inputs = processor(text=[text], images=[image], return_tensors="pt")
    mm_ttids = inputs.get("mm_token_type_ids")

    # raw_image: stretch resize 与训练一致
    img_r = image.resize((raw_image_size, raw_image_size), Image.BILINEAR)
    arr = np.asarray(img_r, dtype=np.float32) / 255.0
    raw_image = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)

    outputs = model.generate(
        input_ids=inputs["input_ids"].to(device),
        attention_mask=inputs["attention_mask"].to(device),
        pixel_values=inputs["pixel_values"].to(device),
        image_grid_thw=inputs["image_grid_thw"].to(device),
        raw_image=raw_image,
        mm_token_type_ids=mm_ttids.to(device) if mm_ttids is not None else None,
        mask_target_size=(mask_size, mask_size),
        max_new_tokens=max_new_tokens,
        tokenizer=processor.tokenizer,
    )

    pred = torch.sigmoid(outputs["pred_masks"][0].float()).cpu().numpy()
    iou_pred = float(outputs["iou_predictions"][0].float().cpu().item())
    response = outputs["generated_text"][0]
    seg_found = outputs["seg_found"][0]
    bbox_parsed = outputs.get("bbox_parsed", [None])[0]

    print(f"  模型回答: {response}")
    print(f"  iou_pred: {iou_pred:.4f}")
    if bbox_parsed is not None:
        print(f"  解析 bbox (normed): "
              f"[{bbox_parsed[0]:.3f}, {bbox_parsed[1]:.3f}, "
              f"{bbox_parsed[2]:.3f}, {bbox_parsed[3]:.3f}]")
    if not seg_found:
        print("  [WARN] 模型未生成 [SEG] token, 结果可能不可靠")
    return pred, iou_pred, response, seg_found


def save_results(image: Image.Image, pred: np.ndarray, iou_pred: float,
                 query: str, response: str, save_dir: str,
                 gt_mask: np.ndarray = None, true_iou: float = None,
                 ckpt_path: str = ""):
    """保存 heatmap / mask / overlay / info.txt (有 gt 时多存 gt overlay + iou)."""
    os.makedirs(save_dir, exist_ok=True)
    img_np = np.array(image.convert("RGB"))
    h, w = img_np.shape[:2]

    pred_rs = cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR)
    binary = (pred_rs > 0.5).astype(np.uint8)

    hm_u8 = (pred_rs * 255).clip(0, 255).astype(np.uint8)
    hm_bgr = cv2.applyColorMap(hm_u8, cv2.COLORMAP_HOT)
    Image.fromarray(cv2.cvtColor(hm_bgr, cv2.COLOR_BGR2RGB)).save(
        os.path.join(save_dir, "heatmap.png"))
    Image.fromarray((binary * 255).astype(np.uint8), mode="L").save(
        os.path.join(save_dir, "mask.png"))

    overlay = img_np.astype(np.float32)
    overlay[binary == 1] = (
            overlay[binary == 1] * 0.4
            + np.array([255, 60, 60], dtype=np.float32) * 0.6
    )
    Image.fromarray(overlay.clip(0, 255).astype(np.uint8)).save(
        os.path.join(save_dir, "overlay_pred.png"))

    if gt_mask is not None:
        gt_overlay = img_np.astype(np.float32)
        gt_binary = (gt_mask > 0).astype(np.uint8)
        if gt_binary.shape != (h, w):
            gt_binary = cv2.resize(gt_binary, (w, h), interpolation=cv2.INTER_NEAREST)
        gt_overlay[gt_binary == 1] = (
                gt_overlay[gt_binary == 1] * 0.4
                + np.array([60, 255, 60], dtype=np.float32) * 0.6
        )
        Image.fromarray(gt_overlay.clip(0, 255).astype(np.uint8)).save(
            os.path.join(save_dir, "overlay_gt.png"))

    with open(os.path.join(save_dir, "info.txt"), "w", encoding="utf-8") as f:
        f.write(f"Checkpoint:\n{ckpt_path}\n\n")
        f.write(f"Query:\n{query}\n\n")
        f.write(f"Response:\n{response}\n\n")
        f.write(f"iou_pred: {iou_pred:.4f}\n")
        if true_iou is not None:
            f.write(f"true_iou: {true_iou:.4f}\n")


# ─────────────────────────────────────────────────────────────────────────────

def run_interactive(model, processor, data_cfg, args):
    print("\n\033[92m交互模式. 输入 q / quit / exit 或 Ctrl+C 退出.\033[0m")
    try:
        while True:
            img_path = _prompt("\n图像路径 > ")
            if img_path.lower() in ("q", "quit", "exit", ""):
                break
            if not os.path.exists(img_path):
                print(f"  [ERR] 文件不存在: {img_path}")
                continue
            query = _prompt("查    询 > ")
            if query.lower() in ("q", "quit", "exit"):
                break
            if not query:
                print("  [ERR] 查询不能为空")
                continue
            try:
                image = Image.open(img_path).convert("RGB")
                pred, iou_pred, response, _ = infer_single(
                    model, processor, image, query,
                    mask_size=data_cfg["mask_size"],
                    max_new_tokens=args.max_new_tokens,
                    raw_image_size=data_cfg["raw_image_size"],
                )
            except Exception as e:
                print(f"  [ERR] 推理失败: {e}")
                traceback.print_exc()
                continue

            img_name = os.path.splitext(os.path.basename(img_path))[0]
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_dir = os.path.join(args.vis_dir, f"{img_name}_{ts}")
            save_results(image, pred, iou_pred, query, response,
                         save_dir, ckpt_path=args.ckpt)
            print(f"  保存: {save_dir}/")
    except KeyboardInterrupt:
        pass


def run_sample(model, processor, data_cfg, args, datasets_cfg):
    """从 datasets.yaml 里随机抽 args.num_samples 个 (image, query, gt_mask), 逐个跑."""
    ds = build_sample_dataset(
        datasets_cfg=datasets_cfg,
        dataset_name=args.dataset,
        split=args.split,
        processor=processor,
        image_size=data_cfg["image_size"],
        mask_size=data_cfg["mask_size"],
        seg_token_idx=processor.tokenizer.convert_tokens_to_ids(SEG_TOKEN),
        raw_image_size=data_cfg["raw_image_size"],
    )
    key = f"{args.dataset}/{args.split}"
    if ds is None or len(ds) == 0:
        print(f"[ERR] 数据集 {key} 为空")
        return

    rng = random.Random(args.seed)
    indices = rng.sample(range(len(ds)), min(args.num_samples, len(ds)))
    print(f"\n\033[92m采样模式: 从 {key} 抽 {len(indices)} 个样本 "
          f"(seed={args.seed}).\033[0m\n")

    sample_root = Path(args.vis_dir) / f"sample_{args.dataset}_{args.split}_" \
                                       f"{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    sample_root.mkdir(parents=True, exist_ok=True)
    ious = []

    for n, idx in enumerate(indices):
        # 直接调底层 dataset 取原图 + GT, 不经 collate
        sample = ds._build_sample(idx)
        image = Image.open(sample["image_path"]).convert("RGB")
        query = sample["question"]
        gt_mask = sample["gt_mask"]
        print(f"[{n+1}/{len(indices)}] idx={idx}  query: {query}")

        try:
            pred, iou_pred, response, _ = infer_single(
                model, processor, image, query,
                mask_size=data_cfg["mask_size"],
                max_new_tokens=args.max_new_tokens,
                raw_image_size=data_cfg["raw_image_size"],
            )
        except Exception as e:
            print(f"  [ERR] 推理失败: {e}")
            traceback.print_exc()
            continue

        # 算 true iou (在原图分辨率上)
        h, w = gt_mask.shape
        pred_rs = cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR)
        pb = (pred_rs > 0.5).astype(np.uint8)
        gb = (gt_mask > 0).astype(np.uint8)
        inter = (pb & gb).sum()
        union = (pb | gb).sum()
        true_iou = float(inter) / float(union + 1e-6) if union > 0 else 0.0
        ious.append(true_iou)
        print(f"  true_iou={true_iou:.4f}")

        save_dir = sample_root / f"{n:03d}_idx{idx}_iou{true_iou:.3f}"
        save_results(image, pred, iou_pred, query, response, str(save_dir),
                     gt_mask=gt_mask, true_iou=true_iou, ckpt_path=args.ckpt)

    if ious:
        print(f"\n[Summary] mean true_iou = {sum(ious) / len(ious):.4f}  "
              f"(n={len(ious)}, dataset={key})")
        print(f"Saved to: {sample_root}/\n")


# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="PRISM inference (interactive / sample)")
    p.add_argument("--ckpt", type=str, required=True,
                   help="PRISM.pt 路径; 自动从同级 config.yaml 读模型结构")
    p.add_argument("--config", type=str, default=None,
                   help="显式指定模型 config.yaml")
    p.add_argument("--training", type=str, default=None,
                   help="显式指定 training.yaml (仅用其 data 块)")

    p.add_argument("--mode", type=str, default="interactive",
                   choices=["interactive", "sample"],
                   help="interactive: 手动输入路径+query; sample: 从 RefCOCO 随机抽样")

    # sample 模式参数
    p.add_argument("--datasets_config", type=str, default=None,
                   help="datasets.yaml (sample 模式用; 默认从 ckpt 旁找)")
    p.add_argument("--dataset", type=str, default="refcoco",
                   help="sample 模式: 从哪个数据集抽 (datasets.yaml registry key)")
    p.add_argument("--split", type=str, default="val")
    p.add_argument("--num_samples", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)

    # 共用
    p.add_argument("--vis_dir", type=str, default="infer_vis")
    p.add_argument("--max_new_tokens", type=int, default=32)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.vis_dir, exist_ok=True)

    print("Loading model...")
    model, processor, _, data_cfg = load_model(args.ckpt, args.config, args.training)

    if args.mode == "interactive":
        run_interactive(model, processor, data_cfg, args)
    else:
        ds_cfg_path = (
                args.datasets_config
                or find_datasets_config_from_ckpt(args.ckpt)
                or "configs/datasets.yaml"
        )
        print(f"Datasets config: {ds_cfg_path}")
        datasets_cfg = load_yaml(ds_cfg_path)
        run_sample(model, processor, data_cfg, args, datasets_cfg)

    print("\n\033[93m已退出.\033[0m")


if __name__ == "__main__":
    main()

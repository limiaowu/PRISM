# =============================================================================
# infer.py
# 交互式单图推理脚本. 模型只加载一次，循环处理多张图.
#
# 用法:
#   python infer.py --ckpt /path/to/qseg_weights.pt [--vis_dir infer_vis]
#   启动后输入图像路径和查询，输入 q / quit / exit 或 Ctrl+C 退出.
# =============================================================================
import argparse
import os
import re
import traceback
from datetime import datetime

try:
    import readline  # noqa: F401 — 让 input() 支持退格/方向键
except ImportError:
    pass

import cv2
import numpy as np
import torch
from PIL import Image

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")

from transformers import AutoProcessor

from data import SEG_TOKEN
from model.qseg import QSegModel

# ── 默认路径 ──────────────────────────────────────────────────────────────────
QWEN_PATH = "/chenmei/Models/Qwen/Qwen3.5-9B"
CKPT_PATH = "/chenmei/Projects/PRISM/outputs/baseline_9B/best_model/qseg_weights.pt"
VIS_DIR   = "infer_vis"


def load_model(
        ckpt_path: str,
        num_queries: int = 32,
        num_decoder_layers: int = 2,
        lora_r: int = 64,
        lora_alpha: int = 128,
        hook_layers=None,
        cnn_stem_channels: int = 32,
        use_iterative_refine: bool = True,
):
    fallback_hooks = hook_layers or [1, 3, 6, 13, 20]

    processor = AutoProcessor.from_pretrained(QWEN_PATH)
    processor.tokenizer.add_tokens([SEG_TOKEN])
    seg_token_idx = processor.tokenizer.convert_tokens_to_ids(SEG_TOKEN)
    print(f"seg_token_idx={seg_token_idx}")

    if ckpt_path and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        hook_layers = list(ckpt.get("hook_layers", fallback_hooks))
    else:
        ckpt = None
        hook_layers = fallback_hooks

    model = QSegModel(
        qwen_model_path=QWEN_PATH,
        seg_token_idx=seg_token_idx,
        hook_layers=hook_layers,
        lora_r=lora_r, lora_alpha=lora_alpha,
        num_queries=num_queries,
        num_decoder_layers=num_decoder_layers,
        attn_implementation="sdpa",
        cnn_stem_channels=cnn_stem_channels,
        use_iterative_refine=use_iterative_refine,
    ).eval().cuda()

    if ckpt is not None:
        model.load_trainable(ckpt_path)
        print(f"Loaded checkpoint: {ckpt_path}")
    else:
        print(f"[WARN] No checkpoint at {ckpt_path}, using random weights.")
    return model, processor


@torch.no_grad()
def infer_single(model, processor, image: Image.Image, query: str,
                 mask_size: int = 1024, max_new_tokens: int = 32,
                 raw_image_size: int = 512):
    """对单张图推理，返回 (pred_mask_float_0_1, iou_pred, response, seg_found)."""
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

    # raw_image: stretch resize (与 dataset 处理一致)
    img_r = image.resize((raw_image_size, raw_image_size), Image.BILINEAR)
    arr = np.asarray(img_r, dtype=np.float32) / 255.0
    raw_image = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)

    outputs = model.generate_with_mask(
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

    pred = torch.sigmoid(outputs["pred_masks"][0].float()).cpu().numpy()  # (H, W)
    iou_pred = float(outputs["iou_predictions"][0].float().cpu().item())
    response = outputs["generated_text"][0]
    seg_found = outputs["seg_found"][0]
    bbox_parsed = outputs.get("bbox_parsed", [None])[0]

    print(f"  模型回答: {_clean_response(response)}")
    print(f"  iou_pred: {iou_pred:.4f}")
    if bbox_parsed is not None:
        print(f"  解析 bbox (normed): "
              f"[{bbox_parsed[0]:.3f}, {bbox_parsed[1]:.3f}, "
              f"{bbox_parsed[2]:.3f}, {bbox_parsed[3]:.3f}]")
    if not seg_found:
        print("  [WARN] 模型未生成 [SEG] token，结果可能不可靠")
    return pred, iou_pred, response, seg_found


def save_results(image: Image.Image, pred: np.ndarray, iou_pred: float,
                 query: str, response: str, save_dir: str, ckpt_path: str = ""):
    """保存 heatmap / mask / overlay / info.txt 到 save_dir."""
    os.makedirs(save_dir, exist_ok=True)
    img_np = np.array(image.convert("RGB"))
    h, w = img_np.shape[:2]

    # 上采样到原图分辨率
    pred_rs = cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR)
    binary = (pred_rs > 0.5).astype(np.uint8)

    # heatmap
    hm_u8 = (pred_rs * 255).clip(0, 255).astype(np.uint8)
    hm_bgr = cv2.applyColorMap(hm_u8, cv2.COLORMAP_HOT)
    Image.fromarray(cv2.cvtColor(hm_bgr, cv2.COLOR_BGR2RGB)).save(
        os.path.join(save_dir, "heatmap.png")
    )
    # binary mask
    Image.fromarray((binary * 255).astype(np.uint8), mode="L").save(
        os.path.join(save_dir, "mask.png")
    )
    # overlay
    overlay = img_np.astype(np.float32)
    overlay[binary == 1] = (
            overlay[binary == 1] * 0.4
            + np.array([255, 60, 60], dtype=np.float32) * 0.6
    )
    Image.fromarray(overlay.clip(0, 255).astype(np.uint8)).save(
        os.path.join(save_dir, "overlay.png")
    )

    with open(os.path.join(save_dir, "info.txt"), "w", encoding="utf-8") as f:
        f.write(
            f"Checkpoint:\n{ckpt_path}\n\n"
            f"Query:\n{query}\n\n"
            f"Response:\n{_clean_response(response)}\n\n"
            f"iou_pred: {iou_pred:.4f}\n"
        )
    print(f"  保存到: {save_dir}/")


_THINK_RE = re.compile(r'<think>.*?</think>', re.DOTALL)


def _clean_response(text: str) -> str:
    text = _THINK_RE.sub('', text)
    text = re.sub(r'\n{2,}', '\n', text)
    return text.strip()


def _prompt(msg: str) -> str:
    try:
        raw = input(f"\001\033[96m\002{msg}\001\033[0m\002")
        while '\x08' in raw or '\x7f' in raw:
            raw = re.sub(r'[^\x08\x7f][\x08\x7f]', '', raw)
            raw = re.sub(r'^[\x08\x7f]', '', raw)
        return raw.strip()
    except EOFError:
        return "quit"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default=CKPT_PATH)
    parser.add_argument("--vis_dir", type=str, default=VIS_DIR)
    parser.add_argument("--num_queries", type=int, default=32)
    parser.add_argument("--num_decoder_layers", type=int, default=2)
    parser.add_argument("--lora_r", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=128)
    parser.add_argument("--hook_layers", type=int, nargs="+",
                        default=[1, 3, 6, 13, 20])
    parser.add_argument("--mask_size", type=int, default=1024)
    parser.add_argument("--max_new_tokens", type=int, default=32)
    args = parser.parse_args()

    os.makedirs(args.vis_dir, exist_ok=True)

    print("Loading model...")
    model, processor = load_model(
        args.ckpt,
        num_queries=args.num_queries,
        num_decoder_layers=args.num_decoder_layers,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        hook_layers=args.hook_layers,
    )
    print("\n\033[92m模型加载完成。输入 q / quit / exit 或 Ctrl+C 退出。\033[0m")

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
                    mask_size=args.mask_size, max_new_tokens=args.max_new_tokens,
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

    except KeyboardInterrupt:
        pass
    print("\n\033[93m已退出。\033[0m")


if __name__ == "__main__":
    main()

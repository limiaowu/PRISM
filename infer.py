"""Segment one image with a trained PRISM checkpoint."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from model.loading import load_model
from utils.image_io import load_image


@torch.no_grad()
def infer_single(model, processor, image, query, mask_size, max_new_tokens, cnn_input_size):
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

    img_r = image.resize((cnn_input_size, cnn_input_size), Image.BILINEAR)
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
    return pred, iou_pred, response, seg_found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True, help="Training run directory")
    parser.add_argument("--image", required=True)
    parser.add_argument("--query", required=True, help="Full segmentation instruction")
    parser.add_argument("--output", type=Path, default=Path("outputs/prediction"))
    parser.add_argument("--max_new_tokens", type=int, default=256)
    args = parser.parse_args()

    model, processor, _, data = load_model(args.ckpt, "cuda")
    image = load_image(args.image)
    pred, iou, answer, found = infer_single(
        model, processor, image, args.query, data["mask_size"],
        args.max_new_tokens, data["cnn_input_size"],
    )
    mask = Image.fromarray((pred > 0.5).astype(np.uint8) * 255)
    mask = mask.resize(image.size, Image.Resampling.NEAREST)
    tint = Image.blend(image, Image.new("RGB", image.size, "#30ceb2"), 0.5)
    args.output.mkdir(parents=True, exist_ok=True)
    mask.save(args.output / "mask.png")
    Image.composite(tint, image, mask).save(args.output / "overlay.png")
    print(f"{answer}\n[SEG]: {found} | predicted IoU: {iou:.4f}")


if __name__ == "__main__":
    main()

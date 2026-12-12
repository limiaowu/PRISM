from typing import Dict, List

import torch


def collate_fn(batch: List[Dict], pad_token_id: int = 0) -> Dict:
    max_len = max(x["input_ids"].shape[0] for x in batch)
    has_mm_ttids = all("mm_token_type_ids" in x for x in batch)

    input_ids_list, attn_mask_list, labels_list, mm_ttids_list = [], [], [], []
    for x in batch:
        pad_len = max_len - x["input_ids"].shape[0]
        input_ids_list.append(torch.cat([
            torch.full((pad_len,), pad_token_id, dtype=torch.long),
            x["input_ids"],
        ]))
        attn_mask_list.append(torch.cat([
            torch.zeros(pad_len, dtype=torch.long),
            x["attention_mask"],
        ]))
        labels_list.append(torch.cat([
            torch.full((pad_len,), -100, dtype=torch.long),
            x["labels"],
        ]))
        if has_mm_ttids:
            mm_ttids_list.append(torch.cat([
                torch.zeros(pad_len, dtype=torch.long),
                x["mm_token_type_ids"],
            ]))

    out = {
        "input_ids":      torch.stack(input_ids_list),
        "attention_mask": torch.stack(attn_mask_list),
        "pixel_values":   torch.cat([x["pixel_values"] for x in batch], dim=0),
        "image_grid_thw": torch.cat(
            [x["image_grid_thw"].unsqueeze(0) for x in batch], dim=0,
        ),
        "labels":         torch.stack(labels_list),
        "gt_masks":       torch.stack([x["gt_masks"] for x in batch]),
        "image_path":     [x["image_path"] for x in batch],
        "bbox_norm":      torch.stack([x["bbox_norm"] for x in batch]),
        "raw_image":      torch.stack([x["raw_image"] for x in batch]),
    }
    if has_mm_ttids:
        out["mm_token_type_ids"] = torch.stack(mm_ttids_list)
    return out

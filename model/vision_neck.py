"""Capture pre-merger blocks and post-merger tokens in the same visual pass."""

from typing import Dict, List

import torch


class Qwen35VisionFeatureExtractor:
    """Collect the selected pre-merger ViT block outputs."""

    def __init__(self, visual_model, hook_layers: List[int]):
        self.visual_model = visual_model
        self.hook_layers = hook_layers
        self.features: Dict[int, torch.Tensor] = {}
        self._hooks = []
        self._register_hooks()

    def _register_hooks(self):
        for layer_idx in self.hook_layers:
            hook = self.visual_model.blocks[layer_idx].register_forward_hook(
                self._make_hook(layer_idx)
            )
            self._hooks.append(hook)

    def _make_hook(self, layer_idx: int):
        def hook_fn(module, args, output):
            self.features[layer_idx] = output
        return hook_fn

    def get_features(self) -> Dict[int, torch.Tensor]:
        return self.features

    def clear(self):
        self.features = {}

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []


class TmmExtractor:
    """Capture post-merger visual tokens without detaching ViT gradients."""

    def __init__(self, visual_model):
        self.tmm: torch.Tensor = None
        self._hook = visual_model.merger.register_forward_hook(self._hook_fn)

    def _hook_fn(self, module, args, output):
        self.tmm = output

    def get(self) -> torch.Tensor:
        return self.tmm

    def clear(self):
        self.tmm = None

    def remove(self):
        self._hook.remove()

    @staticmethod
    def reshape_to_2d(
            tmm_seq: torch.Tensor,
            grid_thw: torch.Tensor,
            merge_size: int = 2,
            target_size: int = 64,
    ) -> torch.Tensor:
        """Align variable-sized image grids before stacking them into a batch."""
        import torch.nn.functional as F
        out = []
        offset = 0
        tgt = (target_size, target_size)
        for b in range(grid_thw.shape[0]):
            t, h_pre, w_pre = [int(x) for x in grid_thw[b].tolist()]
            h_post = h_pre // merge_size
            w_post = w_pre // merge_size
            n_tokens = t * h_post * w_post
            feat = tmm_seq[offset: offset + n_tokens]
            if t > 1:
                feat = feat.reshape(t, h_post * w_post, -1).mean(0)
            feat = feat.reshape(h_post, w_post, -1).permute(2, 0, 1).unsqueeze(0)
            if feat.shape[-2:] != tgt:
                feat = F.interpolate(
                    feat.float(), size=tgt, mode="bilinear", align_corners=False,
                ).to(tmm_seq.dtype)
            out.append(feat)
            offset += n_tokens
        return torch.cat(out, dim=0)

# =============================================================================
# model/vision_neck.py
# Hook 工具:
#   - Qwen35VisionFeatureExtractor : 在 ViT block 之间 hook 多层 pre-merger 特征
#                                    (用作 {F_vis^l} 喂给 SpatialFeatureInjector)
#   - TmmExtractor                 : hook 视觉编码器的最终输出 T_mm (post-merger),
#                                    用于 §3.2.1 Eq.5-6 的 F_mem = T_mm' + F_fuse + P_mem
# =============================================================================
from typing import Dict, List

import torch


class Qwen35VisionFeatureExtractor:
    """
    在 Qwen3.5 ViT 的 merger 之前 hook 出多层特征.
    对 1024×1024 图像 (patch 16): 每层输出 (64×64, 1152), 对应 64×64 空间网格.
    """

    def __init__(self, visual_model, hook_layers: List[int] = [6, 13, 20, 26]):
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
    """
    Hook Qwen3.5 视觉路径里的 merger 输出, 拿到 T_mm —— 即 LLM 见到的那份
    post-merger 视觉 embedding (论文 §3.2.1 Eq.5).

    Qwen3.5-VL 的视觉路径:
        pixel_values → ViT blocks → merger (2×2 spatial reduce + 投影到 LLM 维度)
                                     → (N_post_merger, 4096) → 喂给 LLM
    本类构造时传入的 target_module 应优先是 visual.merger; 若不存在则退化为整个
    visual_model. 注意 visual.forward 在 Qwen3.5-VL 上返回 BaseModelOutputWithPooling
    对象 (不是裸 tensor), 因此 _hook_fn 做了多种 output 形态的兼容.
    """

    def __init__(self, visual_model):
        self.tmm: torch.Tensor = None
        # 优先 hook merger (输出确定是 tensor); 退化到 visual 时 _hook_fn 兼容 dataclass
        target = visual_model.merger if hasattr(visual_model, "merger") else visual_model
        self._hook = target.register_forward_hook(self._hook_fn)

    def _hook_fn(self, module, args, output):
        # 兼容 3 种 output: tensor / tuple/list / BaseModelOutput(dataclass)
        if isinstance(output, torch.Tensor):
            self.tmm = output
        elif isinstance(output, (tuple, list)):
            self.tmm = output[0]
        elif hasattr(output, "last_hidden_state"):
            self.tmm = output.last_hidden_state
        else:
            self.tmm = None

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
        """
        (N_post, D) → (B, D, target_size, target_size).

        Args:
            tmm_seq     : visual 输出, 形如 (sum_b t_b·H_post_b·W_post_b, D)
            grid_thw    : (B, 3) pre-merger 网格 [T, H_pre, W_pre]
            merge_size  : merger 空间下采样倍数 (Qwen3.5-VL 默认 2)
            target_size : 各样本统一对齐尺寸. Qwen smart_resize 保比例 → 各样本
                          h_post/w_post 不同, 不对齐 batch cat 会失败. 默认 64
                          与 SpatialFeatureInjector.target_size 一致.
        Returns:
            (B, D, target_size, target_size)
        """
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
            # 统一对齐: 跨样本能直接 cat
            if feat.shape[-2:] != tgt:
                feat = F.interpolate(
                    feat.float(), size=tgt, mode="bilinear", align_corners=False,
                ).to(tmm_seq.dtype)
            out.append(feat)
            offset += n_tokens
        return torch.cat(out, dim=0)

# =============================================================================
# utils/dist.py
# 单一来源的 is_main() 判断, 各模块统一从这里 import.
#
# 用 dist.get_rank() (全局 rank) 而不是 local_rank, 多节点训练时只有真正的
# rank-0 (全局) 才会写 ckpt / csv / 日志, 避免每个节点都各写一份.
# =============================================================================
import os

import torch.distributed as dist


def is_main() -> bool:
    """rank-0 (全局) 返回 True; 非分布式时 LOCAL_RANK==0 也返回 True."""
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank() == 0
    return int(os.environ.get("LOCAL_RANK", 0)) == 0

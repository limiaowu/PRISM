import os

import torch.distributed as dist


def is_main() -> bool:
    """Identify global rank zero, including before distributed initialization."""
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank() == 0
    return int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", 0))) == 0

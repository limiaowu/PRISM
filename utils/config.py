# =============================================================================
# utils/config.py
# YAML 配置加载、CLI override 合并、实验启动时拷贝到 output_dir.
#
# 约定:
#   - 模型 + 数据 + 训练超参全部走 yaml (configs/qwen_*.yaml)
#   - 数据集注册表独立 (configs/datasets.yaml), 可被多个模型 config 共用
#   - 实验启动时把 model config 拷到 output_dir/config.yaml, 同时把 datasets.yaml
#     也拷过去, 复现实验时无需依赖原仓库的 configs/
#   - evaluate.py / infer.py 通过 ckpt 路径自动定位拷贝过来的 config.yaml
# =============================================================================
import shutil
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


def load_yaml(path: str) -> Dict[str, Any]:
    """加载 yaml 文件为 dict."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def save_yaml(data: Dict[str, Any], path: str) -> None:
    """写 yaml 文件 (保持嵌套顺序, 无 anchor / alias)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True, default_flow_style=False)


def copy_configs_to_output(
        model_config_path: str,
        training_config_path: str,
        datasets_config_path: str,
        output_dir: str,
) -> None:
    """
    实验启动时把三份 config 拷到 output_dir/configs/ 下, 方便回溯改了哪些参数.
    若同名文件已存在 (例如断点续训), 不覆盖.
    """
    cfg_dir = Path(output_dir) / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    for src, dst_name in [
        (model_config_path, "model.yaml"),  # 模型 + LoRA
        (training_config_path, "training.yaml"),  # data + train + val + loss + training + ds
        (datasets_config_path, "datasets.yaml"),  # 路径常量 + 数据集注册表
    ]:
        dst = cfg_dir / dst_name
        if not dst.exists():
            shutil.copyfile(src, dst)


def _find_sibling(ckpt_path: str, *filenames: str) -> Optional[str]:
    """
    从 ckpt 路径往上若干层找 filename, 优先在 configs/ 子目录里找.
    多个 filenames 时按顺序匹配 (前面的优先), 用于"新名优先、旧名兜底".
    兼容布局:
        新: <run>/configs/{model,training,datasets}.yaml
        旧: <run>/configs/config.yaml (旧的模型 config 文件名)
        更旧: <run>/{model,training,datasets,config}.yaml (拷贝未进 configs/ 子目录前的版本)
    """
    p = Path(ckpt_path).resolve()
    for parent in [p.parent, p.parent.parent, p.parent.parent.parent]:
        for filename in filenames:
            for cand in [parent / "configs" / filename, parent / filename]:
                if cand.exists():
                    return str(cand)
    return None


def find_config_from_ckpt(ckpt_path: str) -> Optional[str]:
    """从 <run>/best_model/PRISM.pt 反查模型 config (model.yaml 新名优先, 旧 config.yaml 兜底)."""
    return _find_sibling(ckpt_path, "model.yaml")


def find_training_config_from_ckpt(ckpt_path: str) -> Optional[str]:
    """从 ckpt 反查 <run>/training.yaml (data + 训练超参)."""
    return _find_sibling(ckpt_path, "training.yaml")


def find_datasets_config_from_ckpt(ckpt_path: str) -> Optional[str]:
    """从 ckpt 反查 <run>/datasets.yaml."""
    return _find_sibling(ckpt_path, "datasets.yaml")


def str2bool(v) -> bool:
    """argparse 友好的 bool 解析: 接受 'true'/'false' 字符串以及 Python bool."""
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("true", "1", "yes", "y", "t"):
        return True
    if s in ("false", "0", "no", "n", "f"):
        return False
    raise ValueError(f"Cannot interpret {v!r} as bool")

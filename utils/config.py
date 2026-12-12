import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Union

import yaml


def load_yaml(path: str) -> Dict[str, Any]:
    """Load a YAML configuration."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


CONFIGS_DIRNAME = "configs"
MODEL_CONFIG_NAME = "model.yaml"
TRAINING_CONFIG_NAME = "training.yaml"
DATASETS_CONFIG_NAME = "datasets.yaml"
PROCESSOR_DIRNAME = "processor"
BEST_MODEL_DIRNAME = "best_model"
CKPT_FILENAME = "PRISM.pt"
BEST_METRIC_FILENAME = "best_metric.json"
EVAL_DIRNAME = "eval"


@dataclass(frozen=True)
class RunLayout:
    """Paths shared by training and inference."""

    root: Path

    @property
    def configs_dir(self) -> Path:
        return self.root / CONFIGS_DIRNAME

    @property
    def model_config(self) -> Path:
        return self.configs_dir / MODEL_CONFIG_NAME

    @property
    def training_config(self) -> Path:
        return self.configs_dir / TRAINING_CONFIG_NAME

    @property
    def datasets_config(self) -> Path:
        return self.configs_dir / DATASETS_CONFIG_NAME

    @property
    def processor_dir(self) -> Path:
        return self.root / PROCESSOR_DIRNAME

    @property
    def best_ckpt(self) -> Path:
        return self.root / BEST_MODEL_DIRNAME / CKPT_FILENAME

    @property
    def eval_dir(self) -> Path:
        return self.root / EVAL_DIRNAME


def run_layout(run_dir: Union[str, Path]) -> RunLayout:
    """Resolve paths relative to the run directory."""
    return RunLayout(Path(run_dir).resolve())


def write_run_configs(
        layout: RunLayout,
        model_config_path: str,
        training_config_path: str,
        datasets_config_path: str,
) -> None:
    layout.configs_dir.mkdir(parents=True, exist_ok=True)
    for src, dst in [
        (model_config_path, layout.model_config),
        (training_config_path, layout.training_config),
        (datasets_config_path, layout.datasets_config),
    ]:
        if Path(src).resolve() != dst.resolve():
            shutil.copyfile(src, dst)

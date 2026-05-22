#!/usr/bin/env python3
# =============================================================================
# utils/plot_metrics.py
# 读 metrics/val_metrics.csv 画 val_ciou 折线图.
#
# 设计要点 (PRISM 训练曲线通常在前几个 eval 急剧上升, 后续 plateau ±0.001-0.003):
#   - 固定 16:9 (或 4:3) 图比例, 不随点数缩放, 避免 plateau 撑爆宽度
#   - 标签筛选: 只标 首点 / 最后点 / best 点 / 与上一个标注点差距 >= threshold 的点
#     其余点仍画圆点 (小一些) 但不写数字, 曲线形状信息保留, 视觉干净
#   - Best 点高亮: 红色大点 + 加粗标签 + 横向虚线引向 y 轴
#   - Y 轴拉紧到实际数据范围 ± 余量, 配合更密的次刻度
#
# 用法:
#   python -m utils.plot_metrics outputs/baseline_0.8B/metrics
#   python -m utils.plot_metrics outputs/baseline_0.8B/metrics --threshold 0.005
#   python -m utils.plot_metrics outputs/baseline_0.8B/metrics --aspect 4:3
#
# 程序调用 (train.py 结束时):
#   from utils.plot_metrics import plot_val_ciou
#   plot_val_ciou("outputs/baseline_0.8B/metrics")
# =============================================================================
import argparse
import csv
from pathlib import Path
from typing import List, Set, Tuple


def _read_val_csv(csv_path: Path) -> Tuple[List[int], List[float]]:
    """读 val_metrics.csv 返回 (steps, ciou) 两个 list, 跳过缺值行."""
    steps, ciou = [], []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                s = int(row["step"])
                c = float(row["val_ciou"])
            except (TypeError, ValueError, KeyError):
                continue
            steps.append(s)
            ciou.append(c)
    return steps, ciou


def _select_label_indices(ciou: List[float], threshold: float) -> Set[int]:
    """
    选择需要标注 cIoU 数值的点索引.

    保留:
        - 首点 (0)
        - 最后点 (n-1)
        - best 点
        - 与"上一个被标注点的 cIoU"差距 >= threshold 的点 (代表显著变化)
    其余点仍画圆点, 但不标数字.
    """
    n = len(ciou)
    if n == 0:
        return set()
    best_i = max(range(n), key=lambda i: ciou[i])
    selected: Set[int] = {0, n - 1, best_i}

    last_labeled_val = ciou[0]
    for i in range(1, n):
        if abs(ciou[i] - last_labeled_val) >= threshold:
            selected.add(i)
            last_labeled_val = ciou[i]
    return selected


def _parse_aspect(s: str) -> Tuple[float, float]:
    """'16:9' / '4:3' → (w, h) 英寸. 宽度固定 12 in."""
    try:
        a, b = s.split(":")
        ratio = float(a) / float(b)
    except Exception:
        raise ValueError(f"--aspect 格式应为 'W:H' (如 16:9), 收到 {s!r}")
    width = 12.0
    return (width, width / ratio)


def plot_val_ciou(
        metrics_dir: str,
        out_path: str = None,
        title: str = None,
        threshold: float = 0.003,
        aspect: str = "16:9",
) -> str:
    """
    画 val_ciou 折线图. 返回输出文件路径.

    Args:
        metrics_dir : 含 val_metrics.csv 的目录
        out_path    : 输出 png; 默认 {metrics_dir}/val_ciou.png
        title       : 图标题; 默认用 metrics_dir 的父目录名 (实验名)
        threshold   : 标签筛选阈值, 与上个被标注点差距 < threshold 则不标数字 (默认 0.003)
        aspect      : 'W:H', 默认 16:9 (宽度固定 12 英寸)
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    metrics_path = Path(metrics_dir)
    csv_path = metrics_path / "val_metrics.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"val_metrics.csv not found in {metrics_path}")

    steps, ciou = _read_val_csv(csv_path)
    if not steps:
        raise ValueError(f"No valid rows in {csv_path}")

    out = Path(out_path) if out_path is not None else metrics_path / "val_ciou.png"
    out.parent.mkdir(parents=True, exist_ok=True)

    if title is None:
        title = metrics_path.parent.name or "val_ciou"

    best_i = max(range(len(ciou)), key=lambda i: ciou[i])
    best_step, best_val = steps[best_i], ciou[best_i]
    label_idx = _select_label_indices(ciou, threshold)

    fig, ax = plt.subplots(figsize=_parse_aspect(aspect), dpi=120)

    # 曲线本体 (不带 marker, marker 单独画以区分 labeled / unlabeled)
    ax.plot(steps, ciou, linewidth=1.6, color="#1f77b4", zorder=2)
    # 未标注点: 小灰点 (信息保留但视觉淡化)
    unlabeled = [i for i in range(len(steps)) if i not in label_idx]
    if unlabeled:
        ax.scatter([steps[i] for i in unlabeled], [ciou[i] for i in unlabeled],
                   s=14, color="#1f77b4", alpha=0.6, zorder=3)
    # 标注点 (非 best): 蓝色大点
    other_labeled = [i for i in label_idx if i != best_i]
    if other_labeled:
        ax.scatter([steps[i] for i in other_labeled], [ciou[i] for i in other_labeled],
                   s=40, color="#1f77b4", zorder=4, edgecolor="white", linewidth=0.8)
    # Best 点: 红色高亮
    ax.scatter([best_step], [best_val], s=90, color="#d62728", zorder=6,
               edgecolor="white", linewidth=1.0)

    # 标签
    for i in label_idx:
        s, c = steps[i], ciou[i]
        is_best = (i == best_i)
        ax.annotate(
            f"{c:.4f}", xy=(s, c),
            xytext=(0, 14 if is_best else 10), textcoords="offset points",
            ha="center",
            fontsize=10 if is_best else 8.5,
            fontweight="bold" if is_best else "normal",
            color="#d62728" if is_best else "#222",
        )

    # Best 横向虚线引向 y 轴
    ax.axhline(best_val, color="#d62728", linestyle="--", linewidth=0.7,
               alpha=0.45, zorder=1)

    # 坐标轴
    ax.set_xlabel("Step")
    ax.set_ylabel("val cIoU")
    ax.set_title(f"{title}  (best {best_val:.4f} @ step {best_step})")
    ax.grid(True, which="major", alpha=0.3)
    ax.grid(True, which="minor", alpha=0.12)

    # Y 轴拉紧 + 更密刻度
    span = max(ciou) - min(ciou)
    pad_low  = max(0.01, span * 0.08)
    pad_high = max(0.02, span * 0.12)
    y_lo = max(0.0, min(ciou) - pad_low)
    y_hi = min(1.0, max(ciou) + pad_high)
    ax.set_ylim(y_lo, y_hi)

    # 自适应刻度密度 (data span 越窄, 主刻度越细)
    if span <= 0.05:
        major, minor = 0.01, 0.002
    elif span <= 0.15:
        major, minor = 0.02, 0.005
    else:
        major, minor = 0.05, 0.01
    ax.yaxis.set_major_locator(MultipleLocator(major))
    ax.yaxis.set_minor_locator(MultipleLocator(minor))

    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return str(out)


def main():
    p = argparse.ArgumentParser(description="Plot val_ciou curve from metrics csv")
    p.add_argument("metrics_dir", type=str,
                   help="Directory containing val_metrics.csv")
    p.add_argument("--out", type=str, default=None,
                   help="Output png path (default: {metrics_dir}/val_ciou.png)")
    p.add_argument("--title", type=str, default=None)
    p.add_argument("--threshold", type=float, default=0.003,
                   help="标签筛选阈值, 与上个标注点 cIoU 差距 < 此值则不标数字 (默认 0.003)")
    p.add_argument("--aspect", type=str, default="16:9",
                   help="图比例 'W:H', 默认 16:9 (宽度固定 12 英寸)")
    args = p.parse_args()

    out = plot_val_ciou(
        args.metrics_dir, args.out, args.title,
        threshold=args.threshold, aspect=args.aspect,
    )
    print(f"Plot saved: {out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# =============================================================================
# utils/plot_compare.py
# 跨实验 val_ciou 对比图 (多 run 一张图).
#
# 设计要点 (避免多条线 best 点彼此挤):
#   - 不在 best 点旁标数字 (多线时极易重叠), best 数值统一进图例
#   - best 点用 white-edged 大圆点高亮, 颜色匹配各自曲线
#   - 颜色 tab10 前 N 色, 区分度高 + 色觉友好
#   - 图例显示 "name (best 0.XXXX @ step XXXX)", 一目了然哪条线对应哪个模型
#   - 自适应 y 轴 + 密刻度 (与单图脚本一致)
#
# 用法:
#   python -m utils.plot_compare outputs/baseline_0.8B outputs/baseline_2B outputs/baseline_9B
#
#   # 自定义图例标签
#   python -m utils.plot_compare \
#       outputs/baseline_0.8B outputs/baseline_2B outputs/baseline_9B \
#       --labels 0.8B 2B 9B
#
#   # 自定义输出 / 标题 / 比例
#   python -m utils.plot_compare outputs/baseline_0.8B outputs/baseline_2B \
#       --out compare.png --title "PRISM scaling" --aspect 16:9
# =============================================================================
import argparse
from pathlib import Path
from typing import List, Optional

from .plot_metrics import _parse_aspect, _read_val_csv


# 色觉友好 + 区分度高 (tab10 子集)
_PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
            "#e377c2", "#17becf"]


def plot_compare(
        run_dirs: List[str],
        out_path: str = "comparison.png",
        labels: Optional[List[str]] = None,
        title: str = "PRISM val cIoU comparison",
        aspect: str = "16:9",
) -> str:
    """
    画多 run 对比图. 返回输出路径.

    Args:
        run_dirs : 每个 run 目录 (含 metrics/val_metrics.csv)
        out_path : 输出 png 路径
        labels   : 每条线的图例名; 默认用 dir basename
        title    : 图标题
        aspect   : 'W:H', 默认 16:9
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator

    if labels is None:
        labels = [Path(d).name for d in run_dirs]
    if len(labels) != len(run_dirs):
        raise ValueError(
            f"--labels 数量 ({len(labels)}) 与 run_dirs 数量 ({len(run_dirs)}) 不一致.\n"
            f"  labels   = {labels}\n"
            f"  run_dirs = {list(run_dirs)}\n"
            f"  检查是否漏了一个 run_dir, 或者多写了一个 label."
        )

    # 读所有 csv
    series = []  # [(label, color, steps, ciou, best_i)]
    for i, (label, run) in enumerate(zip(labels, run_dirs)):
        csv_path = Path(run) / "metrics" / "val_metrics.csv"
        if not csv_path.exists():
            print(f"[WARN] {csv_path} 不存在, 跳过 {label}")
            continue
        steps, ciou = _read_val_csv(csv_path)
        if not steps:
            print(f"[WARN] {csv_path} 没有有效行, 跳过 {label}")
            continue
        best_i = max(range(len(ciou)), key=lambda k: ciou[k])
        series.append((label, _PALETTE[i % len(_PALETTE)], steps, ciou, best_i))

    if not series:
        raise RuntimeError("没有可画的 run, 全部缺 metrics/val_metrics.csv")

    fig, ax = plt.subplots(figsize=_parse_aspect(aspect), dpi=120)
    all_ciou: List[float] = []
    legend_handles = []

    for label, color, steps, ciou, best_i in series:
        all_ciou.extend(ciou)
        best_step, best_val = steps[best_i], ciou[best_i]

        # 主曲线 (小 marker, 不标每点数字)
        ax.plot(steps, ciou,
                linewidth=1.6, color=color,
                marker="o", markersize=3.5, alpha=0.85, zorder=2)

        # best 点高亮 (不标数字, 避免多线 best 互相挤; 数值在图例里)
        ax.scatter([best_step], [best_val],
                   s=110, color=color, zorder=5,
                   edgecolor="white", linewidth=1.4)

        # 图例条目
        legend_handles.append(Line2D(
            [0], [0], color=color, marker="o", lw=2, ms=6,
            label=f"{label}  (best {best_val:.4f} @ step {best_step})",
        ))

    ax.legend(handles=legend_handles, loc="lower right",
              fontsize=10, framealpha=0.92)

    # 自适应 y 轴 + 密刻度
    span = max(all_ciou) - min(all_ciou)
    pad_low  = max(0.01, span * 0.06)
    pad_high = max(0.025, span * 0.12)
    y_lo = max(0.0, min(all_ciou) - pad_low)
    y_hi = min(1.0, max(all_ciou) + pad_high)
    ax.set_ylim(y_lo, y_hi)

    if span <= 0.05:
        major, minor = 0.01, 0.002
    elif span <= 0.15:
        major, minor = 0.02, 0.005
    else:
        major, minor = 0.05, 0.01
    ax.yaxis.set_major_locator(MultipleLocator(major))
    ax.yaxis.set_minor_locator(MultipleLocator(minor))

    ax.set_xlabel("Step")
    ax.set_ylabel("val cIoU")
    ax.set_title(title)
    ax.grid(True, which="major", alpha=0.3)
    ax.grid(True, which="minor", alpha=0.12)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return str(out)


def main():
    p = argparse.ArgumentParser(
        description="Plot multi-run val_ciou comparison",
    )
    p.add_argument("run_dirs", nargs="+",
                   help="多个 run 目录 (每个需含 metrics/val_metrics.csv)")
    p.add_argument("--out", type=str, default="comparison.png",
                   help="输出 png 路径 (默认 comparison.png)")
    p.add_argument("--labels", nargs="+", default=None,
                   help="每条线的图例标签; 默认用 dir basename")
    p.add_argument("--title", type=str, default="PRISM val cIoU comparison")
    p.add_argument("--aspect", type=str, default="16:9",
                   help="图比例 W:H, 默认 16:9")
    args = p.parse_args()

    out = plot_compare(args.run_dirs, args.out, args.labels, args.title, args.aspect)
    print(f"Plot saved: {out}")


if __name__ == "__main__":
    main()

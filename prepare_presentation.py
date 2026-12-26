"""Export E6 comparison tables and presentation figures from completed result files."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from plot_results import COLORS, read, save


ROOT = Path(__file__).resolve().parent
MODELS = {"LR": "逻辑回归", "RF": "随机森林"}
FAULTS = {"random": "随机选取热点", "common": "按训练出现频率选取热点"}
INK = "#25384B"
MUTED = "#516575"
GRID = "#E2E8EE"


def plot_style():
    installed = {font.name for font in fontManager.ttflist}
    fonts = ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei")
    font = next((name for name in fonts if name in installed), None)
    if font is None:
        raise RuntimeError("Install a Chinese font such as Noto Sans CJK SC for the Chinese figures.")
    plt.rcParams.update({
        "font.family": [font, "DejaVu Sans"], "svg.fonttype": "path",
        "font.size": 12, "text.color": INK, "axes.labelcolor": INK,
        "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#ADC0CD", "xtick.color": MUTED, "ytick.color": MUTED,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def draw_test_curves(directory, tests, n, repeats):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), sharey=True)
    for ax, (fault, title) in zip(axes, FAULTS.items(), strict=True):
        for name, label in MODELS.items():
            rows = tests.loc[(tests.model == name) & tests.fault.isin(["clean", fault])].sort_values("k")
            x, y = rows.k, 100 * rows.accuracy
            err = rows.fault_group_sd_pp if fault == "random" else None
            ax.errorbar(x, y, yerr=err, color=COLORS[name], label=label, capsize=4,
                        linewidth=2.2, marker="o" if name == "LR" else "s", markersize=6)
            ax.annotate(f"{y.iloc[-1]:.2f}%", (x.iloc[-1], y.iloc[-1]), xytext=(9, 0),
                        textcoords="offset points", va="center", color=COLORS[name], fontsize=11,
                        fontweight="bold")
        ax.set(title=title, xlabel="停用热点数", xticks=sorted(tests.k.unique()))
        ax.set_xlim(-.8, tests.k.max() + 4)
        ax.grid(axis="y", color=GRID, linewidth=.8)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    axes[0].set_ylabel("楼栋与楼层联合准确率")
    axes[0].legend(loc="lower left", frameon=False, ncols=2)
    fig.subplots_adjust(left=.09, right=.97, top=.80, bottom=.22, wspace=.18)
    fig.suptitle("官方测试集的热点失效曲线", fontsize=20, fontweight="bold", y=.97)
    fig.text(.09, .045,
             f"官方测试 {n:,} 条扫描。左图误差条为 {repeats} 组随机故障的标准差。随机森林对三个训练种子的成绩取平均。",
             color=MUTED, fontsize=10)
    save(fig, directory, "e6_测试故障曲线")


def draw_drop_comparison(directory, comparison, k):
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.65), sharey=True)
    width = .32
    for ax, (fault, title) in zip(axes, FAULTS.items(), strict=True):
        for i, (model, label) in enumerate(MODELS.items()):
            row, = comparison.loc[
                (comparison.model == model) & (comparison.fault == fault) & (comparison.k == k)
            ].itertuples()
            bars = ax.bar(np.arange(2) + (i - .5) * width,
                          [row.accuracy_drop_pp_dev, row.accuracy_drop_pp_test],
                          width=width, color=COLORS[model], label=label)
            ax.bar_label(bars, fmt="%.2f", padding=4, color=COLORS[model], fontsize=12)
        ax.set(title=title, xticks=[0, 1], xticklabels=["五折开发验证", "官方测试"])
        ax.set_xlim(-.6, 1.6)
        ax.set_ylim(0, 1.13 * comparison[["accuracy_drop_pp_dev", "accuracy_drop_pp_test"]].max().max())
        ax.grid(axis="y", color=GRID, linewidth=.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("相对正常扫描的下降（百分点）")
    axes[0].legend(frameon=False, loc="upper center", ncols=2)
    fig.subplots_adjust(left=.10, right=.96, top=.80, bottom=.22, wspace=.18)
    fig.suptitle(f"停用 {k} 个热点时的准确率降幅", fontsize=20, fontweight="bold", y=.97)
    fig.text(.10, .045, "降幅在各自的验证集或测试集内配对计算。常见热点故障的降幅排序在官方测试中翻转。",
             color=MUTED, fontsize=10)
    save(fig, directory, "e6_开发与测试降幅")


def draw_local_failure(directory, tests, recall, k):
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12.6, 4.9), gridspec_kw={"width_ratios": [1, 1.75]},
    )
    doses = tests.loc[(tests.model == "LR") & (tests.k == k)].set_index("fault").loc[["random", "common"]]
    amounts = doses.mean_lost / doses.affected_fraction
    bars = left.bar([0, 1], amounts, width=.54, color=["#809AB0", "#334D63"])
    left.bar_label(bars, labels=[f"{value:.2f} 条" for value in amounts], padding=6)
    left.set(xticks=[0, 1], xticklabels=[f"随机 {k}", f"常见 {k}"], ylim=(0, amounts.max() * 1.28),
             title="每条受影响扫描丢失的信号")
    for i, fraction in enumerate(doses.affected_fraction):
        left.text(i, amounts.iloc[i] / 2, f"{fraction:.1%}\n扫描受影响", ha="center",
                  va="center", fontsize=10, color="white", fontweight="bold")
    left.spines["left"].set_visible(False)
    left.set_yticks([])

    labels, ticks = [], []
    for i, label in enumerate(("2_1", "2_2")):
        for j, model in enumerate(MODELS):
            rows = recall.loc[(recall.label == label) & (recall.model == model)].set_index("condition")
            clean, failed = 100 * rows.loc[["clean", f"common{k}"], "recall"]
            y = i * 2.5 + j
            ticks.append(y)
            labels.append(f"{label} · {model}")
            color = COLORS[model]
            right.plot([failed, clean], [y, y], color=color, linewidth=2, alpha=.76)
            right.plot(failed, y, "o", color=color, markersize=7)
            right.plot(clean, y, "o", markerfacecolor="white", markeredgecolor=color,
                       markeredgewidth=1.6, markersize=7)
            for x, delta, align in ((failed, -7, "right"), (clean, 7, "left")):
                right.annotate(f"{x:.1f}%", (x, y), xytext=(delta, 0), textcoords="offset points",
                               ha=align, va="center", color=color, fontsize=10)
    right.set(title="楼栋 2 的两层召回率", xlim=(14, 112), ylim=(4.1, -.65),
              yticks=ticks, yticklabels=labels, xticks=[20, 40, 60, 80, 100])
    right.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    right.grid(axis="x", color=GRID, linewidth=.8)
    right.set_axisbelow(True)
    handles = [
        Line2D([], [], linestyle="", marker="o", markerfacecolor="white",
               markeredgecolor=INK, label="正常扫描"),
        Line2D([], [], linestyle="", marker="o", color=INK, label=f"常见 {k} 个热点失效"),
    ]
    right.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(.48, -.11), ncols=2)
    counts = recall.loc[(recall.model == "LR") & (recall.condition == "clean")].set_index("label").support
    fig.subplots_adjust(left=.07, right=.96, top=.79, bottom=.25, wspace=.58)
    fig.suptitle(f"同样停用 {k} 个热点，丢失的信号量不同", fontsize=20, fontweight="bold", y=.97)
    fig.text(.07, .035, f"官方测试集。楼栋楼层 2_1 有 {counts['2_1']} 条扫描，2_2 有 {counts['2_2']} 条。",
             color=MUTED, fontsize=10)
    save(fig, directory, "e6_信号损失与楼层召回")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, default=ROOT / "results" / "development")
    parser.add_argument("--final", type=Path, default=ROOT / "results" / "final")
    args = parser.parse_args()
    dev, final = args.development, args.final
    info = json.loads((final / "provenance.json").read_text(encoding="utf-8"))
    if info["status"] != "complete" or info["stage"] != "final":
        raise ValueError("Provide a completed official test run.")
    fields = ["model", "fault", "k", "n", "accuracy", "accuracy_drop_pp", "macro_f1",
              "affected_fraction", "mean_lost", "affected_drop_pp"]
    keys = ["model", "fault", "k"]
    development = read(dev, "outage_summary").query("p == 0")[fields]
    tests = read(final, "outage_summary").query("p == 0")
    comparison = development.merge(tests[fields], on=keys, suffixes=("_dev", "_test"), validate="one_to_one")
    if len(comparison) != len(tests) or len(comparison) != len(development):
        raise ValueError("Development and official test conditions must match.")
    comparison["test_minus_dev_pp"] = 100 * (comparison.accuracy_test - comparison.accuracy_dev)
    comparison.to_csv(final / "e6_vs_development.csv", index=False, encoding="utf-8-sig")
    runs = read(final, "outage_runs").query("model == 'RF' and p == 0")
    seeds = runs.groupby(["model_seed", "fault", "k"], as_index=False).agg(
        accuracy=("accuracy", "mean"), accuracy_drop_pp=("accuracy_drop_pp", "mean"),
        macro_f1=("macro_f1", "mean"),
    )
    seeds.to_csv(final / "rf_seed_summary.csv", index=False, encoding="utf-8-sig")
    plot_style()
    (final / "figures").mkdir(exist_ok=True)
    k = max(info["protocol"]["outage_sizes"])
    draw_test_curves(final, tests, info["test_rows"], info["protocol"]["outage_repeats"])
    draw_drop_comparison(final, comparison, k)
    draw_local_failure(final, tests, read(final, "class_recall").query("p == 0"), k)
    print(f"Wrote E6 comparison tables and 3 presentation figures to {final}")


if __name__ == "__main__":
    main()

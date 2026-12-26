"""Draw the report figures from a completed development or final run."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


COLORS = {"LR": "#147A76", "RF": "#6A4899"}
FAULTS = {"clean": "Clean validation", "random": "Random AP outages", "common": "Common AP outages"}


def save(fig, directory, stem):
    folder = directory / "figures"
    fig.savefig(folder / f"{stem}.png", dpi=220, facecolor="white", bbox_inches="tight")
    fig.savefig(folder / f"{stem}.svg", facecolor="white", bbox_inches="tight")
    plt.close(fig)


def read(directory, file):
    return pd.read_csv(directory / f"{file}.csv")


def accuracy_axis(ax):
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.grid(axis="y", color="#DCE3E9", linewidth=.7)
    ax.set_axisbelow(True)


def outage_curves(directory, summary, info):
    figure, axes = plt.subplots(1, 2, figsize=(11.1, 4.7), sharey=True, layout="constrained")
    offset = [-.32, -.11, .11, .32]
    for fault, ax in zip(("random", "common"), axes):
        for i, ((model, p), block) in enumerate(summary.groupby(["model", "p"])):
            series = block.loc[block.fault.isin(["clean", fault])].sort_values("k")
            label = f"{model}  original" if p == 0 else f"{model}  mask p={p:g}"
            x = series.k.to_numpy()
            err = series.fault_group_sd_pp.to_numpy() / 100 if fault == "random" else None
            ax.errorbar(x + offset[i], series.accuracy, yerr=err, capsize=3,
                        color=COLORS[model], marker="o" if p == 0 else "s", markersize=5,
                        linewidth=1.8, linestyle="-" if p == 0 else "--", label=label)
        accuracy_axis(ax)
        ax.set_xticks([0, *info["protocol"]["outage_sizes"]])
        ax.set(xlabel="Number of switched-off APs", title=FAULTS[fault])
    axes[0].set_ylabel("Building–floor accuracy")
    axes[1].legend(loc="best", frameon=False)
    stage_name = "Development validation" if info["stage"] == "dev" else "Official held-out test"
    figure.suptitle(f"{stage_name} under shared AP failures", fontsize=15, fontweight="bold")
    axes[0].text(.01, .025, "Bars: mean within-fold SD across random outage sets",
                 transform=axes[0].transAxes, fontsize=8, color="#485666")
    save(figure, directory, "outage_curves")


def regularization(directory):
    table = read(directory, "regularization_curve")
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    original = table.loc[table.fault == "clean"].sort_values("C")
    left.plot(original.C, original.train_accuracy, "o:", color="#465665", label="Training")
    for fault, color in zip(FAULTS, ("#147A76", "#BD7916", "#8C4765")):
        curves = table.loc[table.fault == fault].sort_values("C")
        label = "Clean validation" if fault == "clean" else f"{fault} (k=20)"
        left.plot(curves.C, curves.accuracy, "o-", color=color, label=label)
    accuracy_axis(left)
    left.set(ylabel="Building–floor accuracy", xlabel="Inverse regularization strength C", xscale="log")
    left.legend(frameon=False, fontsize=8)
    right.plot(original.C, original.coefficient_l2, "o-", color="#147A76")
    right.set(ylabel="Coefficient L2 norm", xlabel="Inverse regularization strength C", xscale="log")
    right.grid(axis="y", color="#DCE3E9", linewidth=.7)
    error = right.twinx()
    error.plot(original.C, original.validation_log_loss, "s--", color="#BD7916")
    error.set_ylabel("Clean validation log loss", color="#A35D10")
    error.spines["right"].set_visible(True)
    right.tick_params(axis="y", labelcolor="#147A76")
    right.yaxis.label.set_color("#147A76")
    fig.suptitle("Logistic regression regularization across five location folds", fontsize=14, fontweight="bold")
    save(fig, directory, "regularization")


def augmentation_tradeoff(directory, info):
    table = read(directory, "augmentation_cv")
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.7), sharex=True, sharey=True, layout="constrained")
    for (name, block), ax in zip(table.groupby("model"), axes):
        block = block.sort_values("p")
        ax.plot(block.clean_cost_pp, block.fault_gain_pp, "o-", color=COLORS[name], linewidth=1.6)
        for row in block.itertuples():
            ax.annotate(f"p={row.p:g}", (row.clean_cost_pp, row.fault_gain_pp), xytext=(5, 7),
                        textcoords="offset points", fontsize=9)
            if row.selected:
                ax.scatter(row.clean_cost_pp, row.fault_gain_pp, s=120, facecolors="none",
                           edgecolors="#26303A", linewidth=1.25, zorder=3)
        limit = info["protocol"]["clean_budget_pp"]
        ax.axvline(limit, linewidth=1, color="#748392", linestyle="--")
        ax.axhline(0, linewidth=.7, color="#9AA6B1")
        ax.set(xlabel="Clean accuracy cost (percentage points)", title=name)
        ax.margins(x=.19, y=.22)
        ax.grid(axis="y", color="#DCE3E9", linewidth=.7)
    axes[0].set_ylabel("Mean gain across six outage conditions\n(percentage points)")
    fig.suptitle("Training with missing signals: clean cost and fault gain",
                 fontsize=14, fontweight="bold")
    save(fig, directory, "augmentation_tradeoff")
    gains = read(directory, "outage_summary_all")
    keys = ["model", "fault", "k"]
    original = gains.loc[gains.p == 0, keys + ["accuracy"]]
    gains = gains.loc[gains.p > 0].merge(original, on=keys, suffixes=("", "_original"))
    gains["gain_pp"] = 100 * (gains.accuracy - gains.accuracy_original)
    order = [("clean", 0), *[(fault, k) for fault in ("random", "common")
                            for k in info["protocol"]["outage_sizes"]]]
    labels = ["Clean", *[f"{fault.capitalize()} {k}" for fault, k in order[1:]]]
    limit = max(abs(gains.gain_pp.min()), abs(gains.gain_pp.max()))
    fig, axes = plt.subplots(2, 1, figsize=(10.4, 5.15), sharex=True, layout="constrained")
    for (name, block), ax in zip(gains.groupby("model"), axes):
        matrix = block.pivot(index="p", columns=["fault", "k"], values="gain_pp").reindex(columns=order)
        image = ax.imshow(matrix, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
        ax.set_yticks(np.arange(len(matrix)), [f"p={p:g}" for p in matrix.index])
        ax.set_title(name, loc="left", fontweight="bold")
        ax.set_xticks(np.arange(len(labels)), labels)
        for (i, j), value in np.ndenumerate(matrix.to_numpy()):
            label = f"{value:+.2f}" if abs(value) >= .005 else "0.00"
            ax.text(j, i, label, ha="center", va="center",
                    color="white" if abs(value) > .6 * limit else "#1C2D3B")
    fig.colorbar(image, ax=axes, label="Accuracy change (percentage points)", pad=.02)
    fig.suptitle("The effect of training masks depends on the outage scenario",
                 fontsize=14, fontweight="bold")
    save(fig, directory, "augmentation_by_scenario")


def confusions(directory, info):
    table = read(directory, "confusion")
    order = info["classes"]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 10.2), layout="constrained")
    for i, name in enumerate(("LR", "RF")):
        for ax, condition in zip(axes[i], ("clean", f"common{max(info['protocol']['outage_sizes'])}")):
            block = table.loc[(table.model == name) & (table.p == 0) & (table.condition == condition)]
            matrix = block.pivot(index="true_label", columns="predicted_label", values="count")
            matrix = matrix.reindex(index=order, columns=order).to_numpy(dtype=float)
            denominator = matrix.sum(axis=1, keepdims=True)
            response = np.divide(matrix, denominator, out=np.full_like(matrix, np.nan), where=denominator > 0)
            image = ax.imshow(response, cmap="Blues", vmin=0, vmax=1)
            ax.set_xticks(np.arange(len(order)), order, rotation=45, ha="right")
            ax.set_yticks(np.arange(len(order)), order)
            ax.tick_params(labelsize=8)
            label = "clean" if condition == "clean" else f"{max(info['protocol']['outage_sizes'])} common APs down"
            ax.set(title=f"{name}  {label}", xlabel="Predicted building_floor", ylabel="True building_floor")
            for row, col in np.argwhere(response >= .05):
                value = response[row, col]
                ax.text(col, row, f"{value:.0%}", ha="center", va="center", fontsize=7,
                        color="white" if value > .5 else "#22374E")
    fig.colorbar(image, ax=axes, location="right", fraction=.033, pad=.025, label="Fraction of true class")
    fig.suptitle("Errors across buildings and floors for the original models",
                 fontsize=14, fontweight="bold")
    save(fig, directory, "confusion_matrices")


def margin_example(directory):
    cases, contributions = (read(directory, file) for file in ("error_cases", "case_contributions"))
    cases = cases.loc[(cases.model == "LR") & (cases.k == 5)].sort_values(["fold", "row"])
    if cases.empty:
        return
    case = cases.iloc[0]
    parts = contributions.loc[(contributions.fold == case.fold) & (contributions.k == case.k)
                             & (contributions.row == case.row)]
    fig, ax = plt.subplots(figsize=(8.9, 4.8), layout="constrained")
    names = ["Clean margin", *parts.ap, "Fault margin"]
    heights = [case.margin_before, *parts.contribution, case.margin_after]
    bases = [0, *np.r_[case.margin_before, case.margin_before + parts.contribution.cumsum().to_numpy()[:-1]], 0]
    for i, (height, bottom) in enumerate(zip(heights, bases)):
        color = "#43576A" if i in (0, len(names) - 1) else ("#268481" if height >= 0 else "#BF5D35")
        ax.bar(i, height, bottom=bottom, width=.66, color=color)
        top = bottom + height
        label = f"{height:+.3f}" if i in (0, len(names) - 1) else f"Δ {height:+.3f}"
        ax.annotate(label, (i, top), xytext=(0, 6 if height >= 0 else -12),
                    textcoords="offset points", ha="center", fontsize=9)
        if i < len(names) - 2:
            ax.plot((i + .33, i + .67), (top, top), color="#8796A3", linewidth=.85)
    ax.axhline(0, color="#354857", linewidth=.85)
    ax.set_xticks(np.arange(len(names)), names)
    ax.set(ylabel=f"LR logit score difference ({case.true_label} minus {case.rival_label})")
    fig.suptitle(f"One prediction flips after losing {int(case.lost)} visible signals",
                 fontsize=14, fontweight="bold")
    levels = [0, *bases, *(bottom + height for bottom, height in zip(bases, heights))]
    padding = .15 * (max(levels) - min(levels))
    ax.set_ylim(min(levels) - padding, max(levels) + padding)
    save(fig, directory, "lr_margin_example")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    directory = parser.parse_args().results
    info = json.loads((directory / "provenance.json").read_text(encoding="utf-8"))
    if info["status"] != "complete":
        raise ValueError("Provide a completed run")
    (directory / "figures").mkdir(exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": "#1C2D3B",
        "axes.labelcolor": "#1C2D3B", "axes.spines.top": False, "axes.spines.right": False,
        "svg.fonttype": "none", "axes.titlesize": 11,
    })
    summary = read(directory, "outage_summary")
    outage_curves(directory, summary, info)
    confusions(directory, info)
    if info["stage"] == "dev":
        regularization(directory)
        augmentation_tradeoff(directory, info)
        margin_example(directory)
    print(f"Created report figures from {directory}")


if __name__ == "__main__":
    main()

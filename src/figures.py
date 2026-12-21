"""The charts used in the README."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import detection as det

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, FADED = "#191919", "#666666", "#e4e4e4", "#dcdcdc"
TARGET_F1 = 0.75

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlesize": 12,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})


def rounded(value, digits: int = 4):
    """Round every float inside nested dicts, lists and tuples."""
    if isinstance(value, dict):
        return {k: rounded(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(v, digits) for v in value]
    return round(float(value), digits) if isinstance(value, (float, np.floating)) else value


def comparison_chart(comparison: pd.DataFrame, path: Path) -> None:
    rows = comparison[comparison.model.isin(["Logistic Regression", "Majority"])]
    rows = rows.sort_values("prompt_split_corrected_f1")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(rows.features, rows.prompt_split_corrected_f1, height=0.55, color=BLUE)
    for i, v in enumerate(rows.prompt_split_corrected_f1):
        ax.text(v - 0.01, i, f"{v:.3f}", va="center", ha="right", color="white")
    ax.axvline(TARGET_F1, color=MUTED, lw=1.5, ls=(0, (4, 2.7)))
    ax.text(TARGET_F1 + 0.01, -0.35, f"target {TARGET_F1}", color=MUTED)
    ax.set(xlim=(0, 0.9), xlabel="Weighted F1, prompts kept together")
    ax.set_title("Length alone gets most of the way. Embeddings add no clear gain.", pad=12)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.grid(axis="x")
    fig.savefig(path)
    plt.close(fig)


def threshold_chart(labels: np.ndarray, score: np.ndarray, path: Path) -> None:
    cuts = np.linspace(0, 1, 101)
    t = pd.DataFrame([det.rates_at(labels, score, c) for c in cuts])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for column, name, color in [
        ("recall", "Bad answers caught", BLUE),
        ("fpr_partial", "Partial answers flagged", ORANGE),
        ("fpr_correct", "Correct answers flagged", AQUA),
    ]:
        ax.plot(cuts, t[column], color=color, lw=2, label=name)
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Flag threshold", ylabel="Share of that group")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("A higher threshold protects good answers but misses more bad ones", pad=12)
    ax.grid()
    ax.legend(frameon=False, loc="upper right")
    fig.savefig(path)
    plt.close(fig)


def calibration_chart(calibration: pd.DataFrame, path: Path) -> None:
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(6.2, 6), sharex=True, height_ratios=[3, 1], layout="constrained"
    )
    top.plot([0, 1], [0, 1], color=MUTED, lw=1.5, ls=(0, (4, 2.7)), label="Perfect calibration")
    top.plot(calibration.mean_score, calibration.actual_rate, color=BLUE, lw=2, marker="o", ms=8,
             mec="white", mew=2, clip_on=False, zorder=3, label="Detector")
    top.set(ylim=(0, 1), xlim=(0, 1), ylabel="Share that was really bad")
    top.set_title("Scores roughly match how often answers are bad")
    top.legend(frameon=False, loc="upper left")
    top.grid()
    left = calibration["bin"].str.split(" to ").str[0].astype(float)
    bottom.bar(left + 0.05, calibration.answers, width=0.09, color=BLUE)
    bottom.set(xlabel="Detector score", ylabel="Answers")
    bottom.grid(axis="y")
    fig.savefig(path)
    plt.close(fig)


def topic_chart(raw: pd.DataFrame, path: Path) -> None:
    """The same embedding map eight times: one topic or one label coloured in each."""
    xy = pd.read_csv(path.parents[2] / "data/processed/embeddings_2d.csv")
    assert (xy.record_id == raw.record_id).all()
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.4), layout="constrained")
    for row, (column, color) in zip(axes, [("domain", BLUE), ("quality_label", ORANGE)]):
        for ax, value in zip(row, sorted(raw[column].unique())):
            on = (raw[column] == value).to_numpy()
            ax.scatter(xy.tsne_x[~on], xy.tsne_y[~on], s=3, color=FADED, lw=0)
            ax.scatter(xy.tsne_x[on], xy.tsne_y[on], s=6, color=color, lw=0)
            ax.set_title(value.replace("_", " "), fontsize=10, fontweight="normal")
            ax.set(xticks=[], yticks=[])
            ax.spines[:].set_visible(False)
    axes[0, 0].set_ylabel("By topic", color=INK)
    axes[1, 0].set_ylabel("By quality label", color=INK)
    fig.suptitle("Embeddings group answers by topic, not by quality", x=0.01, ha="left",
                 fontweight="bold", fontsize=12)
    fig.savefig(path)
    plt.close(fig)


def draw_all(folder: Path, raw, comparison, score, calibration, labels) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    comparison_chart(comparison, folder / "comparison.png")
    threshold_chart(labels, score, folder / "thresholds.png")
    calibration_chart(calibration, folder / "calibration.png")
    topic_chart(raw, folder / "topic_vs_quality.png")

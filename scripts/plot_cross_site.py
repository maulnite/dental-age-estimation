"""Aggregate source-validation diagnostics; no radiographs or patient identifiers."""
import json
import os
from pathlib import Path

os.environ["MPLCONFIGDIR"] = str(Path("artifacts/matplotlib-config").resolve())
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    root = Path("runs/stage03-cross-site-dualview-v1")
    proof = json.loads((root/"verification.json").read_text())
    if not proof["all_passed"]: raise ValueError("Plot only verified completed results")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none", "svg.hashsalt": "cross-site-v1"})
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4))
    for row, (direction, label, color) in enumerate([
        ("fkg_to_iium", "FKG UB training · source validation n=75", "#176B87"),
        ("iium_to_fkg", "IIUM training · source validation n=270", "#B85C38")]):
        p = root/"jobs"/direction
        history = pd.read_csv(p/"history.csv")
        selected = proof["source_only_selections"][direction]["best_epoch"]
        point = history.loc[history.epoch == selected].iloc[0]
        left, right = axes[row]
        left.plot(history.epoch, history.mae, "o-", color=color, markersize=3, label="Model")
        left.axhline(proof["metrics"][direction]["source_validation"]["source_median"]["mae"],
            color="#666666", linestyle="--", linewidth=1, label="Source-training median")
        left.scatter([selected], [point.mae], color=color, marker="s", s=65, zorder=4, label="Selected epoch")
        right.plot(history.epoch, history.prediction_std, "o-", color=color, markersize=3, label="Prediction SD")
        right.scatter([selected], [point.prediction_std], color=color, marker="s", s=65, zorder=4)
        right.set_ylim(-.45, 16)
        right.set_title("Predictions remain variable" if row == 0 else "Near-constant predictions already on source")
        left.set_title(label)
        left.set_ylabel("Source validation MAE (years)")
        right.set_ylabel("Prediction SD (years)")
        left.legend(fontsize=8, loc="upper right" if row == 0 else "lower right")
        right.legend(fontsize=8, loc="upper right")
        for ax in [left, right]:
            ax.set_xlim(.5, 20.5)
            ax.set_xticks([1, 5, 10, 15, 20])
            ax.set_xlabel("Epoch")
            ax.grid(alpha=.2)
            ax.set_axisbelow(True)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
    fig.suptitle("Cross-site screen: source learning differs between directions", fontsize=14, fontweight="bold")
    fig.text(.5, .015, "One seed; checkpoint selection uses source validation only. Target metrics are evaluated afterwards.\n"
        "Pipeline verification passed; near-constant IIUM predictions are a model failure, with cause not yet established.",
        ha="center", fontsize=9, color="#444444")
    fig.tight_layout(rect=[0, .07, 1, .95])
    target = Path("docs/assets/cross-site-source-learning.svg")
    fig.savefig(target, metadata={"Date": None})
    target.write_text("\n".join(line.rstrip() for line in target.read_text().splitlines())+"\n")
    fig.savefig("artifacts/cross-site-source-learning-preview.png", dpi=120)
    plt.close(fig)
    print(target)


if __name__ == "__main__": main()

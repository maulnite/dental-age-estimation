"""Aggregate source-validation learning curves; no individual prediction/image data."""
import json
import os
from pathlib import Path
import sys

os.environ["MPLCONFIGDIR"] = str(Path("artifacts/matplotlib-config").resolve())
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dental_age.data import load_config
from dental_age.provenance import file_hash


def main():
    proof = json.loads(Path("docs/results/iium-lr-repair-verification.json").read_text())
    if not proof["all_passed"]:
        raise ValueError("Unverified result")
    spec = load_config("configs/iium-lr-repair.yaml")
    directories = [Path(spec["control"]["directory"]), Path(spec["output"])/"model"]
    histories = []
    for directory in directories:
        sums = json.loads((directory/"checksums.json").read_text())
        if file_hash(directory/"history.csv") != sums["history.csv"]:
            raise ValueError("Frozen learning history changed")
        histories.append(pd.read_csv(directory/"history.csv"))
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"svg.fonttype":"none"})
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.7))
    styles = [("Control · backbone LR 3e-5", "#D55E00"), ("New · backbone LR 3e-6", "#0072B2")]
    for history, (label, color) in zip(histories, styles):
        axes[0].plot(history.epoch, history.mae, "o-", color=color, label=label, linewidth=2, markersize=4)
        axes[1].plot(history.epoch, np.maximum(history.prediction_std, 1e-6), "o-",
                     color=color, label=label, linewidth=2, markersize=4)
        selected = history.loc[history.mae.idxmin()]
        axes[0].scatter([selected.epoch], [selected.mae], marker="*", s=180, color=color, zorder=4)
    median = proof["comparison"]["metrics"]["candidate"]["source_validation"]["source_median"]["mae"]
    axes[0].axhline(median, color="#777777", linestyle="--", linewidth=1, label="Source-training median")
    axes[0].set_title("Source-validation error", fontweight="bold")
    axes[0].set_ylabel("MAE, years · same 270 IIUM images")
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].axhline(1, color="#777777", linestyle="--", linewidth=1, label="Registered spread guard: 1 year")
    axes[1].set_yscale("log")
    axes[1].set_title("Source prediction spread", fontweight="bold")
    axes[1].set_ylabel("Prediction SD, years · same 270 IIUM images")
    axes[1].legend(frameon=False, fontsize=9, loc="lower right")
    for axis in axes:
        axis.set_xlabel("Completed epoch")
        axis.set_xticks([1,5,10,15,20])
        axis.grid(axis="y", alpha=.2)
        axis.spines[["top","right"]].set_visible(False)
    fig.suptitle("IIUM source-only LR intervention · seed 20260903", fontsize=15, fontweight="bold")
    fig.text(.02,.02,"Stars mark selected checkpoints. Control stopped at 6 epochs; new run completed 20. "
             "Control epoch-6 SD = 0, drawn at 10⁻⁶. Target labels never select checkpoints.",fontsize=8,color="#555555")
    fig.tight_layout(rect=(0,.07,1,.94))
    destination = Path("docs/assets/iium-lr-repair.svg")
    fig.savefig(destination, bbox_inches="tight", metadata={"Date":None})
    destination.write_text("\n".join(line.rstrip() for line in destination.read_text().splitlines())+"\n")
    fig.savefig("artifacts/iium-lr-repair-preview.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

"""Export aggregate-only five-fold baseline figures from the verified OOF bundle."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dental_age.metrics import AGE_LABELS
from dental_age.provenance import file_hash


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", default="runs/baseline-efficientnet-fivefold-v1/aggregate")
    parser.add_argument("--output", default="docs/assets/baseline-fivefold-oof.svg")
    parser.add_argument("--preview")
    args = parser.parse_args()
    directory = Path(args.directory)
    checksums = json.loads((directory / "checksums.json").read_text())
    for name in ("metrics.json", "fold_metrics.csv", "subgroup-metrics.json"):
        if file_hash(directory / name) != checksums[name]:
            raise SystemExit("Aggregate files changed after verification")
    metrics = json.loads((directory / "metrics.json").read_text())
    folds = pd.read_csv(directory / "fold_metrics.csv").sort_values("fold")
    groups = pd.DataFrame(json.loads((directory / "subgroup-metrics.json").read_text()))
    ages = groups.loc[groups.group == "age_bin"].set_index("value").loc[AGE_LABELS]
    sources = groups.loc[groups.group == "source"].set_index("value").sort_index()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
        "svg.fonttype": "none", "svg.hashsalt": "dental-age-cv",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#D6DEE8", "axes.labelcolor": "#405369",
        "xtick.color": "#405369", "ytick.color": "#405369"})
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.5), gridspec_kw={"width_ratios": [1.1, 1.5, 0.9]})
    navy, teal, gold = "#175C7B", "#2B9589", "#B88746"
    axes[0].bar(folds.fold, folds.mae, color=navy, width=0.65)
    axes[0].axhline(metrics["model"]["mae"], color=gold, linestyle="--", linewidth=1.3, label="Pooled OOF MAE")
    for row in folds.itertuples():
        axes[0].text(row.fold, row.mae + 0.06, f"{row.mae:.3f}", ha="center", fontsize=9,
                     bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6}, zorder=3)
    axes[0].set(title="Five validation folds", xlabel="Fold", ylabel="MAE (years)",
                xticks=list(range(5)), ylim=(0, folds.mae.max() * 1.25))
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    for axis, frame, title, color in ((axes[1], ages, "OOF error by age", teal), (axes[2], sources, "OOF error by source", navy)):
        positions = np.arange(len(frame))
        axis.barh(positions, frame.mae, color=color, height=0.6)
        display_names = {"fkg_ub": "FKG UB", "iium": "IIUM"}
        axis.set_yticks(positions, [f"{display_names.get(name, name)}  (n={int(row.n):,})" for name, row in frame.iterrows()])
        axis.invert_yaxis()
        for i, value in enumerate(frame.mae):
            axis.text(value + 0.08, i, f"{value:.3f}", va="center", fontsize=9)
        axis.set(title=title, xlabel="MAE (years)", xlim=(0, frame.mae.max() * 1.30))
    for axis in axes:
        axis.set_axisbelow(True)
        axis.grid(axis="x" if axis is not axes[0] else "y", alpha=0.15)
    fig.suptitle(f"EfficientNet-B0 development OOF · MAE {metrics['model']['mae']:.3f} years", x=0.05, ha="left", fontsize=14, fontweight="bold", color=navy)
    fig.text(0.05, 0.035, f"{metrics['model']['n']:,} unique development images · checkpoint selected by each fold's validation MAE · historical holdout excluded",
             color="#64748B", fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 0.93), w_pad=2)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={"Date": None, "Creator": "Dental Age Estimation research pipeline"})
    if output.suffix.lower() == ".svg":
        output.write_text("\n".join(line.rstrip() for line in output.read_text().splitlines()) + "\n")
    if args.preview:
        preview = Path(args.preview)
        preview.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview, dpi=150)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()

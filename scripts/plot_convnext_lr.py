"""Plot verified aggregate fold-0 LR results; no patient rows are loaded."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", default="docs/results/convnext-lr-followup-verification.json")
    parser.add_argument("--output", default="docs/assets/convnext-lr-followup.svg")
    parser.add_argument("--preview")
    args = parser.parse_args()
    evidence = json.loads(Path(args.evidence).read_text())
    assert evidence["seed"] == 20260903 and evidence["validation_n"] == 345
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "svg.fonttype": "none", "svg.hashsalt": "convnext-lr-followup-v1",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#D6DEE8",
                         "axes.labelcolor": "#405369", "xtick.color": "#405369", "ytick.color": "#405369"})
    fig, ax = plt.subplots(figsize=(10, 4.5))
    fig.patch.set_facecolor("white")
    models = ["convnext_tiny_dinov3", "convnext_tiny_imagenet"]
    for arm, offset, color, label in (("control", -.17, "#8A9DAF", "Backbone LR 2e−4 · control"),
                                       ("lower_lr", .17, "#178E83", "Backbone LR 3e−5 · follow-up")):
        values = [evidence["records"][model][arm]["metrics"]["mae"] for model in models]
        bars = ax.barh([index + offset for index in range(2)], values, height=.29, color=color, label=label)
        ax.bar_label(bars, labels=[f"{value:.4f}" for value in values], padding=6, color="#20364B", fontsize=10)
    ax.set_yticks([0, 1], ["ConvNeXt-Tiny · DINOv3", "ConvNeXt-Tiny · ImageNet"])
    ax.invert_yaxis()
    ax.set_xlim(0, 11.5)
    ax.set_xlabel("Validation MAE (years) · lower is better", labelpad=10)
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=.15)
    ax.tick_params(axis="y", length=0, pad=10)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.28), ncol=2, fontsize=9)
    fig.text(.04, .94, "Controlled backbone learning-rate follow-up", fontsize=15, weight="bold", color="#173F58")
    fig.text(.04, .875, "Fold 0 · 345 development validation images · seed 20260903 · head LR fixed at 2e−4", fontsize=9.5, color="#536A7B")
    fig.text(.04, .035, "Same standardized head/target and training controls. Validation-selected results; five-fold confirmation pending.",
             fontsize=8.5, color="#64748B")
    fig.subplots_adjust(left=.28, right=.94, top=.79, bottom=.31)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={"Date": None, "Creator": "Dental Age Estimation research pipeline"})
    if args.preview:
        fig.savefig(args.preview, dpi=150)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()

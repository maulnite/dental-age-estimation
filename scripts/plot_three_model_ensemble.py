"""Export aggregate simplex results without reading any patient-level data."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", default="docs/results/stage08a-three-model-verification.json")
    parser.add_argument("--output", default="docs/assets/stage08a-three-model.svg")
    parser.add_argument("--preview")
    args = parser.parse_args()
    proof = json.loads(Path(args.evidence).read_text())
    methods = ["fixed_50_50", "cf_mae", "cf_composite", "cf_two_mae_step05", "cf_three_mae_step05"]
    labels = ["Fixed 50/50", "CF-MAE · step .01", "CF-Composite", "Two models · step .05", "Three models · step .05"]
    colors = ["#C98927", "#7456AE", "#D66E57", "#71869A", "#178E83"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "svg.fonttype": "none",
                         "svg.hashsalt": "stage08a-three-model-v1", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#D6DEE8", "axes.labelcolor": "#405369",
                         "xtick.color": "#405369", "ytick.color": "#405369"})
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    fig.patch.set_facecolor("white")
    scores, intervals, weights, ages = axes.ravel()
    values = [proof["metrics"][m]["mae"] for m in methods]
    bars = scores.barh(labels, values, color=colors, height=.58)
    scores.bar_label(bars, labels=[f"{v:.4f}" for v in values], padding=5)
    scores.invert_yaxis()
    scores.set(title="Matched development OOF MAE", xlabel="Years · lower is better", xlim=(0, max(values)*1.18))
    ref_labels = {"cf_two_mae_step05": "Matched two-model .05", "fixed_50_50": "Fixed 50/50",
                  "cf_mae": "Prior CF-MAE .01", "convnext_tiny_dinov3": "DINOv3"}
    for i, row in enumerate(proof["bootstrap"]):
        value, low, high = row["mae_difference"], row["conditional_ci95_low"], row["conditional_ci95_high"]
        intervals.plot([low, high], [i, i], color=colors[-1], linewidth=2)
        intervals.plot(value, i, "o", color=colors[-1])
    intervals.axvline(0, linestyle="--", color="#8A9DAF", linewidth=1)
    intervals.set_yticks(range(4), [ref_labels[r["reference"]] for r in proof["bootstrap"]])
    intervals.set_ylim(3.7, -.7)
    intervals.set(title="Three-model − reference MAE · conditional 95% CI", xlabel="Years · negative favors three models")
    selected = pd.DataFrame(proof["weights"])
    rows = selected.loc[selected.method == methods[-1]].sort_values("held_fold")
    bottom = np.zeros(5)
    for key, label, color in [("dinov3", "DINOv3", "#178E83"), ("imagenet", "ImageNet", "#4D6781"),
                              ("efficientnet", "EfficientNet", "#C98927")]:
        fraction = rows[f"weight_{key}"].to_numpy()
        weights.bar(range(5), fraction, bottom=bottom, color=color, label=label, width=.6)
        for fold, value in enumerate(fraction):
            if value >= .08:
                weights.text(fold, bottom[fold]+value/2, f"{value:.0%}", ha="center", va="center", color="white", fontsize=9)
        bottom += fraction
    weights.set(title="Three-model weights learned on the other four folds", xlabel="Held fold", ylabel="Fraction",
                xticks=range(5), ylim=(0, 1.20))
    weights.legend(loc="upper center", ncol=3, fontsize=8.5, frameon=False, handlelength=1.2, columnspacing=1)
    subgroup = pd.DataFrame(proof["subgroups"])
    age_labels = ["0–10", "10–18", "18–30", "30–45", "45–60", "60+"]
    for index in [0, 1, 4]:
        method = methods[index]
        parts = subgroup.loc[(subgroup.method == method) & (subgroup.group == "age_bin")].set_index("value").loc[age_labels]
        ages.plot(range(6), parts.mae, marker="o", color=colors[index], label=labels[index], markersize=4)
    ages.set_xticks(range(6), age_labels)
    ages.set(title="Age-bin MAE · selected references", xlabel="Age (years)", ylabel="MAE (years)", ylim=(0, 10))
    for ax in axes.ravel():
        ax.set_axisbelow(True)
        ax.grid(axis="x" if ax in [scores, intervals] else "y", alpha=.15)
    handles, legend_labels = ages.get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper left", bbox_to_anchor=(.04, .90), frameon=False, ncol=3, fontsize=10)
    fig.text(.045, .965, "Stage 08A · three-model simplex ensemble", fontsize=16, weight="bold", color="#173F58")
    fig.text(.045, .925, "1,727 development images · five frozen folds · 231 weight triples · base seed 20260903 · CPU only",
             fontsize=10, color="#536A7B")
    fig.text(.045, .025, "Conditional development estimates; not fully nested. EfficientNet and ConvNeXt retain different base training recipes.",
             fontsize=9, color="#64748B")
    fig.subplots_adjust(left=.155, right=.97, top=.80, bottom=.12, hspace=.56, wspace=.56)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={"Date": None, "Creator": "Dental Age Estimation research pipeline"})
    if output.suffix.lower() == ".svg":
        output.write_text("\n".join(line.rstrip() for line in output.read_text().splitlines())+"\n")
    if args.preview:
        fig.savefig(args.preview, dpi=150)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()

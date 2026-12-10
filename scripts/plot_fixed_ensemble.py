"""Export the aggregate fixed-ensemble result; no patient rows are loaded."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", default="docs/results/stage08a-fixed-verification.json")
    parser.add_argument("--output", default="docs/assets/stage08a-fixed.svg")
    parser.add_argument("--preview")
    args = parser.parse_args()
    proof = json.loads(Path(args.evidence).read_text())
    methods = ["convnext_tiny_dinov3", "convnext_tiny_imagenet", "fixed_50_50"]
    labels, colors = ["DINOv3", "ImageNet", "Fixed 50/50"], ["#178E83", "#4D6781", "#C98927"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "svg.fonttype": "none",
                         "svg.hashsalt": "stage08a-fixed-convnext-v1", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#D6DEE8", "axes.labelcolor": "#405369",
                         "xtick.color": "#405369", "ytick.color": "#405369"})
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6))
    fig.patch.set_facecolor("white")
    top_left, top_right, bottom_left, bottom_right = axes.ravel()
    values = [proof["metrics"][m]["mae"] for m in methods]
    bars = top_left.barh(labels, values, color=colors, height=.56)
    top_left.bar_label(bars, labels=[f"{v:.4f}" for v in values], padding=5, fontsize=10)
    top_left.invert_yaxis()
    top_left.set(title="Deployable OOF MAE", xlabel="Years · lower is better", xlim=(0, max(values)*1.18))
    for index, row in enumerate(proof["bootstrap"]):
        value, low, high = row["mae_difference"], row["conditional_ci95_low"], row["conditional_ci95_high"]
        top_right.errorbar(value, index, xerr=[[value-low], [high-value]], fmt="o", color=colors[2], capsize=5)
    top_right.axvline(0, linestyle="--", color="#8A9DAF", linewidth=1)
    top_right.set_yticks([0, 1], ["vs DINOv3", "vs ImageNet"])
    top_right.invert_yaxis()
    top_right.set(title="Fixed blend − base MAE · conditional 95% CI", xlabel="Years · negative favors fixed blend")
    ages = ["0–10", "10–18", "18–30", "30–45", "45–60", "60+"]
    subgroups = pd.DataFrame(proof["subgroups"])
    quartiles = proof["disagreement_quartiles"]
    for method, label, color in zip(methods, labels, colors):
        age_rows = subgroups.loc[(subgroups.method == method) & (subgroups.group == "age_bin")].set_index("value").loc[ages]
        bottom_left.plot(range(6), age_rows.mae, color=color, marker="o", linewidth=1.8, markersize=4, label=label)
        bottom_right.plot(range(len(quartiles)), [row[f"mae_{method}"] for row in quartiles], color=color,
                          marker="o", linewidth=1.8, markersize=4)
    bottom_left.set_xticks(range(6), ages)
    bottom_left.set(title="OOF MAE by age bin", xlabel="Age (years)", ylabel="MAE (years)", ylim=(0, 10))
    bottom_right.set_xticks(range(len(quartiles)), [f"{r['quartile']}\nn={r['n']}" for r in quartiles])
    bottom_right.set(title="Prediction-disagreement quartiles", xlabel="Low → high base disagreement", ylabel="MAE (years)", ylim=(0, 5))
    for ax in axes.ravel():
        ax.set_axisbelow(True)
        ax.grid(axis="y" if ax in [bottom_left, bottom_right] else "x", alpha=.15)
    fig.text(.045, .965, "Stage 08A · fixed 50/50 ConvNeXt ensemble", fontsize=16, weight="bold", color="#173F58")
    fig.text(.045, .922, "Matched low-LR base OOF · 1,727 development images · no fitted blend weights · seed 20260903", fontsize=10, color="#536A7B")
    handles, legend_labels = bottom_left.get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper left", bbox_to_anchor=(.04, .898), frameon=False, ncol=3, fontsize=10)
    fig.text(.045, .025, "Primary gain is small; its CI crosses zero. Intervals condition on fitted predictions; historical holdout excluded.",
             fontsize=9, color="#64748B")
    fig.subplots_adjust(left=.10, right=.97, top=.80, bottom=.12, hspace=.58, wspace=.33)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={"Date": None, "Creator": "Dental Age Estimation research pipeline"})
    if args.preview:
        fig.savefig(args.preview, dpi=150)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()

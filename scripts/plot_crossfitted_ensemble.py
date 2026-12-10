"""Render an aggregate-only scientific figure from verified cross-fitting evidence."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", default="docs/results/stage08a-crossfit-verification.json")
    parser.add_argument("--output", default="docs/assets/stage08a-crossfit.svg")
    parser.add_argument("--preview")
    args = parser.parse_args()
    proof = json.loads(Path(args.evidence).read_text())
    methods = ["convnext_tiny_dinov3", "convnext_tiny_imagenet", "fixed_50_50", "cf_mae", "cf_composite"]
    labels = ["DINOv3", "ImageNet", "Fixed 50/50", "CF-MAE", "CF-Composite"]
    colors = ["#178E83", "#4D6781", "#C98927", "#7456AE", "#D66E57"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "svg.fonttype": "none",
                         "svg.hashsalt": "stage08a-crossfit-convnext-v1", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#D6DEE8", "axes.labelcolor": "#405369",
                         "xtick.color": "#405369", "ytick.color": "#405369"})
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.2))
    fig.patch.set_facecolor("white")
    scores, intervals, weights, ages = axes.ravel()
    values = [proof["metrics"][m]["mae"] for m in methods]
    bars = scores.barh(labels, values, color=colors, height=.58)
    scores.bar_label(bars, labels=[f"{v:.4f}" for v in values], padding=5)
    scores.invert_yaxis()
    scores.set(title="Matched development OOF MAE", xlabel="Years · lower is better", xlim=(0, max(values)*1.17))
    comparisons = {row["candidate"]: row for row in proof["bootstrap"] if row["reference"] == "fixed_50_50"}
    for i, method in enumerate(methods[3:]):
        row = comparisons[method]
        value, low, high = row["mae_difference"], row["conditional_ci95_low"], row["conditional_ci95_high"]
        intervals.plot([low, high], [i, i], color=colors[i+3], linewidth=2)
        intervals.plot(value, i, "o", color=colors[i+3])
        intervals.text(.03, .12 if i else .82, f"{labels[i+3]}: {value:+.4f} [{low:+.4f}, {high:+.4f}]",
                       transform=intervals.transAxes, color=colors[i+3], fontsize=9)
    intervals.axvline(0, linestyle="--", color="#8A9DAF", linewidth=1)
    intervals.set_yticks([0, 1], ["CF-MAE", "CF-Composite"])
    intervals.set_ylim(1.7, -.7)
    intervals.set(title="Learned − fixed MAE · conditional 95% CI", xlabel="Years · negative favors learned weights")
    selected = pd.DataFrame(proof["weights"])
    subgroup = pd.DataFrame(proof["subgroups"])
    age_labels = ["0–10", "10–18", "18–30", "30–45", "45–60", "60+"]
    for method, label, color in zip(methods[2:], labels[2:], colors[2:]):
        age_rows = subgroup.loc[(subgroup.method == method) & (subgroup.group == "age_bin")].set_index("value").loc[age_labels]
        ages.plot(range(6), age_rows.mae, marker="o", color=color, label=label, markersize=4)
    for method, label, color in zip(methods[3:], labels[3:], colors[3:]):
        rows = selected.loc[selected.method == method].sort_values("held_fold")
        weights.plot(rows.held_fold, rows.weight_dinov3, marker="o", color=color, label=label, markersize=5)
    weights.axhline(.5, linestyle="--", color=colors[2], linewidth=1.3)
    weights.set(title="DINOv3 weight learned on the other four folds", xlabel="Held fold", ylabel="DINOv3 fraction",
                xticks=range(5), ylim=(-.03, 1.03))
    ages.set_xticks(range(6), age_labels)
    ages.set(title="Age-bin MAE · ensemble methods", xlabel="Age (years)", ylabel="MAE (years)", ylim=(0, 10))
    for ax in axes.ravel():
        ax.set_axisbelow(True)
        ax.grid(axis="x" if ax in [scores, intervals] else "y", alpha=.15)
    handles, legend_labels = ages.get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper left", bbox_to_anchor=(.04, .90), frameon=False, ncol=3, fontsize=10)
    fig.text(.045, .965, "Stage 08A · cross-fitted scalar ensemble weights", fontsize=16, weight="bold", color="#173F58")
    fig.text(.045, .925, "1,727 development images · five frozen folds · 101 candidate weights · base seed 20260903 · CPU only",
             fontsize=10, color="#536A7B")
    fig.text(.045, .025, "Conditional development estimates; not fully nested. CIs omit weight/model fitting and selection uncertainty.",
             fontsize=9, color="#64748B")
    fig.subplots_adjust(left=.115, right=.97, top=.80, bottom=.12, hspace=.56, wspace=.39)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={"Date": None, "Creator": "Dental Age Estimation research pipeline"})
    if output.suffix.lower() == ".svg":
        output.write_text("\n".join(line.rstrip() for line in output.read_text().splitlines()) + "\n")
    if args.preview:
        fig.savefig(args.preview, dpi=150)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()

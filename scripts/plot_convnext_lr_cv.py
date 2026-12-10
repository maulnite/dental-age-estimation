"""Plot verified aggregate CV results, without loading patient-level rows."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", default="docs/results/convnext-lr-cv-verification.json")
    parser.add_argument("--output", default="docs/assets/convnext-lr-fivefold.svg")
    parser.add_argument("--preview")
    args = parser.parse_args()
    proof = json.loads(Path(args.evidence).read_text())
    assert proof["development_n"] == 1727 and proof["seed"] == 20260903
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none",
                         "svg.hashsalt": "convnext-lr-fivefold-v1", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#D6DEE8", "axes.labelcolor": "#405369",
                         "xtick.color": "#405369", "ytick.color": "#405369"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.8, 4.9))
    fig.patch.set_facecolor("white")
    for model, name, color, marker in [("convnext_tiny_dinov3", "DINOv3", "#178E83", "o"),
                                        ("convnext_tiny_imagenet", "ImageNet", "#4D6781", "s")]:
        record = proof["models"][model]
        folds = sorted(record["folds"], key=lambda row: row["fold"])
        left.plot([r["fold"] for r in folds], [r["metrics"]["mae"] for r in folds], color=color,
                  marker=marker, linewidth=2, markersize=6, label=f"{name} · pooled OOF MAE {record['metrics']['mae']:.4f}")
        ages = [r for r in record["subgroups"] if r["group"] == "age_bin"]
        right.plot(range(len(ages)), [r["mae"] for r in ages], color=color, marker=marker, linewidth=2, markersize=6)
    left.set(title="Validation MAE in each frozen fold", xlabel="Validation fold", ylabel="MAE (years)", ylim=(2.4, 3.4))
    left.set_xticks(range(5), [f"F{f}" for f in range(5)])
    right.set(title="OOF error by age bin", xlabel="Age bin (years) / images", ylabel="MAE (years)", ylim=(0, 10))
    right.set_xticks(range(len(ages)), [f"{r['value']}\nn={r['n']}" for r in ages])
    for ax in (left, right):
        ax.grid(axis="y", alpha=.16)
        ax.set_axisbelow(True)
    fig.text(.045, .945, "Matched low-LR ConvNeXt · complete five-fold OOF", fontsize=15, weight="bold", color="#173F58")
    fig.text(.045, .885, "Backbone LR 3e−5 · head LR 2e−4 · shared standardized head/target · training seed 20260903", fontsize=9.5, color="#536A7B")
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.04, .845), frameon=False, ncol=2, fontsize=10)
    fig.text(.045, .04, "1,727 development images · validation-selected estimates after fold-0 recipe exploration · historical holdout excluded",
             fontsize=9, color="#64748B")
    fig.subplots_adjust(left=.075, right=.98, top=.70, bottom=.22, wspace=.25)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={"Date": None, "Creator": "Dental Age Estimation research pipeline"})
    if args.preview:
        fig.savefig(args.preview, dpi=150)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()

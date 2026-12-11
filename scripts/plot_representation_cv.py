"""Aggregate-only 08E scientific figure; no fitting or individual data export."""
import json
import os
from pathlib import Path

os.environ["MPLCONFIGDIR"] = str(Path("artifacts/matplotlib-config").resolve())
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    root = Path("runs/stage08e-representation-fivefold-v1")
    proof = json.loads((root/"verification.json").read_text())
    if not proof["all_passed"]:
        raise ValueError("Only verified completed results may be plotted")
    metrics = json.loads((root/"aggregate/metrics.json").read_text())
    comparisons = pd.read_csv(root/"aggregate/paired-bootstrap.csv")
    names = ["stretch_256", "letterbox_320", "dualview_320", "global_convnext_50_50",
        "fixed_stretch_dual_50_50", "fixed_global_dual_50_50", "historical_fixed_sigmoid"]
    labels = ["Stretch 256", "Letterbox 320", "Dual-view 320", "Global ConvNeXt 50/50",
        "Stretch + dual 50/50", "Global + dual 50/50", "Historical fixed sigmoid"]
    colors = ["#8998a8", "#7088b0", "#4477aa", "#8998a8", "#66aabb", "#228877", "#9977aa"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), gridspec_kw={"width_ratios": [1, 1.1]})
    bars = axes[0].barh(labels, [metrics[n]["mae"] for n in names], color=colors)
    axes[0].bar_label(bars, fmt="%.4f", padding=4, fontsize=9)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 3.35)
    axes[0].set_xlabel("Development OOF MAE (years; lower is better)")
    axes[0].set_title("08E · Five-fold representation and fixed fusion", loc="left", weight="bold", fontsize=11)
    pairs = [("dualview_320", "letterbox_320", "Dual − letterbox (primary)", "#4477aa"),
        ("fixed_global_dual_50_50", "global_convnext_50_50", "Global+dual − global", "#228877"),
        ("fixed_global_dual_50_50", "dualview_320", "Global+dual − dual", "#228877"),
        ("historical_fixed_sigmoid", "fixed_global_dual_50_50", "Historical gate − global+dual", "#9977aa")]
    for index, (candidate, reference, label, color) in enumerate(pairs):
        row = comparisons.loc[(comparisons.candidate == candidate) & (comparisons.reference == reference)].iloc[0]
        axes[1].plot([row.conditional_ci95_low, row.conditional_ci95_high], [index, index], color=color, lw=2)
        axes[1].plot(row.mae_difference, index, "o", color=color)
    axes[1].set_yticks(range(len(pairs)), [p[2] for p in pairs], fontsize=9)
    axes[1].invert_yaxis()
    axes[1].axvline(0, color="#555555", ls="--", lw=1)
    axes[1].set_xlim(-.235, .15)
    axes[1].set_xlabel("MAE difference (years; negative favors candidate)")
    axes[1].set_title("Conditional 95% grouped intervals", loc="left", weight="bold", fontsize=11)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(.02, .025, "1,727 development images · five grouped folds · seed 20260903 · 1,000 paired bootstrap draws\nValidation-selected OOF after screening. Intervals omit training/selection uncertainty; secondary comparisons are unadjusted.", fontsize=9)
    fig.tight_layout(rect=[0, .10, 1, 1], w_pad=3)
    fig.savefig("docs/assets/representation-fivefold.svg")
    svg = Path("docs/assets/representation-fivefold.svg")
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines())+"\n")
    fig.savefig("artifacts/representation-fivefold-preview.png", dpi=140)
    plt.close(fig)
    print("Wrote aggregate-only representation-fivefold.svg")


if __name__ == "__main__":
    main()

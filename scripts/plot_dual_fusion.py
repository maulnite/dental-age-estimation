"""Aggregate-only 08F results; no fitting or patient-level exports."""
import json
import os
from pathlib import Path

os.environ["MPLCONFIGDIR"] = str(Path("artifacts/matplotlib-config").resolve())
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    root = Path("runs/stage08f-dual-fusion-v1")
    if not json.loads((root/"verification.json").read_text())["all_passed"]:
        raise ValueError("Plot only independently verified results")
    metrics = json.loads((root/"metrics.json").read_text())
    comparisons = pd.read_csv(root/"paired-bootstrap.csv")
    names = ["global_convnext_50_50", "dualview_320", "fixed_global_dual_50_50", "historical_fixed_sigmoid",
        "cf_constant_weight", "cf_piecewise_gate", "cf_capped_sigmoid", "cf_logistic_gate"]
    labels = ["Global ConvNeXt", "Dual-view", "Fixed global+dual 50/50", "Historical fixed sigmoid",
        "CF constant weight", "CF piecewise gate", "CF capped sigmoid", "CF logistic gate"]
    colors = ["#8998a8", "#7088b0", "#228877", "#8998a8", "#4477aa", "#66aabb", "#9977aa", "#dd8844"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.4), gridspec_kw={"width_ratios": [1.1, 1]})
    bars = axes[0].barh(labels, [metrics[n]["mae"] for n in names], color=colors)
    axes[0].bar_label(bars, fmt="%.4f", padding=4, fontsize=9)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, max(m["mae"] for m in metrics.values())*1.18)
    axes[0].set_xlabel("Development OOF MAE (years; lower is better)")
    axes[0].set_title("08F · All controls and cross-fitted methods", loc="left", weight="bold", fontsize=11)
    for index, method in enumerate(names[-4:]):
        row = comparisons.loc[(comparisons.candidate == method) & (comparisons.reference == "fixed_global_dual_50_50")].iloc[0]
        axes[1].plot([row.conditional_ci95_low, row.conditional_ci95_high], [index, index], color=colors[index+4], lw=2)
        axes[1].plot(row.mae_difference, index, "o", color=colors[index+4])
    axes[1].set_yticks(range(4), ["Constant", "Piecewise", "Capped sigmoid", "Logistic (primary)"])
    axes[1].invert_yaxis()
    axes[1].axvline(0, color="#555555", ls="--", lw=1)
    axes[1].set_xlabel("MAE difference vs fixed 50/50 (years)")
    axes[1].set_title("Conditional 95% grouped intervals", loc="left", weight="bold", fontsize=11)
    for ax in axes: ax.spines[["top", "right"]].set_visible(False)
    fig.text(.02, .025, "1,727 development images · five grouped meta folds · seed 20260903 · CPU only\nIntervals omit training/meta-fitting/selection uncertainty. Secondary comparisons are unadjusted; oracles are excluded.", fontsize=9)
    fig.tight_layout(rect=[0, .10, 1, 1], w_pad=3)
    svg = Path("docs/assets/dual-fusion.svg")
    fig.savefig(svg)
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines())+"\n")
    fig.savefig("artifacts/dual-fusion-preview.png", dpi=140)
    plt.close(fig)
    print("Wrote aggregate-only dual-fusion.svg")


if __name__ == "__main__":
    main()

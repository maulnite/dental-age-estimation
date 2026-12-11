"""Aggregate-only scientific figures for completed representation/gating studies."""
import json
import os
from pathlib import Path

os.environ["MPLCONFIGDIR"] = str(Path("artifacts/matplotlib-config").resolve())
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

assets = Path("docs/assets")
assets.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none"})
rep = json.loads(Path("runs/representation-screen-v1/aggregate/metrics.json").read_text())
fig, ax = plt.subplots(figsize=(8.8, 4.3))
names = ["stretch_256", "letterbox_256", "letterbox_320", "dualview_320"]
labels = ["Stretch 256", "Letterbox 256", "Letterbox 320", "Dual-view 320"]
bars = ax.barh(labels, [rep[n]["mae"] for n in names], color=["#8899aa", "#6688bb", "#4477aa", "#228877"])
ax.bar_label(bars, fmt="%.4f", padding=5)
ax.invert_yaxis(); ax.set_xlim(0, 3.05); ax.set_xlabel("Validation MAE (years; lower is better)")
ax.set_title("08C · Representation screening", loc="left", weight="bold")
ax.spines[["top", "right"]].set_visible(False)
fig.text(.02, .025, "345 development fold-0 images · seed 20260903 · conditional screening, not five-fold OOF", fontsize=9)
fig.tight_layout(rect=[0, .06, 1, 1])
fig.savefig(assets/"representation-screen.svg")
fig.savefig("artifacts/representation-screen-preview.png", dpi=140)
plt.close(fig)

directory = Path("runs/stage08d-expert-gating-v1")
metrics = json.loads((directory/"metrics.json").read_text())
comparison = pd.read_csv(directory/"paired-bootstrap.csv")
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1.15, 1]})
names = ["stretch_256", "dualview_320", "fixed_50_50", "cf_global_weight", "cf_agebin_gate", "cf_sigmoid_gate", "cf_linear_gate"]
labels = ["Stretch", "Dual-view", "Fixed 50/50", "CF constant", "CF age-bin", "CF sigmoid", "CF linear"]
colors = ["#8899aa"]*3+["#4477aa", "#66aabb", "#228877", "#9977aa"]
bars = axes[0].barh(labels, [metrics[n]["mae"] for n in names], color=colors)
axes[0].bar_label(bars, fmt="%.4f", padding=4, fontsize=9)
axes[0].invert_yaxis(); axes[0].set_xlim(0, max(metrics[n]["mae"] for n in names)*1.17)
axes[0].set_xlabel("Cross-fitted screening MAE (years)")
axes[0].set_title("08D · All predeclared methods", loc="left", weight="bold")
for index, method in enumerate(names[-3:]):
    row = comparison.loc[(comparison.candidate == method) & (comparison.reference == "cf_global_weight")].iloc[0]
    axes[1].plot([row.conditional_ci95_low, row.conditional_ci95_high], [index, index], color=colors[index+4], lw=2)
    axes[1].plot(row.mae_difference, index, "o", color=colors[index+4])
axes[1].set_yticks(range(3), ["Age-bin", "Sigmoid (primary)", "Linear"])
axes[1].invert_yaxis(); axes[1].axvline(0, color="#555555", ls="--", lw=1)
axes[1].set_xlabel("MAE difference vs CF constant (years)")
axes[1].set_title("Conditional 95% grouped intervals", loc="left", weight="bold", fontsize=10)
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
fig.text(.02, .025, "345 development fold-0 images · five grouped meta folds · seed 20260903\nIntervals omit fitting/selection uncertainty; secondary comparisons are unadjusted. No unseen-test claim.", fontsize=9)
fig.tight_layout(rect=[0, .10, 1, 1], w_pad=3)
fig.savefig(assets/"expert-gating.svg")
fig.savefig("artifacts/expert-gating-preview.png", dpi=140)
plt.close(fig)
print("Wrote aggregate-only representation-screen.svg and expert-gating.svg")

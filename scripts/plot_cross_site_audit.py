"""Public aggregate-only figure; no image identifiers or patient-level vectors."""
import json
import os
from pathlib import Path

os.environ["MPLCONFIGDIR"] = str(Path("artifacts/matplotlib-config").resolve())
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    proof = json.loads(Path("docs/results/cross-site-collapse-audit-verification.json").read_text())
    if not proof["all_passed"]:
        raise ValueError("Unverified diagnostic")
    statistics = proof["feature_statistics"]
    layers = ["backbone.stem", *[f"backbone.stages.{i}" for i in range(4)], "backbone", "head.0"]
    labels = ["Stem", "Stage 0", "Stage 1", "Stage 2", "Stage 3", "Pooled", "Head LN"]
    models = [("iium_best", "IIUM best · epoch 1", "#D55E00"),
              ("iium_last", "IIUM last · epoch 6", "#CC79A7"),
              ("fkg_best", "FKG best · epoch 15", "#0072B2")]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={"width_ratios": [1, 1, .8]})
    for axis, branch in zip(axes[:2], ["global", "local"]):
        for model, label, color in models:
            ratios = []
            for layer in layers:
                view = "fused" if layer == "head.0" else branch
                key = "/fp32/"+layer+"/"+view
                initial = statistics["initial_iium"+key]["mean_coordinate_std"]
                ratios.append(statistics[model+key]["mean_coordinate_std"]/initial)
            axis.plot(range(len(layers)), np.maximum(ratios, 1e-12), "o-", color=color, label=label, linewidth=2)
        axis.axhline(1, color="#666666", linestyle="--", linewidth=1, label="Pretrained reference")
        axis.set_yscale("log")
        axis.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
        axis.set_title(branch.capitalize()+" branch · FP32", fontweight="bold")
        axis.set_ylabel("Mean coordinate SD / pretrained SD")
        axis.grid(axis="y", alpha=.2)
    x = np.arange(3)
    for offset, precision, color in [(-.18, "amp", "#56B4E9"), (.18, "fp32", "#009E73")]:
        values = [proof["scores"][model+"/"+precision]["prediction_std"] for model, _, _ in models]
        axes[2].bar(x+offset, np.maximum(values, 1e-6), width=.34, color=color, label=precision.upper())
    axes[2].set_yscale("log")
    axes[2].set_xticks(x, ["IIUM best", "IIUM last", "FKG best"], rotation=20, ha="right")
    axes[2].set_ylabel("Prediction SD, years (270 IIUM images)")
    axes[2].set_title("Inference precision", fontweight="bold")
    axes[2].legend(frameon=False)
    axes[2].grid(axis="y", alpha=.2)
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Cross-site saved-checkpoint audit · no optimizer updates", fontsize=16, fontweight="bold")
    fig.text(.02, .015, "Features: same 12 hash-selected IIUM training images; global/local kept separate. Head LN uses both views. "
             "Spatial means only. IIUM-last AMP SD = 0 (drawn at 10⁻⁶).", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, .07, 1, .93))
    destination = Path("docs/assets/cross-site-collapse-audit.svg")
    fig.savefig(destination, metadata={"Date": None}, bbox_inches="tight")
    destination.write_text("\n".join(line.rstrip() for line in destination.read_text().splitlines())+"\n")
    fig.savefig("artifacts/cross-site-collapse-audit-preview.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

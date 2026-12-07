"""Export a training-curve figure from a completed, checksummed development run."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from dental_age.provenance import file_hash


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_directory")
    parser.add_argument("--output",default="docs/assets/baseline-fold0-training.svg")
    parser.add_argument("--preview",help="Optional local PNG preview path")
    args = parser.parse_args()
    root = Path(args.run_directory)
    result = json.loads((root/"result.json").read_text())
    if result["status"] != "complete" or result["scope"] != "development-baseline":
        raise SystemExit("Expected a completed development baseline, not a smoke run.")
    checksums = json.loads((root/"checksums.json").read_text())
    for name in ["history.csv","dummy-validation.json"]:
        if file_hash(root/name) != checksums[name]:
            raise SystemExit("Run files changed after artifact creation.")
    history = pd.read_csv(root/"history.csv")
    dummy = json.loads((root/"dummy-validation.json").read_text())
    best_epoch = result["best_epoch"]
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10,
                         "svg.fonttype":"none", "svg.hashsalt":"dental-age-training",
                         "axes.spines.top":False,"axes.spines.right":False,
                         "axes.edgecolor":"#D6DEE8","axes.labelcolor":"#405369",
                         "xtick.color":"#405369","ytick.color":"#405369"})
    fig, axes = plt.subplots(1,2,figsize=(10.8,3.8))
    for axis, (column,title,dummy_key,color) in zip(axes,[
        ("val_mae","Validation MAE","mae","#175C7B"),
        ("val_macro_mae","Validation macro age-bin MAE","macro_mae","#2B9589"),
    ]):
        axis.plot(history.epoch,history[column],color=color,linewidth=2,marker="o",markersize=4,label="EfficientNet-B0")
        axis.axhline(dummy[dummy_key],color="#9BA8B7",linestyle="--",linewidth=1,label="Train-median dummy")
        axis.axvline(best_epoch,color="#B88746",linestyle=":",linewidth=1.3,label=f"Selected epoch {best_epoch}")
        axis.set(title=title,xlabel="Epoch",ylabel="Error (years)",ylim=(0,None))
        axis.set_xticks(history.epoch[::2])
        axis.set_axisbelow(True)
        axis.grid(alpha=0.15)
    axes[0].legend(frameon=False,fontsize=8)
    fig.text(0.06,0.015,"Development fold 0 · 345 validation images · checkpoint selected by validation MAE · historical holdout not evaluated",
             fontsize=9,color="#64748B")
    fig.tight_layout(rect=(0,0.07,1,1),w_pad=2)
    output=Path(args.output)
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,metadata={"Date":None,"Creator":"Dental Age Estimation research pipeline"})
    if args.preview:
        preview=Path(args.preview)
        preview.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(preview,dpi=150)
    plt.close(fig)
    print(output)


if __name__=="__main__":
    main()

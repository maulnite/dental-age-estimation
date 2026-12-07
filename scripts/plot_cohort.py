"""Export aggregate cohort figures; no radiographs or patient rows are exported."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from dental_age.provenance import file_hash


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", default="data/processed/legacy-v2")
    parser.add_argument("--output", default="docs/assets/cohort-overview.svg")
    parser.add_argument("--preview", help="Optional local PNG preview path")
    args = parser.parse_args()
    prepared = Path(args.prepared)
    audit = json.loads((prepared/"audit-summary.json").read_text())
    for name in ["cleanv3_all_roles.csv", "development.csv"]:
        if file_hash(prepared/name) != audit["files"][name]:
            raise SystemExit("Prepared cohort changed after audit")
    frame = pd.read_csv(prepared/"cleanv3_all_roles.csv")
    dev = pd.read_csv(prepared/"development.csv")
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10,
                         "svg.fonttype":"none", "svg.hashsalt":"dental-age-cleanv3",
                         "axes.spines.top":False,"axes.spines.right":False,
                         "axes.edgecolor":"#D6DEE8", "axes.labelcolor":"#405369",
                         "xtick.color":"#405369", "ytick.color":"#405369"})
    fig, (left,right) = plt.subplots(1,2,figsize=(11.5,3.6),gridspec_kw={"width_ratios":[1.8,1]})
    fig.patch.set_facecolor("#FFFFFF")
    bins = np.arange(0, np.ceil(frame.age_years.max()/5)*5+5, 5)
    values = [frame.loc[frame.source==s,"age_years"] for s in ["fkg_ub","iium"]]
    left.hist(values,bins=bins,stacked=True,color=["#175C7B","#42A79B"],
              label=[f"FKG UB · {len(values[0]):,}",f"IIUM · {len(values[1]):,}"],rwidth=0.90)
    left.set(title=f"CLEAN V3 age distribution · n = {len(frame):,}",xlabel="Age (years)",ylabel="Images")
    left.legend(frameon=False,loc="upper right",fontsize=9)
    left.set_axisbelow(True)
    left.grid(axis="y",alpha=0.16)
    counts = dev.cv_fold.value_counts().sort_index()
    bars = right.bar([f"F{k}" for k in counts.index],counts.values,color="#175C7B",width=0.64)
    right.bar_label(bars,padding=5,fontsize=10,color="#175C7B")
    right.set(title="Frozen development folds",ylabel="Images",ylim=(0,counts.max()*1.22))
    right.set_axisbelow(True)
    right.grid(axis="y",alpha=0.16)
    fig.text(0.06,0.015,"Grouped by historical near-duplicate candidates · 1,727 development / 288 historical holdout · leakage = 0",
             fontsize=9,color="#64748B")
    fig.tight_layout(rect=(0,0.07,1,1),w_pad=3)
    output = Path(args.output)
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,metadata={"Date":None,"Creator":"Dental Age Estimation research pipeline"})
    if args.preview:
        preview = Path(args.preview)
        preview.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(preview,dpi=150)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()

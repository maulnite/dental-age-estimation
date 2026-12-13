"""Verified aggregate normalization comparison; no individual images or predictions."""
import json
import os
from pathlib import Path
import sys

os.environ['MPLCONFIGDIR'] = str(Path('artifacts/matplotlib-config').resolve())
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dental_age.data import load_config
from dental_age.provenance import file_hash


def main():
    proof = json.loads(Path('docs/results/normalization-screen-verification.json').read_text())
    if not proof['all_passed'] or proof['model_run_id'] != 'e4sudiaz':
        raise ValueError('Expected the independently verified normalization result')
    spec = load_config('configs/normalization-screen.yaml')
    directories = [Path(spec['control']['directory']), Path(spec['style_reference']['directory']), Path(spec['output'])/'model']
    histories, groups = [], []
    for directory in directories:
        sums = json.loads((directory/'checksums.json').read_text())
        for name in ['history.csv','subgroups.csv']:
            if file_hash(directory/name) != sums[name]:
                raise ValueError('Frozen aggregate input changed')
        histories.append(pd.read_csv(directory/'history.csv'))
        table = pd.read_csv(directory/'subgroups.csv')
        groups.append(table.loc[table.role.eq('target')].set_index('age_bin'))
    bins = ['0–10','10–18','18–30','30–45','45–60']
    assert all(group.loc[bins,'n'].tolist() == groups[0].loc[bins,'n'].tolist() for group in groups)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none'})
    fig, axes = plt.subplots(1,2,figsize=(12.5,4.8))
    colors = ['#0072B2','#009E73','#D55E00']
    labels = ['Raw control','Style augmentation','Percentile + CLAHE']
    x = np.arange(len(bins))
    for i,(history,group,color,label) in enumerate(zip(histories,groups,colors,labels)):
        axes[0].plot(history.epoch,history.mae,'o-',color=color,label=label,linewidth=2,markersize=3)
        selected = history.loc[history.mae.idxmin()]
        axes[0].scatter([selected.epoch],[selected.mae],marker='*',s=170,color=color,zorder=4)
        axes[1].bar(x+(i-1)*.25,group.loc[bins,'model_mae'],width=.25,color=color,label=label)
    axes[0].set(title='IIUM source-validation learning',xlabel='Completed epoch',ylabel='MAE, years · same 270 images')
    axes[0].set_xticks([1,5,10,15,20])
    axes[0].legend(frameon=False,fontsize=8)
    axes[1].set(title='FKG target errors after source selection',ylabel='MAE, years · same 75 images')
    axes[1].set_xticks(x,[f'{b}\nn={int(groups[0].loc[b,"n"])}' for b in bins])
    axes[1].set_xlabel('Age bin, years · no 60+ target cases')
    axes[1].legend(frameon=False,fontsize=8,loc='upper left')
    for axis in axes:
        axis.set_ylim(bottom=0)
        axis.grid(axis='y',alpha=.2)
        axis.set_axisbelow(True)
        axis.spines[['top','right']].set_visible(False)
    primary = next(row for row in proof['comparison']['paired_comparisons'] if row['role']=='primary')
    metrics = proof['comparison']['metrics']
    fig.suptitle('Source-only intensity normalization · seed 20260903',fontsize=15,fontweight='bold')
    fig.text(.02,.025,
        f"Primary target macro MAE: {metrics['control']['target']['model']['macro_mae']:.4f} → "
        f"{metrics['candidate']['target']['model']['macro_mae']:.4f}; difference {primary['candidate_minus_control']:+.4f}, "
        f"conditional group CI [{primary['conditional_ci95_low']:+.4f}, {primary['conditional_ci95_high']:+.4f}].\n"
        'Normalization improves target MAE and worsens source MAE. Stars mark source-selected checkpoints; one-seed exploratory development result.',
        fontsize=8,color='#555555')
    fig.tight_layout(rect=(0,.09,1,.94))
    destination = Path('docs/assets/normalization-screen.svg')
    fig.savefig(destination,bbox_inches='tight',metadata={'Date':None})
    destination.write_text('\n'.join(line.rstrip() for line in destination.read_text().splitlines())+'\n')
    fig.savefig('artifacts/normalization-screen-preview.png',dpi=120,bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()

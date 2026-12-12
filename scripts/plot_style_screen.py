"""Verified aggregate learning curves and target age-bin errors; no patient rows."""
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
    proof = json.loads(Path('docs/results/style-screen-verification.json').read_text())
    if not proof['all_passed'] or proof['model_run_id'] != '8hxdeato':
        raise ValueError('Expected the independently verified style result')
    spec = load_config('configs/style-screen.yaml')
    directories = [Path(spec['control']['directory']), Path(spec['output'])/'model']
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
    assert groups[0].loc[bins,'n'].tolist() == groups[1].loc[bins,'n'].tolist()
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none'})
    fig, axes = plt.subplots(1,2,figsize=(12.5,4.8))
    colors = ['#0072B2','#009E73']
    labels = ['Control · baseline augmentation','Style · brightness/contrast/gamma']
    x = np.arange(len(bins))
    for i,(history,group,color,label) in enumerate(zip(histories,groups,colors,labels)):
        axes[0].plot(history.epoch,history.mae,'o-',color=color,label=label,linewidth=2,markersize=3)
        selected = history.loc[history.mae.idxmin()]
        axes[0].scatter([selected.epoch],[selected.mae],marker='*',s=170,color=color,zorder=4)
        axes[1].bar(x+(i-.5)*.36,group.loc[bins,'model_mae'],width=.36,color=color,label=label)
    axes[0].set(title='IIUM source-validation learning',xlabel='Completed epoch',ylabel='MAE, years · same 270 images')
    axes[0].set_xticks([1,5,10,15,20])
    axes[0].legend(frameon=False,fontsize=8)
    axes[1].set(title='FKG target errors after source selection',ylabel='MAE, years · same 75 images')
    axes[1].set_xticks(x, [f'{b}\nn={int(groups[0].loc[b,"n"])}' for b in bins])
    axes[1].set_xlabel('Age bin, years · no 60+ target cases')
    axes[1].legend(frameon=False,fontsize=8,loc='upper left')
    for axis in axes:
        axis.set_ylim(bottom=0)
        axis.grid(axis='y',alpha=.2)
        axis.set_axisbelow(True)
        axis.spines[['top','right']].set_visible(False)
    fig.suptitle('Source-only photometric style screen · seed 20260903',fontsize=15,fontweight='bold')
    fig.text(.02,.025,'Primary target macro MAE: 6.3763 → 5.6879; difference −0.6883, conditional group CI [−1.0880, −0.2414].\n'
             'Stars mark source-selected checkpoints (control 20, style 14/19). Exploratory development target; one training seed.',
             fontsize=8,color='#555555')
    fig.tight_layout(rect=(0,.09,1,.94))
    destination = Path('docs/assets/style-screen.svg')
    fig.savefig(destination,bbox_inches='tight',metadata={'Date':None})
    destination.write_text('\n'.join(line.rstrip() for line in destination.read_text().splitlines())+'\n')
    fig.savefig('artifacts/style-screen-preview.png',dpi=120,bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()

"""Aggregate-only figure for the verified, predeclared 08B methods."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--evidence',default='docs/results/stage08b-smart-verification.json')
    parser.add_argument('--output',default='docs/assets/stage08b-smart.svg')
    parser.add_argument('--preview')
    args=parser.parse_args()
    p=json.loads(Path(args.evidence).read_text())
    methods=['fixed_50_50','cf_three_mae_step05','cf_affine','cf_huber_calibration','cf_ageaware_weight',
             'cf_logistic_gate','cf_hgb_stacker','cf_hgb_3model']
    labels=['Fixed 50/50','Three-model simplex','Affine','Huber','Predicted-age weights','Logistic gate','HGB two models','HGB three models']
    colors=['#C98927','#178E83','#71869A','#4D6781','#B48A60','#7456AE','#D66E57','#C4536C']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.5,'svg.fonttype':'none','svg.hashsalt':'stage08b-smart-v1',
                         'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#D6DEE8',
                         'axes.labelcolor':'#405369','xtick.color':'#405369','ytick.color':'#405369'})
    fig,axes=plt.subplots(2,2,figsize=(13.5,9))
    fig.patch.set_facecolor('white')
    scores,intervals,ages,quartiles=axes.ravel()
    values=[p['metrics'][m]['mae'] for m in methods]
    bars=scores.barh(labels,values,color=colors,height=.65)
    scores.bar_label(bars,labels=[f'{v:.4f}' for v in values],padding=4,fontsize=9)
    scores.invert_yaxis()
    scores.set(title='Predeclared methods · development OOF MAE',xlabel='Years · lower is better',xlim=(0,max(values)*1.15))
    rows=[r for r in p['bootstrap'] if r['reference']=='fixed_50_50']
    lookup={m:(l,c) for m,l,c in zip(methods,labels,colors)}
    for i,row in enumerate(rows):
        value,low,high=row['mae_difference'],row['conditional_ci95_low'],row['conditional_ci95_high']
        intervals.plot([low,high],[i,i],color=lookup[row['candidate']][1],linewidth=2)
        intervals.plot(value,i,'o',color=lookup[row['candidate']][1],markersize=6)
    intervals.axvline(0,linestyle='--',color='#8A9DAF',linewidth=1)
    intervals.set_yticks(range(6),[lookup[r['candidate']][0]+(' *' if r['role']=='primary' else '') for r in rows])
    intervals.set_ylim(5.7,-.7)
    intervals.set(title='Method − fixed MAE · conditional 95% CI',xlabel='Years · * primary: logistic gate')
    subgroup=pd.DataFrame(p['subgroups'])
    q=pd.DataFrame(p['disagreement_quartiles'])
    age_labels=['0–10','10–18','18–30','30–45','45–60','60+']
    for index in [0,1,5,7]:
        method=methods[index]
        a=subgroup.loc[(subgroup.method==method)&(subgroup.group=='age_bin')].set_index('value').loc[age_labels]
        ages.plot(range(6),a.mae,marker='o',color=colors[index],label=labels[index],markersize=4)
        rows=q.loc[q.method==method].set_index('quartile').loc[['Q1','Q2','Q3','Q4']]
        quartiles.plot(range(4),rows.mae,marker='o',color=colors[index],markersize=4)
    ages.set_xticks(range(6),age_labels)
    ages.set(title='Age-bin MAE · selected comparisons',xlabel='Age (years)',ylabel='MAE (years)',ylim=(0,10))
    quartiles.set_xticks(range(4),['Q1','Q2','Q3','Q4'])
    quartiles.set(title='Base-prediction disagreement quartiles',xlabel='Low → high disagreement',ylabel='MAE (years)',ylim=(0,5))
    for ax in axes.ravel():
        ax.set_axisbelow(True)
        ax.grid(axis='x' if ax in [scores,intervals] else 'y',alpha=.15)
    handles,legend=ages.get_legend_handles_labels()
    fig.legend(handles,legend,loc='upper left',bbox_to_anchor=(.04,.90),frameon=False,ncol=4,fontsize=9.5)
    fig.text(.045,.965,'Stage 08B · calibration, stacking and predicted-age gates',fontsize=16,weight='bold',color='#173F58')
    fig.text(.045,.925,'1,727 development images · five frozen folds · six methods · base/meta seed 20260903 · CPU only',fontsize=10,color='#536A7B')
    fig.text(.045,.025,'Conditional development estimates; not fully nested. All methods retained; no score-selected primary or multiplicity adjustment.',fontsize=9,color='#64748B')
    fig.subplots_adjust(left=.15,right=.97,top=.80,bottom=.12,hspace=.58,wspace=.48)
    output=Path(args.output)
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,metadata={'Date':None,'Creator':'Dental Age Estimation research pipeline'})
    if output.suffix.lower()=='.svg': output.write_text('\n'.join(line.rstrip() for line in output.read_text().splitlines())+'\n')
    if args.preview: fig.savefig(args.preview,dpi=150)
    plt.close(fig)
    print(output)


if __name__=='__main__': main()

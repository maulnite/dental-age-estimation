"""Refit frozen meta methods independently, replay downloaded states and audit results."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[key] = "4"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, HuberRegressor, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from verify_crossfitted_ensemble import same, independent_metrics, compare_metrics
from dental_age.backbone_study import checked_payload
from dental_age.crossfitted_ensemble import membership_hash
from dental_age.provenance import environment, file_hash, utc_now, write_json
from dental_age.smart_stacking import COMPARISONS, METHODS, PRIMARY, SCOPE, load_inputs, predict_meta, verify_spec
from dental_age.three_model_ensemble import MODELS_THREE, checked_restore
from dental_age.tracking import configure_storage


def independent_age_weight(first,second,y,held_first,held_second,params):
    grid=np.linspace(0.,1.,101)
    def search(a,b,target):
        scores=[float(np.abs(w*a+(1-w)*b-target).mean()) for w in grid]
        return float(grid[int(np.argmin(scores))])
    global_w=search(first,second,y)
    train_bins=np.digitize((first+second)/2,[10,18,30,45,60],right=False)
    test_bins=np.digitize((held_first+held_second)/2,[10,18,30,45,60],right=False)
    weights=[]
    for index in range(6):
        mask=train_bins==index
        n=int(mask.sum())
        raw=search(first[mask],second[mask],y[mask]) if n>=40 else global_w
        weights.append((n*raw+100.*global_w)/(n+100.))
    w=np.asarray(weights)[test_bins]
    return w*held_first+(1-w)*held_second,global_w,weights


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--spec',default='configs/stage08b-smart.yaml')
    parser.add_argument('--output',default='artifacts/stage08b-smart-verification.json')
    args=parser.parse_args()
    spec,parent,previous,fixed=verify_spec(args.spec)
    output=Path(args.output)
    if output.exists() or not output.resolve().is_relative_to(Path.cwd().resolve()):
        raise SystemExit('Use a new project-local verification output')
    directory=Path(spec['output'])
    result,sums=checked_payload(directory,SCOPE)
    checked_restore(directory,{**result,'checksums_sha256':file_hash(directory/'checksums.json')},SCOPE)
    assert json.loads((directory/'status.json').read_text())['status']=='complete'
    provenance=json.loads((directory/'provenance.json').read_text())
    assert not provenance['git']['dirty'] and provenance['spec_sha256']==file_hash(args.spec)
    assert provenance['environment']['packages']==environment()['packages']
    assert provenance['manifest_sha256']==spec['manifest_sha256']
    for path,digest in {**spec['source_sha256'],args.spec:file_hash(args.spec)}.items():
        content=subprocess.check_output(['git','show',f"{provenance['git']['commit']}:{path}"])
        assert hashlib.sha256(content).hexdigest()==digest
    manifest,bases,controls,inputs=load_inputs(spec,parent,previous,fixed)
    frame=pd.read_csv(directory/'oof_predictions.csv')
    metadata=['sample_id','age_years','source','age_bin','group_id','cv_fold']
    for key in metadata: assert np.array_equal(frame[key].to_numpy(),manifest[key].to_numpy())
    # Load the downloaded cloud bundle, not only the original in-memory states.
    states=joblib.load(Path('artifacts/restored')/result['run_id']/'meta-models.joblib')
    details=json.loads((directory/'meta-fit-details.json').read_text())
    splits=json.loads((directory/'split-audit.json').read_text())
    assert len(states)==30 and len(details)==30 and len(splits)==5
    y=manifest.age_years.to_numpy(dtype=float)
    a,b,c=[bases[name] for name in MODELS_THREE]
    x=np.column_stack([a,b,(a+b)/2,a-b,np.abs(a-b)])
    x3=np.column_stack([x,c])
    expected={**bases,**controls,**{m:np.full(len(y),np.nan) for m in METHODS}}
    fit_checks=[]
    for fold in range(5):
        held=manifest.cv_fold.to_numpy()==fold
        train=~held
        split=splits[fold]
        assert split['held_fold']==fold and split['meta_train_n']==train.sum() and split['held_n']==held.sum()
        assert not set(manifest.loc[train,'group_id']) & set(manifest.loc[held,'group_id'])
        for mask,prefix in [(train,'meta_train'),(held,'held')]:
            assert split[prefix+'_membership_sha256']==membership_hash(manifest.loc[mask])
            assert split[prefix+'_groups']==manifest.loc[mask,'group_id'].nunique()
        for method in METHODS:
            state=states[f'{method}/fold_{fold}']
            assert state['method']==method and state['seed']==20260903
            records=[d for d in details if d['method']==method and d['held_fold']==fold]
            assert len(records)==1
            record=records[0]
            for key,value in split.items(): assert record[key]==value
            assert not record.get('warnings',[])
            params=spec['parameters'][method]
            fit_x,held_x=x[train],x[held]
            if method in ['cf_affine','cf_huber_calibration']:
                model=(LinearRegression if method=='cf_affine' else HuberRegressor)(**params)
                model.fit(fit_x[:,2:3],y[train])
                prediction=model.predict(held_x[:,2:3])
                same(state['estimator'].coef_,model.coef_)
                same(state['estimator'].intercept_,model.intercept_)
            elif method=='cf_ageaware_weight':
                prediction,global_w,weights=independent_age_weight(a[train],b[train],y[train],a[held],b[held],params)
                same(state['global_weight'],global_w)
                same(state['bin_weights'],weights)
                for index,row in enumerate(record['bins']):
                    mask=np.digitize((a[train]+b[train])/2,[10,18,30,45,60])==index
                    assert row['n_meta_train']==mask.sum()
                    same(row['final_weight'],weights[index])
            elif method=='cf_logistic_gate':
                target=(np.abs(a[train]-y[train])<np.abs(b[train]-y[train])).astype(int)
                if len(np.unique(target))==1:
                    probability=np.full(held.sum(),float(target[0]))
                    assert state['constant_probability']==target[0]
                else:
                    model=make_pipeline(StandardScaler(**params['scaler']),LogisticRegression(**params['classifier']))
                    model.fit(fit_x,target)
                    probability=model.predict_proba(held_x)[:,1]
                    same(state['estimator'][0].mean_,fit_x.mean(axis=0))
                    same(state['estimator'][-1].coef_,model[-1].coef_)
                    same(state['estimator'][-1].intercept_,model[-1].intercept_)
                    assert state['estimator'][-1].random_state==20260903
                prediction=probability*a[held]+(1-probability)*b[held]
            else:
                if method=='cf_hgb_3model': fit_x,held_x=x3[train],x3[held]
                model=HistGradientBoostingRegressor(**params)
                model.fit(fit_x,y[train])
                prediction=model.predict(held_x)
                assert model.n_iter_==250 and not model.do_early_stopping_
                assert state['estimator'].random_state==20260903 and state['estimator'].n_iter_==250
            restored=predict_meta(state,{name:values[held] for name,values in bases.items()})
            same(restored,prediction)
            same(frame.loc[held,f'prediction_{method}'],prediction)
            expected[method][held]=prediction
            fit_checks.append({'method':method,'held_fold':fold,'independent_meta_train_refit_matches':True,
                               'downloaded_model_predictions_match':True})
    assert set(frame.columns)=={*metadata,*(f'prediction_{m}' for m in expected)}
    metrics=json.loads((directory/'metrics.json').read_text())
    assert set(metrics)==set(expected)
    for name,values in expected.items():
        same(frame[f'prediction_{name}'],values)
        compare_metrics(independent_metrics(y,values),metrics[name])
        compare_metrics(independent_metrics(y,values),result['metrics'][name])
    folds=pd.read_csv(directory/'fold_metrics.csv')
    subgroups=pd.read_csv(directory/'subgroup_metrics.csv')
    assert len(folds)==70 and len(subgroups)==112
    for row in folds.to_dict('records'):
        mask=manifest.cv_fold.to_numpy()==row.pop('fold')
        values=expected[row.pop('method')]
        compare_metrics(independent_metrics(y[mask],values[mask]),row)
    for row in subgroups.to_dict('records'):
        mask=manifest[row.pop('group')].to_numpy()==row.pop('value')
        values=expected[row.pop('method')]
        compare_metrics(independent_metrics(y[mask],values[mask]),{k:None if pd.isna(v) else v for k,v in row.items()})
    quartiles=pd.read_csv(directory/'disagreement-quartiles.csv')
    bins=pd.qcut(np.abs(a-b),4,labels=False,duplicates='drop')
    assert len(quartiles)==56
    for row in quartiles.to_dict('records'):
        mask=bins==int(row['quartile'][1:])-1
        assert row['n']==mask.sum()
        same(row['mae'],np.abs(expected[row['method']][mask]-y[mask]).mean())
    _,inverse=np.unique(manifest.group_id.astype(str),return_inverse=True)
    counts=np.bincount(inverse)
    draws=np.random.default_rng(20260903).integers(0,len(counts),size=(1000,len(counts)))
    comparisons=pd.read_csv(directory/'paired-bootstrap.csv').to_dict('records')
    assert [(r['candidate'],r['reference']) for r in comparisons]==COMPARISONS
    for row in comparisons:
        delta=np.abs(expected[row['candidate']]-y)-np.abs(expected[row['reference']]-y)
        total=np.bincount(inverse,weights=delta)
        interval=np.quantile(total[draws].sum(axis=1)/counts[draws].sum(axis=1),[.025,.975])
        same(row['mae_difference'],delta.mean())
        same([row['conditional_ci95_low'],row['conditional_ci95_high']],interval)
        assert row['role']==('primary' if (row['candidate'],row['reference'])==PRIMARY else 'secondary')
        assert row['multiplicity_adjusted'] is False
    configure_storage()
    import wandb
    key=os.environ.get('WANDB_API_KEY') or Path('.secrets/wandb-api-key').read_text().strip()
    api=wandb.Api(api_key=key,timeout=30)
    remote=[]
    for record in [result,*inputs.values()]:
        run=api.run('orieabyanm-brawijaya-university/orie-dental-age-estimation/'+record['run_id'])
        assert run.state=='finished'
        remote.append({'id':run.id,'state':run.state,'url':run.url})
    proof={'verified_at':utc_now(),'result':result,'source_git':provenance['git'],'manifest_sha256':spec['manifest_sha256'],
           'metrics':metrics,'meta_fit_checks':fit_checks,'split_audit':splits,'meta_fit_details':details,
           'bootstrap':comparisons,'folds':folds.to_dict('records'),
           'subgroups':[{k:None if pd.isna(v) else v for k,v in r.items()} for r in subgroups.to_dict('records')],
           'disagreement_quartiles':quartiles.to_dict('records'),'inputs':inputs,
           'restored_analysis_payloads':len(sums),'restored_input_payloads':sum(r['restored_payloads'] for r in inputs.values()),
           'all_sha256_match':True,'independent_meta_training_refits_match':True,'downloaded_models_replay_match':True,
           'independent_metrics_tables_and_group_bootstrap_match':True,'meta_train_held_group_overlap':0,
           'new_training_jobs':0,'remote_runs':remote}
    write_json(output,proof)
    print(json.dumps({'output':str(output),'all_passed':True,'analysis_payloads':len(sums),
                      'input_payloads':proof['restored_input_payloads'],'remote_runs_finished':len(remote)},indent=2))


if __name__=='__main__': main()

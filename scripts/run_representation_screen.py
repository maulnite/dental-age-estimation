"""Detached sequential 08C queue: reuse control, train three variants, restore all."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import pandas as pd
from dental_age.backbone_reporting import paired_group_bootstrap
from dental_age.backbone_study import atomic_json
from dental_age.cross_validation import named_metrics,validate_predictions
from dental_age.data import load_config,load_development
from dental_age.provenance import environment,file_hash,git_state,utc_now,write_json
from dental_age.representation import VARIANTS
from dental_age.representation_study import verify_spec,variant_config,validate_control,validate_representation
from dental_age.tracking import start_run,log_files
from run_backbone_study import process_identity,restore_result


def aggregate(spec_path,records,manifest):
    spec,original=verify_spec(spec_path)
    directory=Path(spec['output'])/'aggregate';directory.mkdir(exist_ok=False)
    val=manifest.loc[manifest.cv_fold==0].copy()
    frame=val[['sample_id','age_years','source','age_bin','group_id','cv_fold']].copy()
    predictions={}
    metrics={}
    subgroups=[]
    for variant in VARIANTS:
        source=Path(records[variant]['directory'])
        part=validate_predictions(pd.read_csv(source/'validation_predictions.csv'),0,manifest)
        values=part.prediction.to_numpy(dtype=float)
        predictions[variant]=values;frame[f'prediction_{variant}']=values
        metrics[variant]=named_metrics(val.age_years,values)
        metrics[variant]['composite']=.5*(metrics[variant]['mae']+metrics[variant]['macro_mae'])
        for column in ['source','age_bin']:
            for value in val[column].drop_duplicates():
                mask=val[column].to_numpy()==value
                subgroups.append({'variant':variant,'group':column,'value':str(value),**named_metrics(val.age_years.to_numpy()[mask],values[mask])})
    comparisons,_,_=paired_group_bootstrap(val,predictions,spec['seed'],spec['bootstrap_draws'])
    pairs=[('letterbox_256','stretch_256'),('letterbox_320','letterbox_256'),('dualview_320','letterbox_320'),
           ('letterbox_320','stretch_256'),('dualview_320','stretch_256')]
    lookup={(r['candidate'],r['reference']):r for r in comparisons}
    comparisons=[{**lookup[pair],'role':'primary' if pair==('dualview_320','letterbox_320') else 'secondary'} for pair in pairs]
    config={'tracking':{**original['tracking'],'group':spec['name']},'seed':spec['seed'],'scope':'representation-fold0-screening-summary','spec':spec}
    with start_run(config,directory,'representation-summary',spec['name']) as run:
        for record in records.values():run.use_artifact(record['artifact'],type='model')
        frame.to_csv(directory/'validation_predictions.csv',index=False)
        pd.DataFrame(subgroups).to_csv(directory/'subgroups.csv',index=False)
        pd.DataFrame(comparisons).to_csv(directory/'paired-bootstrap.csv',index=False)
        write_json(directory/'metrics.json',metrics)
        write_json(directory/'input-results.json',records)
        write_json(directory/'config.json',config)
        write_json(directory/'provenance.json',{'git':git_state(),'environment':environment(),'source_sha256':spec['source_sha256'],
                    'manifest_sha256':spec['manifest_sha256'],'spec_sha256':file_hash(spec_path),'created_at':utc_now()})
        lines=['# 08C fold-0 representation screening','', '345 validation rows; one seed 20260903; validation-selected development estimates.',
               'Control reused after exact input/model/runtime parity. Three new training jobs; all results retained.', '',
               '| Variant | MAE | RMSE | Macro MAE | 45+ macro MAE |','| :-- | --: | --: | --: | --: |']
        for name,m in metrics.items():
            lines.append(f"| {name} | {m['mae']:.4f} | {m['rmse']:.4f} | {m['macro_mae']:.4f} | {m['tail_45plus_macro_mae']:.4f} |")
            run.summary.update({f'{name}/{k}':v for k,v in m.items() if v is not None})
        lines+=['','Primary: dualview_320 minus letterbox_320. Intervals condition on fitted predictions and omit selection/training uncertainty.',
                'Only fold 0 is scored; this is not five-fold OOF or an independent test. No winner refit, extra seeds or later stages launched.','']
        (directory/'report.md').write_text('\n'.join(lines))
        names=['validation_predictions.csv','subgroups.csv','paired-bootstrap.csv','metrics.json','input-results.json','config.json','provenance.json','report.md']
        write_json(directory/'checksums.json',{n:file_hash(directory/n) for n in names})
        artifact=log_files(run,spec['name'],'cross-validation',[directory/n for n in names+['checksums.json']],metadata={'scope':config['scope']})
        artifact.wait()
        result={'status':'complete','scope':config['scope'],'run_id':run.id,'artifact':artifact.qualified_name,'wandb_url':run.url,'holdout_evaluated':False}
    write_json(directory/'result.json',result)
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--spec',default='configs/representation-screen.yaml');args=parser.parse_args()
    if Path.cwd().resolve()!=Path(__file__).resolve().parents[1] or git_state()['dirty']:raise SystemExit('Launch from clean committed project root')
    spec,original=verify_spec(args.spec)
    batch=Path(spec['output']);batch.mkdir(exist_ok=True)
    lock=(batch/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (batch/'status.json').exists():raise SystemExit('Existing queue state: preserve and inspect before recovery')
    logs=batch/'logs';logs.mkdir(exist_ok=True)
    write_json(batch/'protocol.json',{'sha256':file_hash(args.spec),'spec':spec})
    state={'status':'starting','started_at':utc_now(),'controller_pid':os.getpid(),'controller_start_ticks':process_identity(os.getpid()),
           'launch_git':git_state(),'active_job':None,'jobs':{v:{'status':'queued'} for v in VARIANTS}}
    def update():state['updated_at']=utc_now();atomic_json(batch/'status.json',state)
    def wait_clean():
        while git_state()['dirty']:
            state['status']='waiting-for-clean-git';update();time.sleep(5)
        verify_spec(args.spec);state['status']='running'
    update()
    try:
        manifest,_,_=load_development(original['data']['prepared_dir'])
        records={}
        for variant in VARIANTS:
            wait_clean();entry=state['jobs'][variant]
            if variant=='stretch_256':
                record=validate_control(args.spec,manifest)
                entry.update(status='reused',result=record);records[variant]=record;update();continue
            directory=batch/'jobs'/variant
            if directory.exists():raise RuntimeError('Existing partial scientific job: never automatically overwrite/retrain')
            with (logs/f'{variant}.log').open('a') as output:
                child=subprocess.Popen([sys.executable,'-u','scripts/representation_job.py','--spec',args.spec,'--variant',variant,'--output',str(directory)],
                                       stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT)
                state['active_job']=variant;entry.update(status='running',pid=child.pid,process_start_ticks=process_identity(child.pid),directory=str(directory),started_at=utc_now());update()
                while child.poll() is None:update();time.sleep(5)
                if child.returncode:raise RuntimeError(f'{variant} failed: {child.returncode}; inspect durable log')
            record=validate_representation(directory,variant_config(args.spec,variant),manifest)
            proof=restore_result(json.loads((directory/'result.json').read_text()),logs)
            entry.update(status='complete',result=record,restore_verified_files=proof['verified_files'],completed_at=utc_now())
            records[variant]=record;state['active_job']=None;update()
        wait_clean();state['status']='aggregating';update()
        result=aggregate(args.spec,records,manifest);proof=restore_result(result,logs)
        state.update(status='complete',result=result,restore_verified_files=proof['verified_files'],completed_at=utc_now());update()
    except BaseException as error:
        state.update(status='failed',error_type=type(error).__name__,error=str(error));update();raise


if __name__=='__main__':main()

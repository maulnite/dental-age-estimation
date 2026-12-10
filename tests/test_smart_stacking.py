import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml

import dental_age.smart_stacking as smart
from dental_age.metrics import age_bins
from dental_age.provenance import file_hash


def cohort():
    rng = np.random.default_rng(41)
    ages = np.tile([8., 12., 24., 38., 53., 68.], 10)+rng.normal(0, .3, 60)
    manifest = pd.DataFrame({"sample_id": [f"s{i}" for i in range(60)], "age_years": ages,
                            "source": ["a", "b"]*30, "age_bin": age_bins(ages),
                            "group_id": [f"g{i}" for i in range(60)], "cv_fold": np.repeat(range(5), 12)})
    bases = dict(zip(smart.MODELS_THREE, [ages+rng.normal(0, 3, 60), ages+rng.normal(0, 4, 60), ages+rng.normal(0, 5, 60)]))
    return manifest, bases


def test_features_use_only_prediction_values_and_predicted_age_boundaries():
    _, bases = cohort()
    x = smart.features(bases)
    assert x.shape == (60, 5) and smart.features(bases, True).shape == (60, 6)
    a,b = [bases[m] for m in smart.MODELS]
    assert np.array_equal(x[:, 2], .5*(a+b))
    assert np.array_equal(x[:, 4], np.abs(a-b))
    assert np.array_equal(smart.predicted_bins([-100, 9.9, 10, 18, 30, 45, 60, 200]), [0,0,1,2,3,4,5,5])


@pytest.mark.parametrize("method", smart.METHODS)
def test_held_labels_do_not_change_that_folds_fit_or_predictions(method):
    frame,bases = cohort()
    held = frame.cv_fold.to_numpy() == 2
    train = ~held
    train_bases = {m:v[train] for m,v in bases.items()}
    held_bases = {m:v[held] for m,v in bases.items()}
    changed = frame.age_years.to_numpy().copy()
    changed[held] = 150.
    a,_ = smart.fit_meta(method, train_bases, frame.age_years.to_numpy()[train])
    b,_ = smart.fit_meta(method, train_bases, changed[train])
    assert np.array_equal(smart.predict_meta(a, held_bases), smart.predict_meta(b, held_bases))
    if method == "cf_logistic_gate" and "estimator" in a:
        assert np.allclose(a["estimator"][0].mean_, smart.features(train_bases).mean(axis=0))
    if "hgb" in method:
        assert a["estimator"].random_state == 20260903
        assert a["estimator"].n_iter_ == 250 and not a["estimator"].do_early_stopping_


def test_cross_fitter_excludes_held_targets_for_all_methods_and_restores_saved_states(tmp_path, monkeypatch):
    frame,bases = cohort()
    received = []
    original = smart.fit_meta
    def checked(method, train_bases, y):
        fold = len(received)//6
        assert np.array_equal(y, frame.loc[frame.cv_fold != fold, "age_years"].to_numpy())
        received.append((fold,method))
        return original(method,train_bases,y)
    monkeypatch.setattr(smart,"fit_meta",checked)
    predictions,states,details,splits = smart.cross_fit(frame,bases)
    assert len(received) == 30 and len(states) == 30 and len(details) == 30 and len(splits) == 5
    path = tmp_path/'models.joblib'
    joblib.dump(states,path)
    for key,state in joblib.load(path).items():
        method,fold=key.split('/fold_')
        held=frame.cv_fold.to_numpy()==int(fold)
        actual=smart.predict_meta(state,{m:v[held] for m,v in bases.items()})
        assert np.array_equal(actual,predictions[method][held])


def test_age_weight_sparse_fallback_shrinks_toward_training_global_weight():
    # Predicted bins 0 and 2; true ages may belong to entirely different bins.
    first=np.r_[np.full(50,8.),np.full(10,25.)]
    second=np.r_[np.full(50,6.),np.full(10,23.)]
    y=np.r_[np.full(50,7.6),np.full(10,23.)]
    bases=dict(zip(smart.MODELS_THREE,[first,second,first]))
    state,details=smart.fit_meta('cf_ageaware_weight',bases,y)
    for row in details['bins']:
        n=row['n_meta_train']
        expected=n/(n+100.)*row['raw_weight']+100./(n+100.)*details['global_weight']
        assert np.isclose(expected,row['final_weight'])
        if n<40:
            assert row['raw_weight']==details['global_weight'] and row['search'] is None
    assert details['bins'][0]['n_meta_train']==50 and details['bins'][2]['n_meta_train']==10
    assert all(0<=w<=1 for w in state['bin_weights'])


def test_gate_exact_error_ties_choose_imagenet_and_single_class_fallback_is_explicit():
    y=np.arange(10.,20.)
    bases=dict(zip(smart.MODELS_THREE,[y+1,y-1,y+2]))
    state,details=smart.fit_meta('cf_logistic_gate',bases,y)
    assert state['constant_probability']==0 and details['single_class_fallback']
    assert np.array_equal(smart.predict_meta(state,bases),y-1)


@pytest.mark.parametrize("change", ["duplicate","group","age-bin","nan","missing-model"])
def test_cross_fitter_rejects_invalid_cohort_or_predictions(change):
    frame,bases=cohort()
    if change=='duplicate': frame.loc[1,'sample_id']=frame.loc[0,'sample_id']
    elif change=='group': frame.loc[14,'group_id']=frame.loc[0,'group_id']
    elif change=='age-bin': frame.loc[0,'age_years']=80.
    elif change=='nan': bases[smart.MODELS[0]][0]=np.nan
    else: bases.pop(smart.EFF)
    with pytest.raises(ValueError): smart.cross_fit(frame,bases)


@pytest.mark.parametrize("change", ["seed","features","parameters","primary","source"])
def test_guard_rejects_unplanned_meta_search(tmp_path,monkeypatch,change):
    spec=yaml.safe_load(Path('configs/stage08b-smart.yaml').read_text())
    for field in ['parent_three','parent_verification','historical_reference']:
        p=tmp_path/field
        p.write_text('{}')
        spec[field],spec[field+'_sha256']=str(p),file_hash(p)
    source=tmp_path/'source.py'
    source.write_text('original')
    spec['source_sha256']={str(source):file_hash(source)}
    monkeypatch.setattr(smart,'verify_three',lambda _:({'manifest_sha256':spec['manifest_sha256']},{},{}))
    if change=='seed': spec['seed']+=1
    elif change=='features': spec['features'].append('true_age')
    elif change=='parameters': spec['parameters']['cf_hgb_stacker']['max_iter']=500
    elif change=='primary': spec['primary_comparison'][0]='cf_hgb_stacker'
    else: source.write_text('changed')
    p=tmp_path/'spec.yaml'
    p.write_text(yaml.safe_dump(spec))
    with pytest.raises(ValueError): smart.verify_spec(p)

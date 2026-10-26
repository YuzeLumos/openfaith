from pathlib import Path
import copy
import json
import os
import subprocess
import sys

import numpy as np
import pytest
from scipy.special import expit

from openfaith_release import RiskEnsemble, build_features
from openfaith_release.io import load_input
from openfaith_release.metrics import metric_bundle
from openfaith_release.portable import sha256

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def real():
    return load_input(ROOT/'examples/coverage_k2_responses.npz')


@pytest.mark.parametrize('name', ['submission_k2','strict_k2'])
def test_portable_real_record_replay_matches_original_estimators(real,name):
    x=build_features(real['root_score'],real['root_decision'],real['target_response'],real['control_response'])
    model=RiskEnsemble.load(ROOT/'models'/f'{name}.json')
    q=model.predict_oof(x,real['outer_fold'])
    np.testing.assert_allclose(q,real['expected_'+name],rtol=0,atol=1e-12)
    np.testing.assert_allclose(model.predict(x),real['expected_'+name+'_ensemble'],rtol=0,atol=1e-12)


def test_feature_arithmetic_promotes_before_subtraction_and_keeps_decision_sign():
    # A float32 subtraction would lose the small difference in this pair.
    t=np.zeros((2,2,65),dtype=np.float32)
    c=np.zeros_like(t)
    t[0,:,0]=1e8
    c[0,:,0]=-1
    t[1,:,0]=3
    c[1,:,0]=1
    t[:,:,1:]=2
    c[:,:,1:]=1
    x=build_features(np.array([.8,.2]),np.array([1,0]),t,c)
    assert x[0,1]==-100000001
    assert x[1,1]==2
    assert x[0,2]==-1 and x[1,2]==1
    np.testing.assert_array_equal(x[:,1:3],x[:,3:5])


@pytest.mark.parametrize('bad',[1.5,-1,np.nan])
def test_invalid_root_scores_fail(bad):
    with pytest.raises(ValueError):
        build_features(np.array([bad]),np.array([1]),np.zeros((1,2,65)),np.zeros((1,2,65)))


def test_float_decisions_not_silently_truncated():
    with pytest.raises(ValueError):
        build_features(np.array([.2]),np.array([.5]),np.zeros((1,2,65)),np.zeros((1,2,65)))


def test_response_shape_and_nonfinite_checks():
    with pytest.raises(ValueError):
        build_features(np.array([.2]),np.array([0]),np.zeros((1,2,64)),np.zeros((1,2,64)))
    t=np.zeros((1,2,65));t[0,0,2]=np.nan
    with pytest.raises(ValueError):
        build_features(np.array([.2]),np.array([0]),t,np.zeros_like(t))


def test_model_hash_guard_and_corrupt_tree_guard(tmp_path):
    source=ROOT/'models/submission_k2.json'
    with pytest.raises(ValueError,match='SHA256'):
        RiskEnsemble.load(source,'0'*64)
    model=json.loads(source.read_text())
    model['fold_models'][0]['trees'][0]['left'][0]=0
    with pytest.raises(ValueError,match='cyclic'):
        RiskEnsemble(model)


def test_external_predictions_are_one_fixed_ensemble(real):
    model=RiskEnsemble.load(ROOT/'models/submission_k2.json')
    x=build_features(real['root_score'],real['root_decision'],real['target_response'],real['control_response'])[:20]
    np.testing.assert_array_equal(model.predict(x),model.predict_by_fold(x).mean(axis=1))
    with pytest.raises(ValueError):
        model.predict_oof(x,np.full(20,5))


def test_cli_new_directory_and_frozen_output_preservation(tmp_path):
    out=tmp_path/'outputs with spaces'
    cmd=[sys.executable,'-m','openfaith_release','replay','--model',str(ROOT/'models/submission_k2.json'),
         '--input',str(ROOT/'examples/coverage_k2_responses.npz'),'--output-dir',str(out)]
    first=subprocess.run(cmd,cwd=tmp_path,capture_output=True,text=True)
    assert first.returncode==0,first.stderr
    before=sha256(out/'report.json')
    second=subprocess.run(cmd,cwd=tmp_path,capture_output=True,text=True)
    assert second.returncode!=0 and 'existing outputs are preserved' in second.stderr
    assert sha256(out/'report.json')==before
    report=json.loads((out/'report.json').read_text())
    assert report['rows']==3080 and report['max_abs_reference_error']<=1e-12


def test_inference_does_not_import_sklearn_or_joblib(tmp_path):
    code='''import sys
from openfaith_release import RiskEnsemble
from openfaith_release.io import load_input
from openfaith_release import build_features
d=load_input(sys.argv[2]);m=RiskEnsemble.load(sys.argv[1])
x=build_features(d['root_score'],d['root_decision'],d['target_response'],d['control_response'])
assert len(m.predict(x))==8
assert not any(n=='sklearn' or n.startswith('sklearn.') or n=='joblib' for n in sys.modules)
'''
    p=subprocess.run([sys.executable,'-c',code,str(ROOT/'models/submission_k2.json'),str(ROOT/'examples/small_responses.npz')],cwd=tmp_path,capture_output=True,text=True)
    assert p.returncode==0,p.stderr


def test_tie_aware_metrics_match_sklearn():
    from sklearn.metrics import roc_auc_score,average_precision_score
    y=np.array([0,1,0,1,1,0,0,1]);q=np.array([.1,.8,.2,.8,.5,.2,.1,.5])
    result=metric_bundle(y,q)
    assert result['fail_auroc']==pytest.approx(roc_auc_score(y,q),abs=1e-15)
    assert result['fail_auprc']==pytest.approx(average_precision_score(y,q),abs=1e-15)


@pytest.mark.parametrize('kind',['gbdt','hgb','extra_trees'])
def test_export_new_fitted_model_preserves_threshold_and_probability_semantics(kind):
    from sklearn.ensemble import GradientBoostingClassifier,HistGradientBoostingClassifier,ExtraTreesClassifier
    from openfaith_release.export import export_ensemble
    rng=np.random.default_rng(123)
    x=rng.normal(size=(250,3));y=(x[:,0]+.3*x[:,1]>0).astype(int)
    model={'gbdt':GradientBoostingClassifier(n_estimators=12,max_depth=2,random_state=1),
           'hgb':HistGradientBoostingClassifier(max_iter=12,max_leaf_nodes=5,min_samples_leaf=5,random_state=1),
           'extra_trees':ExtraTreesClassifier(n_estimators=12,max_depth=4,random_state=1,n_jobs=1)}[kind]
    model.fit(x,y)
    rows=[{'fold':f,'model':model,'use_platt':False,'calibrator':{'alpha':0.,'beta':1.,'split_role':'none'}} for f in range(5)]
    portable=RiskEnsemble(export_ensemble(rows,'unit-test-new-fit'))
    check=rng.normal(size=(400,3))
    np.testing.assert_allclose(portable.predict_by_fold(check)[:,0],model.predict_proba(check)[:,1],rtol=0,atol=1e-12)


def test_risk_fitting_rejects_cross_fold_source_identity():
    from openfaith_release.fit import fit_risk
    n=20
    data={'failure_target':np.tile([0,1],10),'source_id':np.array(['same']*n),
          'outer_fold':np.repeat(np.arange(5),4),'features_by_fold':np.zeros((5,n,5))}
    with pytest.raises(ValueError,match='source cannot span folds'):
        fit_risk(data)


def test_current_training_entry_fits_a_registered_synthetic_panel():
    from openfaith_release.fit import fit_risk
    rng=np.random.default_rng(51)
    n=120
    folds=np.repeat(np.arange(5),24)
    source=np.array([f's{f}_{j//6}' for f in range(5) for j in range(24)])
    y=np.tile(np.arange(24)%2,5)
    x=np.column_stack([y+rng.normal(size=n)*.5,rng.normal(size=(n,4))])
    model,q,audits=fit_risk({'failure_target':y,'source_id':source,'outer_fold':folds,
                           'features_by_fold':np.stack([x.copy() for _ in range(5)])},'all_e_gbdt_d2')
    assert len(audits)==5 and all(a['source_overlap']==0 for a in audits)
    np.testing.assert_allclose(RiskEnsemble(model).predict_oof(x,folds),q,rtol=0,atol=1e-12)


@pytest.mark.parametrize('label',[0,1])
def test_prediction_with_one_outcome_class_still_publishes(tmp_path,label):
    data=load_input(ROOT/'examples/small_responses.npz')
    data['failure_target']=np.full(8,label,dtype=np.int64)
    path=tmp_path/'input.npz';np.savez_compressed(path,**data)
    out=tmp_path/'single-class'
    cmd=[sys.executable,'-m','openfaith_release','predict','--model',str(ROOT/'models/submission_k2.json'),
         '--input',str(path),'--output-dir',str(out)]
    result=subprocess.run(cmd,capture_output=True,text=True,cwd=tmp_path)
    assert result.returncode==0,result.stderr
    report=json.loads((out/'report.json').read_text())
    assert report['metrics']['fail_auroc'] is None
    assert report['metrics']['risk_at_80']==label
    assert (out/'predictions.npz').is_file()


def test_fractional_outcome_labels_are_rejected_before_output(tmp_path):
    data=load_input(ROOT/'examples/small_responses.npz')
    data['failure_target']=np.tile([.5,1.5],4)
    path=tmp_path/'input.npz';np.savez_compressed(path,**data)
    out=tmp_path/'invalid'
    result=subprocess.run([sys.executable,'-m','openfaith_release','predict','--model',str(ROOT/'models/submission_k2.json'),
                           '--input',str(path),'--output-dir',str(out)],capture_output=True,text=True,cwd=tmp_path)
    assert result.returncode!=0 and 'binary integers' in result.stderr
    assert not out.exists()

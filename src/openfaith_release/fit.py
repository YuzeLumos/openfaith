"""Source-fold risk fitting on explicitly registered feature panels."""
from dataclasses import asdict
import numpy as np
from . import training_math as t
from .export import export_ensemble

def fit_risk(data, candidate_name=None, seed=t.SEED):
    labels=np.asarray(data['failure_target'])
    source=np.asarray(data['source_id'])
    folds=np.asarray(data['outer_fold'])
    panel=np.asarray(data['features_by_fold'],dtype=np.float64)
    if labels.dtype.kind not in 'biu' or labels.ndim != 1 or not np.isin(labels,[0,1]).all():
        raise ValueError('failure_target must be binary integers')
    n=len(labels)
    if panel.ndim != 3 or panel.shape[0]!=5 or panel.shape[1]!=n or not np.isfinite(panel).all():
        raise ValueError('features_by_fold must be [5,N,F] finite outer-registration panels')
    if source.shape!=(n,) or folds.shape!=(n,) or folds.dtype.kind not in 'iu' or sorted(np.unique(folds).tolist())!=list(range(5)):
        raise ValueError('aligned source_id and five integer outer folds required')
    if any(np.unique(folds[source==s]).size!=1 for s in np.unique(source)):
        raise ValueError('one physical source cannot span folds')
    candidates=tuple(t.ALL_E_CANDIDATES)
    if candidate_name:
        candidates=tuple(c for c in candidates if c.name==candidate_name)
    if not candidates:
        raise ValueError('unknown supported portable candidate')
    models=[]
    audits=[]
    q=np.empty(n,dtype=np.float64)
    for fold in range(5):
        x=panel[fold]
        test=folds==fold
        train=~test
        t._validate_split(source,folds,train,test)
        evaluations,inner=t._evaluate_candidates(x,labels,source,folds,train,candidates,outer_fold=fold,seed=seed)
        winner=t._select(evaluations,{c.family for c in candidates})
        model=t.make_estimator(winner.candidate,seed+1_000_000+fold*10_000+winner.candidate.index)
        model.fit(x[train],labels[train])
        p=t.positive_probability(model,x[test])
        if winner.use_platt:
            p=winner.calibrator.apply(p)
        q[test]=p
        models.append({'fold':fold,'model':model,'use_platt':winner.use_platt,'calibrator':asdict(winner.calibrator)})
        audits.append({'fold':fold,'winner':winner.audit(),'inner_splits':inner,'source_overlap':0})
    portable=export_ensemble(models,'new-source-panel-fit',{'seed':int(seed),'inner_head_selection_conditional_on_outer_registration':True})
    return portable,q,audits

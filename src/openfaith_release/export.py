"""Export already-fitted supported sklearn estimators to portable JSON."""
import numpy as np


def export_ensemble(rows, protocol, metadata=None):
    models=[]
    feature_count=None
    for row in rows:
        model=row['model']
        feature_count=int(model.n_features_in_) if feature_count is None else feature_count
        if feature_count != model.n_features_in_ or list(model.classes_) != [0,1]:
            raise ValueError('binary aligned estimator required')
        kind=type(model).__name__
        if kind == 'GradientBoostingClassifier':
            estimators=[x[0] for x in model.estimators_]
        elif kind == 'HistGradientBoostingClassifier':
            if model.is_categorical_ is not None and np.any(model.is_categorical_):
                raise ValueError('categorical HGB trees are outside the numerical feature protocol')
            estimators=[x[0] for x in model._predictors]
        elif kind == 'ExtraTreesClassifier':
            estimators=model.estimators_
        else:
            raise ValueError('portable export supports numerical GBDT, HGB and ExtraTrees; got '+kind)
        trees=[]
        for estimator in estimators:
            if kind == 'HistGradientBoostingClassifier':
                n=estimator.nodes
                left=np.where(n['is_leaf'],-1,n['left'].astype(np.int64))
                right=np.where(n['is_leaf'],-1,n['right'].astype(np.int64))
                trees.append({'left':left.tolist(),'right':right.tolist(),
                              'feature':n['feature_idx'].astype(np.int64).tolist(),
                              'threshold':n['num_threshold'].tolist(),'value':n['value'].tolist()})
                continue
            t=estimator.tree_
            if kind == 'GradientBoostingClassifier':
                value=t.value[:,0,0]
            else:
                counts=t.value[:,0,:]
                value=counts[:,1]/counts.sum(axis=1)
            trees.append({'left':t.children_left.tolist(),'right':t.children_right.tolist(),
                          'feature':t.feature.tolist(),'threshold':t.threshold.tolist(),'value':value.tolist()})
        kind_map={'GradientBoostingClassifier':'gradient_boosting',
                  'HistGradientBoostingClassifier':'hist_gradient_boosting',
                  'ExtraTreesClassifier':'extra_trees'}
        item={'fold':int(row['fold']),'kind':kind_map[kind],'trees':trees,
              'use_platt':bool(row['use_platt']),'calibrator':dict(row['calibrator'])}
        if kind == 'GradientBoostingClassifier':
            item['learning_rate']=float(model.learning_rate)
            item['initial_logit']=float(model._raw_predict_init(np.zeros((1,feature_count),dtype=np.float32))[0,0])
        elif kind == 'HistGradientBoostingClassifier':
            item['learning_rate']=1.0
            item['initial_logit']=float(model._baseline_prediction[0,0])
        models.append(item)
    return {'schema':'openfaith-portable-trees-v1','feature_count':feature_count,'protocol':protocol,
            'fold_models':models,'metadata':metadata or {}}

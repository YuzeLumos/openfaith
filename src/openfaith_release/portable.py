"""Version-independent JSON tree ensembles for the released risk heads.

The exporter preserves thresholds, leaf values, accumulation order, initial
logits and monotone calibrators. Both GBDT and ExtraTrees cast their input
to float32, matching the fitted sklearn estimators. No pickle is loaded.
"""
from pathlib import Path
import json
import hashlib
import numpy as np
from scipy.special import expit

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def _validate_tree(t, feature_count):
    keys = ('left','right','feature','threshold','value')
    if set(t) != set(keys):
        raise ValueError('invalid portable tree schema')
    n = len(t['left'])
    if n == 0 or any(len(t[k]) != n for k in keys):
        raise ValueError('invalid tree lengths')
    # An acyclic tree rooted at zero, with each node reached exactly once.
    visited, pending = set(), [0]
    while pending:
        node = pending.pop()
        if node < 0 or node >= n or node in visited:
            raise ValueError('invalid or cyclic tree')
        visited.add(node)
        left, right = t['left'][node], t['right'][node]
        if left == -1 and right == -1:
            continue
        if left < 0 or right < 0 or not 0 <= t['feature'][node] < feature_count:
            raise ValueError('invalid tree branch')
        pending.extend([left,right])
    if len(visited) != n or not np.isfinite(t['threshold']).all() or not np.isfinite(t['value']).all():
        raise ValueError('unreachable or nonfinite tree node')

def _tree_values(tree, x):
    left = np.asarray(tree['left'], dtype=np.int64)
    right = np.asarray(tree['right'], dtype=np.int64)
    feature = np.asarray(tree['feature'], dtype=np.int64)
    threshold = np.asarray(tree['threshold'], dtype=np.float64)
    values = np.asarray(tree['value'], dtype=np.float64)
    node = np.zeros(len(x), dtype=np.int64)
    active = np.flatnonzero(left[node] != -1)
    while len(active):
        old = node[active]
        go_left = x[active,feature[old]] <= threshold[old]
        node[active] = np.where(go_left,left[old],right[old])
        active = active[left[node[active]] != -1]
    return values[node]

class RiskEnsemble:
    def __init__(self, value):
        if value.get('schema') != 'openfaith-portable-trees-v1':
            raise ValueError('unknown model schema')
        self.value = value
        self.feature_count = int(value['feature_count'])
        self.protocol = str(value['protocol'])
        self.models = value['fold_models']
        if len(self.models) != 5 or [x['fold'] for x in self.models] != list(range(5)):
            raise ValueError('five ordered fold models required')
        for m in self.models:
            if m['kind'] not in ('gradient_boosting','hist_gradient_boosting','extra_trees') or not m['trees']:
                raise ValueError('unsupported model kind')
            for tree in m['trees']:
                _validate_tree(tree,self.feature_count)
            cal = m['calibrator']
            if not np.isfinite([cal['alpha'],cal['beta']]).all() or cal['beta'] < 0:
                raise ValueError('invalid monotone calibrator')

    @classmethod
    def load(cls, path, expected_sha256=None):
        p = Path(path)
        if expected_sha256 is not None and sha256(p) != expected_sha256:
            raise ValueError('model SHA256 mismatch')
        return cls(json.loads(p.read_text(encoding='utf-8')))

    def _predict_one(self, m, features):
        x = np.asarray(features, dtype=np.float64 if m['kind']=='hist_gradient_boosting' else np.float32)
        if x.ndim != 2 or x.shape[1] != self.feature_count or not np.isfinite(x).all():
            raise ValueError('invalid risk feature matrix')
        if m['kind'] in ('gradient_boosting','hist_gradient_boosting'):
            raw = np.full(len(x),m['initial_logit'],dtype=np.float64)
            for tree in m['trees']:
                raw += m['learning_rate'] * _tree_values(tree,x)
            q = expit(raw)
        else:
            q = np.zeros(len(x),dtype=np.float64)
            for tree in m['trees']:
                q += _tree_values(tree,x)
            q /= len(m['trees'])
        q = np.clip(q,0,1)
        if m['use_platt']:
            p = np.clip(q,1e-6,1-1e-6)
            cal = m['calibrator']
            q = expit(cal['alpha'] + cal['beta']*(np.log(p)-np.log1p(-p)))
        return q

    def predict_by_fold(self, features):
        return np.column_stack([self._predict_one(m,features) for m in self.models])

    def predict(self, features):
        """Fixed arithmetic-mean deployment function for new examples."""
        return self.predict_by_fold(features).mean(axis=1)

    def predict_oof(self, features, folds):
        """Evaluate registered internal records using their held-out fold."""
        f = np.asarray(folds)
        if f.dtype.kind not in 'iu' or f.shape != (len(features),) or not np.isin(f,range(5)).all():
            raise ValueError('outer_fold must be integer [N] in 0..4')
        q = np.empty(len(features),dtype=np.float64)
        for i,m in enumerate(self.models):
            mask = f == i
            if mask.any():
                q[mask] = self._predict_one(m,np.asarray(features)[mask])
        return q

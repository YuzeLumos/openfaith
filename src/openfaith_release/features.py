"""Current-decision features for an arbitrary batch of detector responses."""
import numpy as np
from .canonical import canonicalize_e0_response, raw_confidence_risk

def build_features(root_score, root_decision, target_response, control_response):
    """Return [logit(raw-risk), pair0 margin/mean, pair1 margin/mean, ...].

    Responses have shape [N,K,65]: one rule-score margin followed by an
    8x8 spatial-logit map, for each declared observation view. These are
    detector readouts after the matched target/control intervention.
    Supplying arbitrary image pixels in place of responses is invalid.
    """
    score = np.asarray(root_score, dtype=np.float64)
    decision = np.asarray(root_decision)
    if decision.dtype.kind not in 'biu' or decision.shape != score.shape:
        raise ValueError('root_decision must be a binary integer vector')
    t, c = np.asarray(target_response), np.asarray(control_response)
    if t.shape != c.shape or t.ndim != 3 or t.shape[0] != len(score) or t.shape[2] != 65 or t.shape[1] < 1:
        raise ValueError('target/control must share nonempty [N,K,65] shape')
    if len(score) == 0:
        raise ValueError('empty response batch')
    raw = raw_confidence_risk(score, decision)
    p = np.clip(raw, 1e-6, 1-1e-6)
    columns = [np.log(p)-np.log1p(-p)]
    for k in range(t.shape[1]):
        pair = canonicalize_e0_response(t[:,k], c[:,k], decision)[:,:2]
        columns.extend([pair[:,0], pair[:,1]])
    return np.column_stack(columns)

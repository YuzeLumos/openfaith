"""Pure, reusable current-decision canonicalization for an E response pair."""

from __future__ import annotations

import numpy as np


CANONICAL_FEATURE_NAMES = (
    "current_decision_margin_damage",
    "current_decision_spatial_mean_damage",
    "spatial_rms",
    "relative_boundary_movement",
    "relative_flip",
)


def canonicalize_e0_response(
    target_response: np.ndarray,
    control_response: np.ndarray,
    root_decision: np.ndarray,
) -> np.ndarray:
    """Return the frozen five-coordinate E representation.

    The function consumes no label, failure flag, source, fold, or environment
    identifier. Response coordinate 0 is the rule-score margin; coordinates
    1:65 are the registered 8x8 spatial logits.
    """
    target = np.asarray(target_response, dtype=np.float64)
    control = np.asarray(control_response, dtype=np.float64)
    decision = np.asarray(root_decision, dtype=np.int64)
    if target.shape != control.shape or target.ndim != 2 or target.shape[1] != 65:
        raise ValueError("target/control responses must share shape [N,65]")
    if decision.shape != (target.shape[0],) or not np.isin(decision, (0, 1)).all():
        raise ValueError("root decision must be binary [N]")
    if not np.isfinite(target).all() or not np.isfinite(control).all():
        raise ValueError("responses must be finite")
    delta = target - control
    sign = 2.0 * decision.astype(np.float64) - 1.0
    target_flip = ((target[:, 0] >= 0.0).astype(np.int64) != decision).astype(np.float64)
    control_flip = ((control[:, 0] >= 0.0).astype(np.int64) != decision).astype(np.float64)
    result = np.column_stack((
        -sign * delta[:, 0],
        -sign * delta[:, 1:].mean(axis=1),
        np.sqrt(np.square(delta[:, 1:]).mean(axis=1)),
        np.abs(control[:, 0]) - np.abs(target[:, 0]),
        target_flip - control_flip,
    ))
    if result.shape != (target.shape[0], 5) or not np.isfinite(result).all():
        raise ValueError("canonical E response is invalid")
    return result


def raw_confidence_risk(root_score: np.ndarray, root_decision: np.ndarray) -> np.ndarray:
    score = np.asarray(root_score, dtype=np.float64)
    decision = np.asarray(root_decision, dtype=np.int64)
    if score.ndim != 1 or decision.shape != score.shape or not np.isfinite(score).all():
        raise ValueError("score/decision must be finite aligned vectors")
    if np.any(score < 0.0) or np.any(score > 1.0) or not np.isin(decision, (0, 1)).all():
        raise ValueError("invalid score or decision")
    return np.where(decision == 1, 1.0 - score, score)

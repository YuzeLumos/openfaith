"""Frozen tie-aware metrics; numerical definitions are unchanged."""
from __future__ import annotations
import numpy as np
class ExperimentContractError(ValueError):
    pass


def _groups(sorted_scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    change = np.r_[True, sorted_scores[1:] != sorted_scores[:-1]]
    starts = np.flatnonzero(change)
    stops = np.r_[starts[1:], len(sorted_scores)]
    return starts, stops

def metric_bundle(labels: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    """Compute all registered metrics from one ascending stable ordering.

    AUROC and AP use exact tie groups. AURC and Risk@80 report their expected
    value under a uniform ordering/selection inside an exact risk tie.
    """
    target = np.asarray(labels, dtype=np.int64)
    risk = np.asarray(probability, dtype=np.float64)
    if target.ndim != 1 or risk.shape != target.shape or len(target) == 0:
        raise ExperimentContractError("metrics require aligned nonempty vectors")
    if not np.isin(target, (0, 1)).all() or np.unique(target).size != 2:
        raise ExperimentContractError("metrics require both binary classes")
    if not np.isfinite(risk).all() or np.any((risk < 0.0) | (risk > 1.0)):
        raise ExperimentContractError("risk must be a finite probability")

    order = np.argsort(risk, kind="stable")
    sorted_risk = risk[order]
    sorted_target = target[order].astype(np.float64)
    starts, stops = _groups(sorted_risk)
    group_positive = np.add.reduceat(sorted_target, starts)
    sizes = stops - starts
    group_negative = sizes - group_positive
    total_positive = float(target.sum())
    total_negative = float(len(target) - target.sum())

    negatives_before = np.r_[0.0, np.cumsum(group_negative)[:-1]]
    auc_numerator = float(
        np.sum(group_positive * (negatives_before + 0.5 * group_negative))
    )
    auroc = auc_numerator / (total_positive * total_negative)

    descending_positive = group_positive[::-1]
    descending_sizes = sizes[::-1]
    cumulative_positive = np.cumsum(descending_positive)
    cumulative_rows = np.cumsum(descending_sizes)
    precision = cumulative_positive / cumulative_rows
    auprc = float(np.sum((descending_positive / total_positive) * precision))

    positive_before = np.r_[0.0, np.cumsum(group_positive)[:-1]]
    group_id = np.cumsum(np.r_[True, sorted_risk[1:] != sorted_risk[:-1]]) - 1
    offset = np.arange(len(target), dtype=np.float64) - starts[group_id] + 1.0
    expected_cumulative = (
        positive_before[group_id]
        + offset * group_positive[group_id] / sizes[group_id]
    )
    aurc = float(
        np.mean(expected_cumulative / np.arange(1, len(target) + 1, dtype=np.float64))
    )

    retained = max(1, int(np.floor(0.8 * len(target) + 1.0e-12)))
    containing_group = int(np.searchsorted(stops, retained, side="left"))
    selected_before = int(starts[containing_group])
    take_from_group = retained - selected_before
    expected_errors = positive_before[containing_group] + (
        take_from_group
        * group_positive[containing_group]
        / sizes[containing_group]
    )
    risk_at_80 = float(expected_errors / retained)

    clipped = np.clip(risk, 1.0e-7, 1.0 - 1.0e-7)
    brier = float(np.mean(np.square(risk - target)))
    nll = float(
        -np.mean(target * np.log(clipped) + (1 - target) * np.log1p(-clipped))
    )
    return {
        "fail_auroc": float(auroc),
        "fail_auprc": auprc,
        "brier": brier,
        "log_loss_nats": nll,
        "tie_aware_aurc": aurc,
        "risk_at_80": risk_at_80,
    }

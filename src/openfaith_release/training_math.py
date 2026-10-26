"""Numerical definitions extracted unchanged from the frozen directional experiment.

Installation-specific bank loaders and fixed 70-source paths are intentionally
outside this reusable mathematical module. See provenance/SOURCE_BINDINGS.json.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
SEED = 27_072_026


class ExperimentContractError(RuntimeError):
    pass

def clipped_logit(probability: np.ndarray) -> np.ndarray:
    value = np.clip(np.asarray(probability, dtype=np.float64), 1.0e-6, 1.0 - 1.0e-6)
    return np.log(value) - np.log1p(-value)

@dataclass(frozen=True)
class Candidate:
    index: int
    name: str
    family: str
    kind: str
    parameters: Mapping[str, Any]

    def audit(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "family": self.family,
            "kind": self.kind,
            "parameters": dict(self.parameters),
            "class_weight": None,
            "sample_weight_used": False,
        }

ROOT_CANDIDATES = (
    Candidate(0, "root_lr_c003", "root_lr", "lr", {"C": 0.03}),
    Candidate(1, "root_lr_c010", "root_lr", "lr", {"C": 0.10}),
    Candidate(2, "root_lr_c030", "root_lr", "lr", {"C": 0.30}),
    Candidate(
        3,
        "root_hgb7",
        "root_hgb",
        "hgb",
        {
            "learning_rate": 0.045,
            "max_iter": 150,
            "max_leaf_nodes": 7,
            "min_samples_leaf": 35,
            "l2_regularization": 4.0,
        },
    ),
    Candidate(
        4,
        "root_hgb15",
        "root_hgb",
        "hgb",
        {
            "learning_rate": 0.035,
            "max_iter": 190,
            "max_leaf_nodes": 15,
            "min_samples_leaf": 45,
            "l2_regularization": 7.0,
        },
    ),
)

ALL_E_CANDIDATES = (
    Candidate(
        0,
        "all_e_gbdt_d1",
        "all_e_gbdt",
        "gbdt",
        {
            "learning_rate": 0.04,
            "n_estimators": 120,
            "max_depth": 1,
            "min_samples_leaf": 20,
        },
    ),
    Candidate(
        1,
        "all_e_gbdt_d2",
        "all_e_gbdt",
        "gbdt",
        {
            "learning_rate": 0.03,
            "n_estimators": 160,
            "max_depth": 2,
            "min_samples_leaf": 30,
        },
    ),
    Candidate(
        2,
        "all_e_hgb7",
        "all_e_hgb",
        "hgb",
        {
            "learning_rate": 0.045,
            "max_iter": 150,
            "max_leaf_nodes": 7,
            "min_samples_leaf": 35,
            "l2_regularization": 4.0,
        },
    ),
    Candidate(
        3,
        "all_e_hgb15",
        "all_e_hgb",
        "hgb",
        {
            "learning_rate": 0.035,
            "max_iter": 190,
            "max_leaf_nodes": 15,
            "min_samples_leaf": 45,
            "l2_regularization": 7.0,
        },
    ),
    Candidate(
        4,
        "all_e_et_mf070",
        "all_e_extra_trees",
        "extra_trees",
        {"n_estimators": 256, "max_features": 0.7, "min_samples_leaf": 8},
    ),
    Candidate(
        5,
        "all_e_et_mf100",
        "all_e_extra_trees",
        "extra_trees",
        {"n_estimators": 256, "max_features": 1.0, "min_samples_leaf": 16},
    ),
)

def make_estimator(candidate: Candidate, seed: int) -> Any:
    parameters = dict(candidate.parameters)
    if candidate.kind == "lr":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        C=float(parameters["C"]),
                        class_weight=None,
                        max_iter=4000,
                        solver="lbfgs",
                        random_state=int(seed),
                    ),
                ),
            ]
        )
    if candidate.kind == "hgb":
        return HistGradientBoostingClassifier(
            **parameters,
            early_stopping=False,
            random_state=int(seed),
            class_weight=None,
        )
    if candidate.kind == "gbdt":
        return GradientBoostingClassifier(
            **parameters,
            subsample=1.0,
            random_state=int(seed),
        )
    if candidate.kind == "extra_trees":
        return ExtraTreesClassifier(
            **parameters,
            bootstrap=False,
            class_weight=None,
            n_jobs=-1,
            random_state=int(seed),
        )
    raise ExperimentContractError(f"unknown candidate kind: {candidate.kind}")

def positive_probability(model: Any, features: np.ndarray) -> np.ndarray:
    classes = np.asarray(model.classes_ if hasattr(model, "classes_") else model[-1].classes_)
    position = np.flatnonzero(classes == 1)
    if len(position) != 1:
        raise ExperimentContractError("fitted estimator lacks the positive failure class")
    probability = np.asarray(model.predict_proba(features)[:, int(position[0])], dtype=np.float64)
    if probability.shape != (len(features),) or not np.isfinite(probability).all():
        raise ExperimentContractError("estimator produced invalid probabilities")
    return np.clip(probability, 0.0, 1.0)

def binary_nll(labels: np.ndarray, probability: np.ndarray) -> float:
    target = np.asarray(labels, dtype=np.float64)
    value = np.clip(np.asarray(probability, dtype=np.float64), 1.0e-7, 1.0 - 1.0e-7)
    return float(-np.mean(target * np.log(value) + (1.0 - target) * np.log1p(-value)))

@dataclass(frozen=True)
class MonotonePlatt:
    alpha: float
    beta: float
    split_role: str = "inner_oof"

    @classmethod
    def fit(cls, probability: np.ndarray, labels: np.ndarray) -> "MonotonePlatt":
        value = np.asarray(probability, dtype=np.float64)
        target = np.asarray(labels, dtype=np.int64)
        if value.ndim != 1 or target.shape != value.shape or np.unique(target).size != 2:
            raise ExperimentContractError("Platt calibration requires aligned binary inner-OOF data")
        x = clipped_logit(value)

        def objective(parameters: np.ndarray) -> float:
            alpha, raw_beta = parameters
            beta = np.logaddexp(0.0, raw_beta)
            logits = alpha + beta * x
            return float(np.mean(np.logaddexp(0.0, logits) - target * logits))

        prevalence = float(np.clip(target.mean(), 1.0e-5, 1.0 - 1.0e-5))
        start = np.asarray([math.log(prevalence) - math.log1p(-prevalence), 0.0])
        fitted = minimize(
            objective,
            start,
            method="L-BFGS-B",
            options={"maxiter": 500, "ftol": 1.0e-12, "gtol": 1.0e-8},
        )
        if not fitted.success or not np.isfinite(fitted.fun):
            raise ExperimentContractError("inner-OOF monotone Platt calibration failed")
        return cls(float(fitted.x[0]), float(np.logaddexp(0.0, fitted.x[1])))

    def apply(self, probability: np.ndarray) -> np.ndarray:
        return expit(self.alpha + self.beta * clipped_logit(probability))

    def audit(self) -> dict[str, Any]:
        return {"alpha": self.alpha, "beta_nonnegative": self.beta, "split_role": self.split_role}

@dataclass(frozen=True)
class CandidateEvaluation:
    candidate: Candidate
    inner_oof_raw_nll: float
    inner_oof_platt_nll: float
    selected_nll: float
    use_platt: bool
    calibrator: MonotonePlatt

    def audit(self) -> dict[str, Any]:
        return {
            **self.candidate.audit(),
            "inner_oof_raw_nll": self.inner_oof_raw_nll,
            "inner_oof_platt_nll": self.inner_oof_platt_nll,
            "selected_nll": self.selected_nll,
            "selected_calibration": "inner_oof_monotone_platt" if self.use_platt else "none",
            "platt_fit": self.calibrator.audit(),
        }

def _validate_split(
    source_id: np.ndarray,
    fold_id: np.ndarray,
    train: np.ndarray,
    validation: np.ndarray,
) -> None:
    if np.any(train & validation) or not train.any() or not validation.any():
        raise ExperimentContractError("invalid train/validation masks")
    overlap = set(source_id[train].tolist()) & set(source_id[validation].tolist())
    if overlap:
        raise ExperimentContractError(f"source leakage: {sorted(overlap)[:3]}")
    for source in np.unique(source_id):
        if np.unique(fold_id[source_id == source]).size != 1:
            raise ExperimentContractError("a source spans registered folds")

def _inner_oof(
    features: np.ndarray,
    labels: np.ndarray,
    source_id: np.ndarray,
    fold_id: np.ndarray,
    outer_train: np.ndarray,
    candidate: Candidate,
    *,
    outer_fold: int,
    seed: int,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    prediction = np.full(len(labels), np.nan, dtype=np.float64)
    inner_audit = []
    inner_folds = sorted(np.unique(fold_id[outer_train]).astype(int).tolist())
    if len(inner_folds) != 4:
        raise ExperimentContractError("each outer training set must expose four registered inner folds")
    for inner_fold in inner_folds:
        validation = outer_train & (fold_id == inner_fold)
        train = outer_train & ~validation
        _validate_split(source_id, fold_id, train, validation)
        if np.unique(labels[train]).size != 2 or np.unique(labels[validation]).size != 2:
            raise ExperimentContractError("inner split lacks a failure class")
        model_seed = int(seed + outer_fold * 100_000 + candidate.index * 1_000 + inner_fold)
        model = make_estimator(candidate, model_seed)
        model.fit(features[train], labels[train])
        prediction[validation] = positive_probability(model, features[validation])
        inner_audit.append(
            {
                "inner_fold": inner_fold,
                "train_rows": int(train.sum()),
                "validation_rows": int(validation.sum()),
                "train_sources": int(np.unique(source_id[train]).size),
                "validation_sources": int(np.unique(source_id[validation]).size),
                "source_overlap": 0,
                "seed": model_seed,
            }
        )
    if not np.isfinite(prediction[outer_train]).all() or np.isfinite(prediction[~outer_train]).any():
        raise ExperimentContractError("inner OOF prediction coverage is invalid")
    return prediction[outer_train], inner_audit

def _evaluate_candidates(
    features: np.ndarray,
    labels: np.ndarray,
    source_id: np.ndarray,
    fold_id: np.ndarray,
    outer_train: np.ndarray,
    candidates: Sequence[Candidate],
    *,
    outer_fold: int,
    seed: int,
) -> tuple[dict[str, CandidateEvaluation], list[dict[str, Any]]]:
    evaluations = {}
    common_inner_audit: list[dict[str, Any]] | None = None
    for candidate in candidates:
        inner_probability, inner_audit = _inner_oof(
            features,
            labels,
            source_id,
            fold_id,
            outer_train,
            candidate,
            outer_fold=outer_fold,
            seed=seed,
        )
        if common_inner_audit is None:
            common_inner_audit = [
                {key: value for key, value in row.items() if key != "seed"} for row in inner_audit
            ]
        calibrator = MonotonePlatt.fit(inner_probability, labels[outer_train])
        calibrated = calibrator.apply(inner_probability)
        raw_nll = binary_nll(labels[outer_train], inner_probability)
        platt_nll = binary_nll(labels[outer_train], calibrated)
        use_platt = bool(platt_nll + 1.0e-12 < raw_nll)
        evaluations[candidate.name] = CandidateEvaluation(
            candidate=candidate,
            inner_oof_raw_nll=raw_nll,
            inner_oof_platt_nll=platt_nll,
            selected_nll=platt_nll if use_platt else raw_nll,
            use_platt=use_platt,
            calibrator=calibrator,
        )
    return evaluations, common_inner_audit or []

def _select(evaluations: Mapping[str, CandidateEvaluation], families: Iterable[str]) -> CandidateEvaluation:
    allowed = set(families)
    eligible = [value for value in evaluations.values() if value.candidate.family in allowed]
    if not eligible:
        raise ExperimentContractError(f"no candidate for families {sorted(allowed)}")
    return min(eligible, key=lambda value: (value.selected_nll, value.candidate.index))

def nested_model_predictions(
    features: np.ndarray,
    labels: np.ndarray,
    source_id: np.ndarray,
    fold_id: np.ndarray,
    candidates: Sequence[Candidate],
    output_groups: Mapping[str, Sequence[str]],
    *,
    seed: int = SEED,
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    value = np.asarray(features, dtype=np.float64)
    target = np.asarray(labels, dtype=np.int64)
    source = np.asarray(source_id)
    folds = np.asarray(fold_id, dtype=np.int64)
    if value.ndim != 2 or len(value) != len(target) or not np.isfinite(value).all():
        raise ExperimentContractError("invalid model feature matrix")
    if sorted(np.unique(folds).tolist()) != [0, 1, 2, 3, 4]:
        raise ExperimentContractError("registered five-fold split required")
    predictions = {name: np.full(len(target), np.nan, dtype=np.float64) for name in output_groups}
    fold_audit = []
    for outer_fold in range(5):
        test = folds == outer_fold
        train = ~test
        _validate_split(source, folds, train, test)
        evaluations, inner_audit = _evaluate_candidates(
            value,
            target,
            source,
            folds,
            train,
            candidates,
            outer_fold=outer_fold,
            seed=seed,
        )
        winners = {}
        fitted_cache: dict[str, np.ndarray] = {}
        for output_name, families in output_groups.items():
            winner = _select(evaluations, families)
            cache_key = winner.candidate.name
            if cache_key not in fitted_cache:
                final_seed = int(seed + 1_000_000 + outer_fold * 10_000 + winner.candidate.index)
                model = make_estimator(winner.candidate, final_seed)
                model.fit(value[train], target[train])
                probability = positive_probability(model, value[test])
                if winner.use_platt:
                    probability = winner.calibrator.apply(probability)
                fitted_cache[cache_key] = probability
            predictions[output_name][test] = fitted_cache[cache_key]
            winners[output_name] = {
                "candidate": winner.candidate.name,
                "family": winner.candidate.family,
                "selected_inner_oof_nll": winner.selected_nll,
                "calibration": "inner_oof_monotone_platt" if winner.use_platt else "none",
            }
        fold_audit.append(
            {
                "outer_fold": outer_fold,
                "train_rows": int(train.sum()),
                "test_rows": int(test.sum()),
                "train_sources": int(np.unique(source[train]).size),
                "test_sources": int(np.unique(source[test]).size),
                "source_overlap": 0,
                "inner_splits": inner_audit,
                "candidate_table": [
                    evaluations[candidate.name].audit() for candidate in candidates
                ],
                "winners": winners,
            }
        )
    if any(not np.isfinite(value).all() for value in predictions.values()):
        raise ExperimentContractError("outer OOF predictions are incomplete")
    return predictions, fold_audit

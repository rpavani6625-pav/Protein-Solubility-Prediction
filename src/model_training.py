"""SVM model selection, feature scaling pipeline, calibration, and persistence."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.kernel_approximation import Nystroem
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

from src.config import (
    FEATURE_CONFIG_PATH,
    MODEL_ARTIFACT_PATH,
    RANDOM_STATE,
    ensure_directories,
)
from src.evaluation import compute_classification_metrics, save_evaluation_artifacts
from src.feature_extraction import FeatureExtractionConfig


@dataclass
class CandidateResult:
    """Validation metrics for a candidate SVM hyperparameter configuration."""

    name: str
    params: dict[str, Any]
    val_accuracy: float
    val_f1: float
    val_roc_auc: float | None


def _build_svm_pipeline(candidate: dict[str, Any], random_state: int = RANDOM_STATE) -> Pipeline:
    """Build a scikit-learn Pipeline with StandardScaler and an SVM classifier."""
    kind = candidate["kind"]
    c_val = candidate["C"]
    class_weight = candidate["class_weight"]

    if kind == "linear_svc":
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "svm",
                    LinearSVC(
                        C=c_val,
                        class_weight=class_weight,
                        dual="auto",
                        max_iter=5000,
                        random_state=random_state,
                    ),
                ),
            ]
        )

    if kind == "nystroem_rbf_svm":
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "rbf_map",
                    Nystroem(
                        kernel="rbf",
                        gamma=candidate.get("gamma", "scale"),
                        n_components=int(candidate.get("n_components", 600)),
                        random_state=random_state,
                    ),
                ),
                (
                    "svm",
                    LinearSVC(
                        C=c_val,
                        class_weight=class_weight,
                        dual="auto",
                        max_iter=5000,
                        random_state=random_state,
                    ),
                ),
            ]
        )

    if kind == "rbf_svc":
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "svm",
                    SVC(
                        C=c_val,
                        kernel="rbf",
                        gamma=candidate.get("gamma", "scale"),
                        class_weight=class_weight,
                        random_state=random_state,
                    ),
                ),
            ]
        )

    raise ValueError(f"Unknown SVM candidate kind: '{kind}'")


def _get_candidate_grid(n_train_samples: int, n_features: int) -> list[dict[str, Any]]:
    """Return candidate SVM configurations scaled appropriately to dataset size."""
    candidates: list[dict[str, Any]] = []

    for c_val in (0.01, 0.1, 1.0, 5.0):
        for cw in (None, "balanced"):
            candidates.append(
                {
                    "name": f"LinearSVC(C={c_val}, class_weight={cw})",
                    "kind": "linear_svc",
                    "C": c_val,
                    "class_weight": cw,
                }
            )

    # For large datasets (>10k), Nystroem RBF approximation + LinearSVC captures
    # non-linear boundaries in O(N * m^2) time; for smaller dev sets, exact RBF SVC is fast.
    if n_train_samples <= 10000:
        for c_val in (0.5, 1.0, 5.0):
            for cw in (None, "balanced"):
                candidates.append(
                    {
                        "name": f"SVC_RBF(C={c_val}, class_weight={cw})",
                        "kind": "rbf_svc",
                        "C": c_val,
                        "gamma": "scale",
                        "class_weight": cw,
                    }
                )
    else:
        n_comp = min(600, n_train_samples)
        gamma_val = 1.0 / max(n_features, 1)
        for c_val in (0.1, 1.0, 5.0):
            for cw in (None, "balanced"):
                candidates.append(
                    {
                        "name": f"NystroemRBF_LinearSVC(C={c_val}, n_comp={n_comp}, class_weight={cw})",
                        "kind": "nystroem_rbf_svm",
                        "C": c_val,
                        "gamma": gamma_val,
                        "n_components": n_comp,
                        "class_weight": cw,
                    }
                )

    return candidates


def train_and_evaluate_svm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_valid: np.ndarray,
    y_valid: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_config: FeatureExtractionConfig,
    dataset_summary: dict[str, Any] | None = None,
    model_path: Path = MODEL_ARTIFACT_PATH,
    feature_config_path: Path = FEATURE_CONFIG_PATH,
    cv_folds: int = 5,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Select best SVM on validation set, calibrate via Platt scaling, and evaluate on test set.

    Strictly keeps test set untouched until final evaluation of the selected calibrated model.
    """
    ensure_directories()

    candidates = _get_candidate_grid(len(X_train), X_train.shape[1])
    search_results: list[CandidateResult] = []
    best_candidate: dict[str, Any] | None = None
    best_score: tuple[float, float] = (-1.0, -1.0)

    for candidate in candidates:
        pipe = _build_svm_pipeline(candidate, random_state=random_state)
        pipe.fit(X_train, y_train)
        val_pred = pipe.predict(X_valid)
        val_scores = pipe.decision_function(X_valid)

        val_acc = float(np.mean(val_pred == y_valid))
        val_f1 = float(f1_score(y_valid, val_pred, zero_division=0))
        try:
            val_auc = float(roc_auc_score(y_valid, val_scores))
        except ValueError:
            val_auc = 0.0

        search_results.append(
            CandidateResult(
                name=candidate["name"],
                params={k: v for k, v in candidate.items() if k != "name"},
                val_accuracy=round(val_acc, 4),
                val_f1=round(val_f1, 4),
                val_roc_auc=round(val_auc, 4),
            )
        )

        # Primary selection criterion: validation F1-score, tie-broken by validation ROC-AUC
        score_tuple = (val_f1, val_auc)
        if score_tuple > best_score:
            best_score = score_tuple
            best_candidate = candidate

    assert best_candidate is not None

    # Calibrate the selected SVM pipeline using 5-fold stratified Platt scaling (sigmoid)
    # on the training split so probabilities are properly calibrated without validation/test leakage.
    effective_cv = min(cv_folds, int(np.bincount(y_train).min()))
    effective_cv = max(effective_cv, 2)

    base_pipeline = _build_svm_pipeline(best_candidate, random_state=random_state)
    calibrated_model = CalibratedClassifierCV(
        estimator=base_pipeline,
        method="sigmoid",
        cv=effective_cv,
    )
    calibrated_model.fit(X_train, y_train)

    # Validation metrics of calibrated model
    y_valid_pred = calibrated_model.predict(X_valid)
    y_valid_prob = calibrated_model.predict_proba(X_valid)[:, 1]
    validation_metrics = compute_classification_metrics(y_valid, y_valid_pred, y_valid_prob)

    # Final untouched test set evaluation
    y_test_pred = calibrated_model.predict(X_test)
    y_test_prob = calibrated_model.predict_proba(X_test)[:, 1]
    test_metrics = compute_classification_metrics(y_test, y_test_pred, y_test_prob)

    # Persist trained calibrated SVM model and feature configuration
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(calibrated_model, model_path)

    feature_config_dict = feature_config.to_dict()
    with open(feature_config_path, "w", encoding="utf-8") as f:
        json.dump(feature_config_dict, f, indent=2)

    evaluation_payload: dict[str, Any] = {
        "selected_model_description": best_candidate["name"],
        "selected_model_params": {k: v for k, v in best_candidate.items() if k != "name"},
        "calibration_method": f"Platt scaling (CalibratedClassifierCV sigmoid, cv={effective_cv})",
        "feature_config": feature_config_dict,
        "validation_search_results": [
            {
                "name": r.name,
                "val_accuracy": r.val_accuracy,
                "val_f1": r.val_f1,
                "val_roc_auc": r.val_roc_auc,
            }
            for r in sorted(search_results, key=lambda x: (x.val_f1, x.val_roc_auc or 0.0), reverse=True)
        ],
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
    }

    saved_artifacts = save_evaluation_artifacts(
        evaluation_payload=evaluation_payload,
        y_test=y_test,
        y_test_pred=y_test_pred,
        y_test_prob=y_test_prob,
        dataset_summary=dataset_summary,
    )

    return {
        "evaluation": evaluation_payload,
        "model_path": str(model_path),
        "feature_config_path": str(feature_config_path),
        "artifacts": {k: str(v) for k, v in saved_artifacts.items()},
    }

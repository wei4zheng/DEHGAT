from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


def build_sklearn_baseline(name: str, seed: int):
    """Return compact tabular baselines with class weighting enabled."""
    normalized = name.lower()
    if normalized == "logistic_regression":
        return LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )
    if normalized == "random_forest":
        return RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
            min_samples_leaf=2,
        )
    if normalized == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="aucpr",
            random_state=seed,
            n_jobs=-1,
        )
    if normalized == "lightgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=500,
            num_leaves=31,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
            verbosity=-1,
        )
    raise ValueError(f"Unknown baseline: {name}")


def positive_probability(model, x: np.ndarray) -> np.ndarray:
    probability = model.predict_proba(x)
    if probability.ndim != 2 or probability.shape[1] != 2:
        raise ValueError("Binary classifier must return two probability columns")
    return probability[:, 1]

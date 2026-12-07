"""PERMA well-being prediction model."""
from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import RANDOM_STATE, PERMA_ACTIVITY_FEATURES, EMOTIONS
from perma.features import PermaFeatureBuilder, FEATURE_COLUMNS, TARGET_COLUMNS

TARGETS = TARGET_COLUMNS
EMOTION_FEATURES = [f"{e}_pct" for e in EMOTIONS]
ACTIVITY_FEATURES = PERMA_ACTIVITY_FEATURES
HISTORY_FEATURES = [
    "has_previous_day", "previous_p", "previous_e", "previous_r",
    "previous_m", "previous_a", "previous_life_satisfaction",
]
FEATURES = FEATURE_COLUMNS

DAY_MAP = {d: i for i, d in enumerate([
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
])}


class PermaModel:
    def __init__(self, models, kind: str = "lightgbm"):
        self.models = models
        self.kind = kind

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.kind == "ridge":
            return self.models.predict(X)
        return np.column_stack([self.models[t].predict(X) for t in TARGETS])


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    return PermaFeatureBuilder.transform(df)


def make_model() -> LGBMRegressor:
    return LGBMRegressor(
        n_estimators=180, learning_rate=0.06, num_leaves=31,
        max_depth=8, subsample=0.85, colsample_bytree=0.9,
        random_state=RANDOM_STATE, n_jobs=-1, verbosity=-1,
    )


def train(df: pd.DataFrame, kind: str = "lightgbm") -> PermaModel:
    PermaFeatureBuilder.validate_frame(df, require_targets=True)
    x = prepare(df)
    if kind == "ridge":
        model = Pipeline([("scale", StandardScaler()), ("model", Ridge(alpha=10.0))])
        model.fit(x, df[TARGETS].astype(float))
        return PermaModel(model, kind="ridge")
    if kind != "lightgbm":
        raise ValueError(f"Unknown PERMA model kind: {kind}")
    models = {}
    for target in TARGETS:
        m = make_model()
        m.fit(x, df[target].astype(float))
        models[target] = m
    return PermaModel(models, kind="lightgbm")


def predict(model: PermaModel, row: dict) -> dict[str, float]:
    x = prepare(pd.DataFrame([row]))
    pred = model.predict(x)[0]
    return {t: float(np.clip(v, 1, 6)) for t, v in zip(TARGETS, pred)}


def save(model: PermaModel, path: Path, metadata: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES, "targets": TARGETS, "metadata": metadata or {}}, path)


def load(path: Path) -> PermaModel:
    bundle = joblib.load(path)
    saved = bundle.get("features", [])
    if saved != FEATURES:
        raise ValueError(
            f"PERMA feature schema mismatch.\n  Saved: {saved}\n  Expected: {FEATURES}\n"
            "Retrain: python -m perma.train_perma"
        )
    return bundle["model"]

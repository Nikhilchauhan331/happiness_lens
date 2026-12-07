"""Activity prediction model — training, saving, loading, inference."""
from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from config import RANDOM_STATE
from activity.features import ActivityFeatureBuilder, CATEGORICAL, NUMERIC, FEATURE_COLUMNS, TARGET

ACTIVITY_TARGET = TARGET
FEATURES = FEATURE_COLUMNS


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    return ActivityFeatureBuilder.transform(df)


def make_pipeline(class_weight=None) -> Pipeline:
    prep = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL),
        ("num", "passthrough", NUMERIC),
    ])
    clf = LGBMClassifier(
        n_estimators=180, learning_rate=0.08, num_leaves=31,
        max_depth=8, subsample=0.85, colsample_bytree=0.9,
        random_state=RANDOM_STATE, n_jobs=-1, verbosity=-1, class_weight=class_weight,
    )
    return Pipeline([("prep", prep), ("model", clf)])


def train(df: pd.DataFrame, class_weight=None) -> Pipeline:
    ActivityFeatureBuilder.validate_frame(df, require_target=True)
    x = _clean(df)
    y = df[ACTIVITY_TARGET].astype(str)
    model = make_pipeline(class_weight=class_weight)
    model.fit(x, y)
    return model


def save(model: Pipeline, path: Path, metadata: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES, "metadata": metadata or {}}, path)


def load(path: Path) -> Pipeline:
    bundle = joblib.load(path)
    saved = bundle.get("features", [])
    if saved != FEATURES:
        raise ValueError(
            f"Feature schema mismatch.\n  Saved: {saved}\n  Expected: {FEATURES}\n"
            "Retrain: python -m activity.train_activity"
        )
    return bundle["model"]


def predict(model: Pipeline, row: dict, top_k: int = 5) -> list[tuple[str, float]]:
    x = _clean(pd.DataFrame([row]))
    probs = model.predict_proba(x)[0]
    classes = model.named_steps["model"].classes_
    order = probs.argsort()[::-1][:top_k]
    return [(str(classes[i]), float(probs[i])) for i in order]

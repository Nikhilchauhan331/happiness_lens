"""User personalization with safe model comparison."""
from __future__ import annotations

import json, sys, shutil
from datetime import datetime
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, accuracy_score

from config import USER_MODELS_DIR
from activity.model import (
    train as train_activity, save as save_activity,
    _clean as clean_activity, FEATURES as ACT_FEATURES, ACTIVITY_TARGET,
)
from perma.model import (
    train as train_perma, save as save_perma, load as load_perma,
    prepare as prepare_perma, TARGETS as PERMA_TARGETS,
)
from learning.data_builder import database_to_activity_rows, database_to_perma_rows


def _save_meta(path: Path, meta: dict) -> None:
    with open(path.with_suffix(".meta.json"), "w") as f:
        json.dump(meta, f, indent=2, default=str)


def _promote(path: Path, save_fn, candidate, meta: dict) -> None:
    """Retain the last known-good bundle before replacing a personal model."""
    if path.exists():
        shutil.copy2(path, path.with_suffix(".previous.joblib"))
        old_meta = path.with_suffix(".meta.json")
        if old_meta.exists():
            shutil.copy2(old_meta, path.with_suffix(".previous.meta.json"))
    save_fn(candidate, path, meta)
    _save_meta(path, meta)


def _chrono_split(df: pd.DataFrame, frac: float = 0.8):
    n = max(1, min(int(len(df) * frac), len(df) - 1))
    return df.iloc[:n].copy(), df.iloc[n:].copy()


def personalize_user(user_id: str, min_perma: int = 20, min_activity: int = 50) -> dict:
    out = USER_MODELS_DIR / user_id
    out.mkdir(parents=True, exist_ok=True)
    result: dict = {"user_id": user_id, "perma_trained": False, "activity_trained": False}

    # --- PERMA ---
    perma_df = database_to_perma_rows(user_id)
    perma_path = out / "perma_personal.joblib"
    if len(perma_df) >= min_perma and perma_df[PERMA_TARGETS].stack().std() >= 0.15:
        tr, te = _chrono_split(perma_df)
        candidate = train_perma(tr)
        X_te = prepare_perma(te)
        y_te = te[PERMA_TARGETS].astype(float).to_numpy()
        cand_mae = float(mean_absolute_error(y_te, candidate.predict(X_te)))
        promote = True
        if perma_path.exists():
            try:
                old = load_perma(perma_path)
                old_mae = float(mean_absolute_error(y_te, old.predict(X_te)))
                if cand_mae >= old_mae:
                    promote = False
                    result.update(perma_reason="candidate not better", candidate_mae=cand_mae, current_mae=old_mae)
            except Exception:
                pass
        if promote:
            _promote(perma_path, save_perma, candidate, {"model_name": "perma-personal", "model_version": "perma-personal-v2",
                     "source_data": "verified_user_data", "user_id": user_id, "trained_at": datetime.now().isoformat(),
                     "rows": len(perma_df), "validation_metrics": {"mae": cand_mae}, "feature_schema": PERMA_TARGETS})
            result.update(perma_trained=True, perma_rows=len(perma_df), perma_mae=cand_mae)

    # --- Activity ---
    act_df = database_to_activity_rows(user_id)
    act_path = out / "activity_personal.joblib"
    if len(act_df) >= min_activity and act_df[ACTIVITY_TARGET].nunique() >= 2:
        tr, te = _chrono_split(act_df)
        candidate = train_activity(tr)
        x_te = clean_activity(te)
        y_te = te[ACTIVITY_TARGET].astype(str)
        cand_acc = float(accuracy_score(y_te, candidate.predict(x_te)))
        promote = True
        if act_path.exists():
            try:
                from activity.model import load as load_act
                old = load_act(act_path)
                old_acc = float(accuracy_score(y_te, old.predict(x_te)))
                if cand_acc <= old_acc:
                    promote = False
                    result.update(activity_reason="candidate not better")
            except Exception:
                pass
        if promote:
            _promote(act_path, save_activity, candidate, {"model_name": "activity-personal", "model_version": "activity-personal-v2",
                     "source_data": "verified_user_data", "user_id": user_id, "trained_at": datetime.now().isoformat(),
                     "rows": len(act_df), "validation_metrics": {"accuracy": cand_acc}, "feature_schema": ACT_FEATURES})
            result.update(activity_trained=True, activity_rows=len(act_df), activity_acc=cand_acc)

    return result


def choose_perma_model(user_id: str, common_path: Path) -> Path:
    personal = USER_MODELS_DIR / user_id / "perma_personal.joblib"
    return personal if personal.exists() else common_path


def choose_activity_model(user_id: str, common_path: Path) -> Path:
    personal = USER_MODELS_DIR / user_id / "activity_personal.joblib"
    return personal if personal.exists() else common_path

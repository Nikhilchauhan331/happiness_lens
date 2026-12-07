"""Train the base model that estimates self-reported mood change after an activity."""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from activity.train_activity import split_by_user

DATA = ROOT / "data" / "training" / "activity_outcome_training.csv"
OUT = ROOT / "models" / "common" / "activity_outcome_common.joblib"
FEATURES = ["activity_category", "duration_minutes", "mood_before", "start_hour"]

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    df = pd.read_csv(args.data)
    required = {"user_id", "mood_after", "mood_change", "start_time", *FEATURES[:-1]}
    if len(df) < 50 or not required.issubset(df.columns):
        raise ValueError("Need at least 50 activity outcome rows and all outcome input columns.")
    for column in ("mood_before", "mood_after", "mood_change", "duration_minutes"):
        df[column] = pd.to_numeric(df[column], errors="coerce")
    for column in ("mood_before", "mood_after"):
        if not df[column].between(1, 6).all():
            raise ValueError(f"{column} must contain observed ratings from 1 to 6.")
    if not np.allclose(df["mood_change"], df["mood_after"] - df["mood_before"], atol=1e-6, rtol=0):
        raise ValueError("mood_change must equal mood_after minus mood_before.")
    if df[["user_id", "activity_category", "start_time"]].isna().any().any():
        raise ValueError("Every outcome row needs a participant ID, category, and start time.")
    if not df["duration_minutes"].between(0, 1440).all():
        raise ValueError("Activity durations must be between 0 and 1440 minutes.")
    start_times = df["start_time"].str.strip()
    if not start_times.str.fullmatch(r"(?:[01]?\d|2[0-3]):[0-5]\d(?::[0-5]\d)?").all():
        raise ValueError("Start times must be 24-hour clock times.")
    df["start_hour"] = start_times.str.split(":").str[0].astype(int)
    train, validation, test = split_by_user(df)
    fit_rows = pd.concat([train, validation], ignore_index=True)
    if len(fit_rows) < 2 or len(test) < 2:
        raise ValueError("Need enough participants for separate fitting and test sets.")
    prep = ColumnTransformer([
        ("activity", OneHotEncoder(handle_unknown="ignore"), ["activity_category"]),
        ("numeric", StandardScaler(), ["duration_minutes", "mood_before", "start_hour"]),
    ])
    model = Pipeline([("prep", prep), ("ridge", Ridge(alpha=8.0))])
    model.fit(fit_rows[FEATURES], fit_rows["mood_change"])
    actual = test["mood_change"].to_numpy()
    predicted = model.predict(test[FEATURES])
    baseline = np.full(len(test), fit_rows["mood_change"].mean())
    sources = sorted(df["data_source"].dropna().astype(str).unique()) if "data_source" in df else []
    info = {
        "features": FEATURES,
        "source": sources or ["unspecified"],
        "rows": len(fit_rows),
        "test_rows": len(test),
        "test_metrics": {
            "mae": float(mean_absolute_error(actual, predicted)),
            "r2": float(r2_score(actual, predicted)),
            "within_half_point": float((np.abs(actual - predicted) <= 0.5).mean()),
            "mean_baseline_mae": float(mean_absolute_error(actual, baseline)),
            "mean_baseline_within_half_point": float((np.abs(actual - baseline) <= 0.5).mean()),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, **info}, args.out)
    args.out.with_suffix(".metrics.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Trained {args.out} on {len(fit_rows):,} rows. Test metrics {info['test_metrics']}")

if __name__ == "__main__":
    main()

"""Centralized, leakage-safe PERMA feature schema and preprocessing."""
from __future__ import annotations

import pandas as pd
from config import PERMA_ACTIVITY_FEATURES, EMOTIONS

TARGET_COLUMNS = ["p_score", "e_score", "r_score", "m_score", "a_score"]
EMOTION_COLUMNS = [f"{e}_pct" for e in EMOTIONS]
HISTORY_COLUMNS = ["has_previous_day", "previous_p", "previous_e", "previous_r",
                   "previous_m", "previous_a", "previous_life_satisfaction"]
FEATURE_COLUMNS = PERMA_ACTIVITY_FEATURES + EMOTION_COLUMNS + HISTORY_COLUMNS + ["day_of_week_num"]
DAY_MAP = {d: i for i, d in enumerate(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])}
DEFAULTS = {**{c: 0.0 for c in PERMA_ACTIVITY_FEATURES + EMOTION_COLUMNS},
            "has_previous_day": 0.0,
            **{c: 3.5 for c in HISTORY_COLUMNS if c != "has_previous_day"}, "day_of_week_num": -1.0}


class PermaFeatureBuilder:
    @staticmethod
    def validate_frame(frame: pd.DataFrame, require_targets: bool = False) -> None:
        # day_of_week is converted to a numeric feature, so either representation is valid.
        missing = [c for c in PERMA_ACTIVITY_FEATURES + EMOTION_COLUMNS + HISTORY_COLUMNS
                   if c not in frame.columns]
        if missing:
            raise ValueError(f"PERMA data is missing required columns: {missing}")
        if "day_of_week" not in frame and "day_of_week_num" not in frame:
            raise ValueError("PERMA data needs day_of_week or day_of_week_num")
        if require_targets:
            missing_targets = [c for c in TARGET_COLUMNS if c not in frame]
            if missing_targets:
                raise ValueError(f"PERMA data is missing target columns: {missing_targets}")
            for col in TARGET_COLUMNS:
                values = pd.to_numeric(frame[col], errors="coerce")
                if values.isna().any() or not values.between(1, 6).all():
                    raise ValueError(f"PERMA target {col} must contain values from 1 to 6")
        emotion = frame[EMOTION_COLUMNS].apply(pd.to_numeric, errors="coerce").fillna(0)
        if (emotion < 0).any().any() or (emotion > 1.001).any().any():
            raise ValueError("Emotion probabilities must be between 0 and 1")

    @staticmethod
    def transform(frame: pd.DataFrame) -> pd.DataFrame:
        PermaFeatureBuilder.validate_frame(frame)
        x = frame.copy()
        if "day_of_week_num" not in x:
            x["day_of_week_num"] = x["day_of_week"].map(DAY_MAP).fillna(-1)
        for col in FEATURE_COLUMNS:
            if col not in x:
                x[col] = DEFAULTS[col]
            x[col] = pd.to_numeric(x[col], errors="coerce").fillna(DEFAULTS[col])
        # Individual emotion probability input may be absent only as all-zero; do not normalize
        # arbitrary classifier output because the detector already normalizes it.
        return x[FEATURE_COLUMNS]

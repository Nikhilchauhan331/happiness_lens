"""Single source of truth for Activity-model features.

Features are deliberately computed from events *before* the event to predict.
The target label is never returned as a feature.
"""
from __future__ import annotations

from typing import Iterable, Mapping
import pandas as pd

CATEGORICAL = ["day_of_week", "previous_activity", "previous_2_activity"]
NUMERIC = ["hour", "previous_activity_streak", "recent_study_minutes",
           "recent_exercise_minutes", "recent_social_minutes", "recent_music_minutes"]
FEATURE_COLUMNS = CATEGORICAL + NUMERIC
TARGET = "actual_activity"


class ActivityFeatureBuilder:
    """Build identical feature frames for bootstrap training and live inference."""

    @staticmethod
    def validate_frame(frame: pd.DataFrame, require_target: bool = False) -> None:
        needed = FEATURE_COLUMNS + ([TARGET] if require_target else [])
        missing = [c for c in needed if c not in frame.columns]
        if missing:
            raise ValueError(f"Activity data is missing required columns: {missing}")
        if require_target and frame[TARGET].isna().any():
            raise ValueError("Activity training data has empty activity labels")
        if "hour" in frame and not pd.to_numeric(frame["hour"], errors="coerce").dropna().between(0, 23).all():
            raise ValueError("Activity hour must be between 0 and 23")

    @staticmethod
    def transform(frame: pd.DataFrame) -> pd.DataFrame:
        ActivityFeatureBuilder.validate_frame(frame)
        x = frame[FEATURE_COLUMNS].copy()
        for col in CATEGORICAL:
            x[col] = x[col].fillna("unknown").astype(str)
        for col in NUMERIC:
            x[col] = pd.to_numeric(x[col], errors="coerce").fillna(0.0)
        x["hour"] = x["hour"].clip(0, 23)
        return x

    @staticmethod
    def from_history(now: pd.Timestamp, events: Iterable[Mapping]) -> dict:
        """Return context available immediately before ``now``.

        Each event needs activity, activity_date, start_time and duration_minutes.
        Events at/after ``now`` are excluded defensively.
        """
        prior = []
        for event in events:
            try:
                when = pd.Timestamp(f"{event['activity_date']} {event['start_time']}")
                if when < now:
                    prior.append((when, event))
            except (KeyError, TypeError, ValueError):
                continue
        prior.sort(key=lambda item: item[0])
        labels = [str(e.get("activity", "unknown")) for _, e in prior]
        previous = labels[-1] if labels else "none"
        previous2 = labels[-2] if len(labels) > 1 else "none"
        streak = 0
        for label in reversed(labels):
            if label != previous:
                break
            streak += 1
        recent = prior[-30:]

        def mean_duration(activity: str) -> float:
            values = [float(e.get("duration_minutes", 0) or 0) for _, e in recent
                      if str(e.get("activity")) == activity]
            return float(sum(values[-10:]) / len(values[-10:])) if values else 0.0

        return {
            "day_of_week": now.day_name(), "hour": int(now.hour),
            "previous_activity": previous, "previous_2_activity": previous2,
            "previous_activity_streak": max(streak - 1, 0),
            "recent_study_minutes": mean_duration("studying"),
            "recent_exercise_minutes": mean_duration("exercise"),
            "recent_social_minutes": mean_duration("friends"),
            "recent_music_minutes": mean_duration("music"),
        }

"""Build ML-ready DataFrames from database records."""
from __future__ import annotations

import json
import pandas as pd

from config import ACTIVITY_TO_FEATURE, EMOTIONS, canonical_activity
from database.database import get_user_activities, get_user_checkins
from activity.features import ActivityFeatureBuilder


def database_to_perma_rows(user_id: str) -> pd.DataFrame:
    rows: list[dict] = []
    checkins = [dict(r) for r in get_user_checkins(user_id)]
    checkins.sort(key=lambda r: r["checkin_date"])
    previous = {k: 3.5 for k in ["p", "e", "r", "m", "a", "life_satisfaction"]}
    previous_date = None
    activities = [dict(r) for r in get_user_activities(user_id)]

    for row in checkins:
        if row["q2_positive_emotion"] is None:
            continue
        day_acts = [a for a in activities if a["activity_date"] == row["checkin_date"]]
        activity_totals: dict[str, float] = {}
        for a in day_acts:
            category = canonical_activity(a["activity"])
            if category:
                activity_totals[category] = (
                    activity_totals.get(category, 0.0) + float(a["duration_minutes"])
                )
        try:
            emotion = json.loads(row["emotion_json"] or "{}")
        except (json.JSONDecodeError, TypeError):
            emotion = {}

        data: dict = {
            "user_id": user_id,
            "date": row["checkin_date"],
            "day_of_week": pd.Timestamp(row["checkin_date"]).day_name(),
            "has_previous_day": int(previous_date is not None and
                                    (pd.Timestamp(row["checkin_date"]) - pd.Timestamp(previous_date)).days == 1),
            "previous_p": previous["p"],
            "previous_e": previous["e"],
            "previous_r": previous["r"],
            "previous_m": previous["m"],
            "previous_a": previous["a"],
            "previous_life_satisfaction": previous["life_satisfaction"],
            "p_score": row["q2_positive_emotion"],
            "e_score": row["q4_engagement"],
            "r_score": row["q3_relationships"],
            "m_score": row["q6_meaning"],
            "a_score": row["q5_accomplishment"],
        }
        # Use centralized mapping: activity name -> feature column name
        for act_name, feat_col in ACTIVITY_TO_FEATURE.items():
            data[feat_col] = activity_totals.get(act_name, 0.0)
        for e in EMOTIONS:
            data[f"{e}_pct"] = float(emotion.get(e, 0.0) or 0.0)

        rows.append(data)
        previous = {
            "p": float(row["q2_positive_emotion"]),
            "e": float(row["q4_engagement"]),
            "r": float(row["q3_relationships"]),
            "m": float(row["q6_meaning"]),
            "a": float(row["q5_accomplishment"]),
            "life_satisfaction": float(row["q1_life_satisfaction"] or 3.5),
        }
        previous_date = row["checkin_date"]

    return pd.DataFrame(rows)


def database_to_activity_rows(user_id: str) -> pd.DataFrame:
    activities = [dict(r) for r in get_user_activities(user_id) if r["confirmed"]]
    activities.sort(key=lambda r: (r["activity_date"], r["start_time"], r["id"]))
    rows: list[dict] = []
    for idx, a in enumerate(activities):
        ts = pd.Timestamp(f"{a['activity_date']} {a['start_time']}")
        context = ActivityFeatureBuilder.from_history(ts, activities[:idx])
        rows.append({"user_id": user_id, "date": a["activity_date"], "event_index": idx,
                     **context, "actual_activity": a["activity"]})

    return pd.DataFrame(rows)


def database_to_activity_outcome_rows(user_id: str) -> pd.DataFrame:
    """One completed activity per row for future outcome-model training."""
    rows = []
    for activity in get_user_activities(user_id):
        item = dict(activity)
        if item["mood_before"] is None or item["mood_after"] is None:
            continue
        rows.append({
            "user_id": user_id, "activity_date": item["activity_date"],
            "start_time": item["start_time"], "activity": item["activity"],
            "activity_category": canonical_activity(item["activity"]) or "other",
            "duration_minutes": float(item["duration_minutes"]),
            "mood_before": float(item["mood_before"]),
            "mood_after": float(item["mood_after"]),
            "mood_change": float(item["mood_after"]) - float(item["mood_before"]),
            "enjoyment_rating": item["enjoyment_rating"],
            "helpfulness_rating": item["helpfulness_rating"],
        })
    return pd.DataFrame(rows)

"""Non-clinical activity planning prompts using the PERMA prediction model.

This module never uses a same-day PERMA questionnaire answer as a feature for
that day's estimate. A current mood report changes only the supportive wording
and safety guidance; candidate ranking uses prior history and activity context.
"""
from __future__ import annotations

import json
from datetime import date
from typing import Mapping

from config import ACTIVITY_CATEGORIES, ACTIVITY_TO_FEATURE, EMOTIONS, canonical_activity
from perma.model import predict


# These are brief, optional actions—not treatment plans.  They make a model
# result usable at check-in time instead of showing a bare activity label.
ACTIVITY_PROMPTS = {
    "studying": "Choose one small task and work on it without interruption.",
    "classes": "Review the next class task or prepare one question to ask.",
    "exercise": "Try gentle movement: a short walk, stretch, or easy workout.",
    "friends": "Send a low-pressure message to someone you trust.",
    "family": "Have a brief check-in or share a small moment with family.",
    "music": "Listen to one intentional, comforting or energising song.",
    "gaming": "Use a planned, time-limited game break and check in afterward.",
    "work": "Pick one manageable work task and define a stopping point.",
    "hobby": "Spend a few minutes on a hobby with no performance goal.",
    "outdoor": "Step outside for daylight, fresh air, or a short walk.",
    "travel": "Plan a small change of scene, even a nearby walk or errand.",
    "rest": "Take a deliberate screen-free rest, drink water, or slow down.",
}

SUPPORTIVE_ACTIVITIES = {"exercise", "friends", "family", "music", "hobby", "outdoor", "rest"}


def facial_signal(probabilities: Mapping | None) -> dict:
    """Describe a facial-expression signal conservatively, without diagnosis."""
    probabilities = probabilities or {}
    values = {emotion: float(probabilities.get(emotion, 0.0) or 0.0) for emotion in EMOTIONS}
    if not values or sum(values.values()) <= 0:
        return {"available": False, "supportive": False, "label": "No facial-expression signal available."}
    strongest = max(values, key=values.get)
    supportive = strongest in {"sad", "scared", "angry"} and values[strongest] >= 0.30
    return {
        "available": True,
        "supportive": supportive,
        "label": ("Your expression may reflect a difficult moment. Choose a gentle option if it fits."
                  if supportive else "Facial expression is only one optional signal; use what feels helpful."),
        "dominant_emotion": strongest,
        "confidence": values[strongest],
    }


def _row_for_day(checkins: list[Mapping], activities: list[Mapping], day: str) -> dict:
    previous = sorted((c for c in checkins if str(c.get("checkin_date")) < day),
                      key=lambda c: str(c["checkin_date"]))
    row = {feature: 0.0 for feature in ACTIVITY_TO_FEATURE.values()}
    row.update({f"{emotion}_pct": 0.0 for emotion in EMOTIONS})
    row.update({"day_of_week": date.fromisoformat(day).strftime("%A"), "has_previous_day": 0,
                "previous_p": 3.5, "previous_e": 3.5, "previous_r": 3.5,
                "previous_m": 3.5, "previous_a": 3.5, "previous_life_satisfaction": 3.5})
    if previous:
        last = previous[-1]
        row.update({"has_previous_day": int((date.fromisoformat(day) - date.fromisoformat(str(last["checkin_date"]))).days == 1),
                    "previous_p": float(last.get("q2_positive_emotion") or 3.5),
                    "previous_e": float(last.get("q4_engagement") or 3.5),
                    "previous_r": float(last.get("q3_relationships") or 3.5),
                    "previous_m": float(last.get("q6_meaning") or 3.5),
                    "previous_a": float(last.get("q5_accomplishment") or 3.5),
                    "previous_life_satisfaction": float(last.get("q1_life_satisfaction") or 3.5)})
        try:
            emotion = json.loads(last.get("emotion_json") or "{}")
            row.update({f"{key}_pct": float(emotion.get(key, 0.0) or 0.0) for key in EMOTIONS})
        except (TypeError, ValueError, json.JSONDecodeError):
            pass
    for activity in activities:
        if str(activity.get("activity_date")) == day:
            feature = ACTIVITY_TO_FEATURE.get(canonical_activity(activity.get("activity")))
            if feature:
                row[feature] += float(activity.get("duration_minutes", 0) or 0)
    return row


def wellbeing_activity_suggestions(model, checkins: list[Mapping], activities: list[Mapping],
                                   day: str, minutes: float = 30.0, top_k: int = 3,
                                   emotion_probabilities: Mapping | None = None,
                                   phase: str = "day") -> dict:
    """Rank optional activities from prior history and an optional current signal.

    ``emotion_probabilities`` comes from a check-in *before* the suggested
    activity. It is not a diagnosis and is never inferred from PERMA answers.
    """
    base = _row_for_day(checkins, activities, day)
    signal = facial_signal(emotion_probabilities)
    if signal["available"]:
        # The current expression precedes the plan, so it is valid context for
        # this forward-looking estimate.  This mirrors the training schema.
        base.update({f"{emotion}_pct": float((emotion_probabilities or {}).get(emotion, 0.0) or 0.0)
                     for emotion in EMOTIONS})
    baseline = predict(model, base)
    scored = []
    for activity in ACTIVITY_CATEGORIES:
        feature = ACTIVITY_TO_FEATURE[activity]
        candidate = dict(base)
        candidate[feature] += minutes
        estimate = predict(model, candidate)
        # A transparent well-being index; displayed as a model estimate only.
        value = sum(estimate[key] for key in ("p_score", "e_score", "r_score", "m_score", "a_score")) / 5
        scored.append({"activity": activity, "estimated_perma": estimate, "estimated_index": value,
                       "change_from_no_added_activity": value - sum(baseline.values()) / 5,
                       "prompt": ACTIVITY_PROMPTS[activity], "minutes": minutes})
    scored.sort(key=lambda item: item["estimated_index"], reverse=True)
    # When a difficult facial signal is present, gentle and connection-focused
    # choices are safer defaults than a high-scoring but demanding activity.
    if signal["supportive"]:
        supportive = [item for item in scored if item["activity"] in SUPPORTIVE_ACTIVITIES]
        selected = supportive[:top_k] or scored[:top_k]
    else:
        selected = scored[:top_k]
    return {"base_features": base, "baseline": baseline, "suggestions": selected,
            "facial_signal": signal, "phase": phase}


def low_mood_signal(checkins: list[Mapping], day: str) -> bool:
    """Read same-day self-report only to select supportive wording, not features."""
    current = [c for c in checkins if str(c.get("checkin_date")) == day]
    if not current:
        return False
    latest = current[-1]
    mood = latest.get("self_reported_mood")
    positive = latest.get("q2_positive_emotion")
    return (mood is not None and float(mood) <= 2.5) or (positive is not None and float(positive) <= 2.0)

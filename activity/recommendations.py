"""Cautious, user-confirmed activity suggestions from the trained classifier."""
from __future__ import annotations

from datetime import datetime
from typing import Mapping

import pandas as pd

from activity.features import ActivityFeatureBuilder
from activity.model import predict
from config import ACTIVITY_CATEGORIES


def next_activity_suggestions(model, events: list[Mapping], now: datetime | None = None, top_k: int = 3):
    """Return model probabilities and activities not yet logged today.

    These are scheduling prompts, never claims that an activity is required or
    that a user has failed to do it.
    """
    now = now or datetime.now()
    context = ActivityFeatureBuilder.from_history(pd.Timestamp(now), events)
    predictions = predict(model, context, top_k=top_k)
    today = now.date().isoformat()
    logged_today = {str(e.get("activity")) for e in events if str(e.get("activity_date")) == today}
    not_logged = [activity for activity in ACTIVITY_CATEGORIES if activity not in logged_today]
    return {"context": context, "predictions": predictions, "logged_today": logged_today,
            "not_logged_today": not_logged}

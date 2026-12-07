"""Data-driven personal insights using cautious language."""
from __future__ import annotations

import pandas as pd
from database.database import get_user_activities, get_user_checkins


def build_insights(user_id: str) -> list[str]:
    rows = [dict(r) for r in get_user_checkins(user_id)]
    acts = [dict(r) for r in get_user_activities(user_id)]
    if len(rows) < 3:
        return ["Keep recording daily check-ins — more history is needed for personal patterns."]

    check = pd.DataFrame(rows)
    check["P"] = pd.to_numeric(check["q2_positive_emotion"], errors="coerce")
    check["E"] = pd.to_numeric(check["q4_engagement"], errors="coerce")
    check["R"] = pd.to_numeric(check["q3_relationships"], errors="coerce")
    check["M"] = pd.to_numeric(check["q6_meaning"], errors="coerce")
    check["A"] = pd.to_numeric(check["q5_accomplishment"], errors="coerce")
    act = pd.DataFrame(acts)
    insights: list[str] = []

    if not act.empty:
        comparisons = [
            ("exercise", "P", "Positive Emotion"),
            ("friends", "R", "Relationships"),
            ("studying", "A", "Accomplishment"),
            ("hobby", "M", "Meaning"),
            ("music", "M", "Meaning"),
        ]
        for activity, dim, label in comparisons:
            dates = set(act.loc[act.activity == activity, "activity_date"])
            if dates:
                a = check.loc[check.checkin_date.isin(dates), dim].mean()
                b = check.loc[~check.checkin_date.isin(dates), dim].mean()
                if pd.notna(a) and pd.notna(b) and abs(a - b) >= 0.3:
                    direction = "higher" if a > b else "lower"
                    insights.append(
                        f"In your recorded data, your {label} score was {direction} "
                        f"on days when you recorded {activity} "
                        f"(avg {a:.1f} vs {b:.1f})."
                    )

    means = check[["P", "E", "R", "M", "A"]].mean().sort_values()
    if not means.empty:
        insights.append(
            f"Your lowest recent PERMA dimension is {means.index[0]} ({means.iloc[0]:.1f}/6)."
        )
        insights.append(
            f"Your strongest recent PERMA dimension is {means.index[-1]} ({means.iloc[-1]:.1f}/6)."
        )
    return insights[:6]

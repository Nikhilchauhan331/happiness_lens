"""Happiness Lens — Well-being Dashboard."""
from __future__ import annotations

import json
import pandas as pd
import plotly.express as px
import streamlit as st

from config import COMMON_MODELS_DIR, ACTIVITY_TO_FEATURE, EMOTIONS, USER_MODELS_DIR, canonical_activity
from database.database import get_user_activities, get_user_checkins
from dashboard.insights import build_insights
from learning.personalize import choose_perma_model
from perma.model import load as load_perma, predict as predict_perma

PERMA_LABELS = {
    "q2_positive_emotion": "Positive Emotion (P)",
    "q4_engagement": "Engagement (E)",
    "q3_relationships": "Relationships (R)",
    "q6_meaning": "Meaning (M)",
    "q5_accomplishment": "Accomplishment (A)",
}


def _build_today_perma_row(latest: pd.Series, activities: list[dict], df: pd.DataFrame) -> dict:
    """Build PERMA inference row using today's data."""
    # Initialize all activity features to 0 using the correct feature names
    row: dict = {feat: 0.0 for feat in ACTIVITY_TO_FEATURE.values()}

    # Emotion features
    for e in EMOTIONS:
        row[f"{e}_pct"] = 0.0

    # History defaults
    row.update({
        "has_previous_day": 0,
        "previous_p": 3.5, "previous_e": 3.5, "previous_r": 3.5,
        "previous_m": 3.5, "previous_a": 3.5, "previous_life_satisfaction": 3.5,
        "day_of_week": pd.Timestamp(latest["checkin_date"]).day_name(),
    })

    # Previous-day PERMA
    if len(df) >= 2:
        prev = df.iloc[-2]
        row.update({
            "has_previous_day": 1,
            "previous_p": float(prev["q2_positive_emotion"]),
            "previous_e": float(prev["q4_engagement"]),
            "previous_r": float(prev["q3_relationships"]),
            "previous_m": float(prev["q6_meaning"]),
            "previous_a": float(prev["q5_accomplishment"]),
            "previous_life_satisfaction": float(prev["q1_life_satisfaction"]),
        })

    # Emotion from facial snapshot
    try:
        emotion = json.loads(latest.get("emotion_json") or "{}")
        for e in EMOTIONS:
            row[f"{e}_pct"] = float(emotion.get(e, 0.0) or 0.0)
    except (TypeError, ValueError, json.JSONDecodeError):
        pass

    # Today's activities — map activity name to correct feature column
    today = str(latest["checkin_date"])
    for act in activities:
        if str(act["activity_date"]) != today:
            continue
        feat_col = ACTIVITY_TO_FEATURE.get(canonical_activity(act["activity"]))
        if feat_col and feat_col in row:
            row[feat_col] += float(act["duration_minutes"] or 0.0)

    return row


def show_dashboard(user_id: str):
    checkins = [dict(r) for r in get_user_checkins(user_id)]
    activities = [dict(r) for r in get_user_activities(user_id)]

    st.header("Well-being Dashboard")

    if not checkins:
        st.info("No check-ins yet. Complete your first Daily Check-in.")
        return

    df = pd.DataFrame(checkins).sort_values("checkin_date").reset_index(drop=True)
    for src, lbl in PERMA_LABELS.items():
        df[lbl] = pd.to_numeric(df[src], errors="coerce")

    latest = df.iloc[-1]
    dim_names = list(PERMA_LABELS.values())

    # --- Latest PERMA self-report ---
    st.subheader("Latest self-reported PERMA")
    cols = st.columns(5)
    for col, lbl in zip(cols, dim_names):
        v = latest[lbl]
        col.metric(lbl, f"{float(v):.0f}/6" if pd.notna(v) else "—")

    # --- PERMA trend ---
    st.subheader("PERMA trend (self-reported)")
    chart = df[["checkin_date"] + dim_names].melt(
        id_vars="checkin_date", var_name="Dimension", value_name="Score")
    st.plotly_chart(px.line(chart, x="checkin_date", y="Score", color="Dimension",
                            markers=True, range_y=[1, 6]), use_container_width=True)

    # --- Activities ---
    if activities:
        adf = pd.DataFrame(activities)
        summary = adf.groupby("activity", as_index=False)["duration_minutes"].sum().sort_values("duration_minutes", ascending=False)
        st.subheader("Activity time (all history)")
        st.plotly_chart(px.bar(summary, x="activity", y="duration_minutes",
                                labels={"duration_minutes": "Minutes", "activity": "Activity"}),
                        use_container_width=True)

    # --- Emotion distribution (latest check-in) ---
    try:
        emo = json.loads(latest.get("emotion_json") or "{}")
        if emo:
            st.subheader("Latest facial-expression signal")
            st.caption("This is one signal only — it does NOT represent actual happiness.")
            emo_df = pd.DataFrame({"Emotion": list(emo.keys()), "Probability": list(emo.values())})
            st.plotly_chart(px.bar(emo_df, x="Emotion", y="Probability", range_y=[0, 1]),
                            use_container_width=True)
    except (json.JSONDecodeError, TypeError):
        pass

    # --- Insights ---
    st.subheader("Personalized insights")
    for insight in build_insights(user_id):
        st.write("•", insight)

    # --- PERMA model prediction ---
    st.subheader("PERMA model estimate")
    model_path = choose_perma_model(user_id, COMMON_MODELS_DIR / "perma_common.joblib")

    # Show model type
    if (USER_MODELS_DIR / user_id / "perma_personal.joblib").exists():
        st.caption("Using **personalized** PERMA model.")
    else:
        st.caption("Using **common** PERMA model.")

    if not model_path.exists():
        st.info("PERMA model not trained yet. Run: `python -m perma.train_perma`")
        return

    try:
        model = load_perma(model_path)
        row = _build_today_perma_row(latest, activities, df)
        prediction = predict_perma(model, row)

        st.caption("⚠️ Prediction only. Your questionnaire responses remain the ground truth.")

        # Show predicted vs self-reported side by side
        pred_cols = st.columns(5)
        target_to_q = {"p_score": "q2_positive_emotion", "e_score": "q4_engagement",
                        "r_score": "q3_relationships", "m_score": "q6_meaning",
                        "a_score": "q5_accomplishment"}
        for col, (key, q_col) in zip(pred_cols, target_to_q.items()):
            pred_val = prediction[key]
            actual_val = latest.get(q_col)
            label = key.replace("_score", "").upper()
            if pd.notna(actual_val):
                delta = pred_val - float(actual_val)
                col.metric(label, f"{pred_val:.1f}/6",
                            delta=f"{delta:+.1f} vs self-report",
                            delta_color="off")
            else:
                col.metric(label, f"{pred_val:.1f}/6")

    except Exception as exc:
        st.warning(f"PERMA prediction unavailable: {exc}")
        st.info("If feature schema changed, retrain: `python -m perma.train_perma`")

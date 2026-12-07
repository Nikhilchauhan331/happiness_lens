"""Happiness Lens — Main Streamlit application.

Start with:  streamlit run app.py
"""
from __future__ import annotations

import json
from datetime import date, datetime, time

import streamlit as st
import pandas as pd

from config import (
    ACTIVITY_CATEGORIES, ACTIVITY_LOGGING_CHOICES, ACTIVITY_TO_FEATURE, COMMON_MODELS_DIR,
    EMOTIONS, USER_MODELS_DIR,
)
from database.database import (
    init_db, save_daily_checkin, add_activity, get_user_activities, get_user_checkins,
    authenticate_user, register_user,
)

init_db()


def _maybe_retrain(user_id: str) -> None:
    """Keep UI responsive unless a verified-data retraining threshold is due."""
    from learning.auto_retrain import retrain_if_due
    result = retrain_if_due(user_id)
    if result and (result.get("perma_trained") or result.get("activity_trained")):
        st.info("Your personalized model was updated from your verified history.")
st.set_page_config(page_title="Happiness Lens", page_icon="😊", layout="wide")
st.title("😊 Happiness Lens")
st.caption("Facial-expression signal + daily activities + PERMA-based well-being tracking")

# --- Local account gate ---
if "authenticated_user" not in st.session_state:
    st.session_state.authenticated_user = None
if not st.session_state.authenticated_user:
    st.title("Happiness Lens")
    st.caption("Your private daily well-being space")
    sign_in, create = st.tabs(["Sign in", "Create account"])
    with sign_in:
        login_id = st.text_input("User ID", key="login_id")
        login_password = st.text_input("Password", type="password", key="login_password")
        if st.button("Sign in", type="primary"):
            if authenticate_user(login_id, login_password):
                st.session_state.authenticated_user = login_id.strip()
                st.rerun()
            else:
                st.error("Incorrect User ID or password.")
    with create:
        new_id = st.text_input("Choose a User ID", help="3-64 letters, numbers, hyphens, or underscores.")
        new_name = st.text_input("Display name (optional)")
        new_password = st.text_input("Choose a password", type="password", help="At least 8 characters.")
        if st.button("Create private account"):
            try:
                register_user(new_id, new_password, new_name)
                st.session_state.authenticated_user = new_id.strip()
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    st.info("This is local sign-in for this application instance. It is not a hosted identity service.")
    st.stop()

user_id = st.session_state.authenticated_user
# --- Sidebar ---
st.sidebar.write(f"Signed in as **{user_id}**")
if st.sidebar.button("Sign out"):
    st.session_state.authenticated_user = None
    st.rerun()

_pp = (USER_MODELS_DIR / user_id / "perma_personal.joblib").exists()
_pa = (USER_MODELS_DIR / user_id / "activity_personal.joblib").exists()
st.sidebar.markdown("---")
st.sidebar.markdown("**Model status**")
st.sidebar.write(f"PERMA: {'🟢 Personalized' if _pp else '🔵 Common'}")
st.sidebar.write(f"Activity: {'🟢 Personalized' if _pa else '🔵 Common'}")

page = st.sidebar.radio("Go to", ["Daily Check-in", "Dashboard", "Activity Prediction"])

# ═══════════════════ PAGE 1 — Daily Check-in ═══════════════════
if page == "Daily Check-in":
    st.header("Daily Check-in")
    today = date.today().isoformat()
    now = datetime.now().strftime("%H:%M")

    st.subheader("1. Facial-expression check")
    st.caption("Facial expression is one optional signal — it does NOT equal your actual happiness.")
    emotion_result: dict = {"face_found": False}
    uploaded = st.camera_input("Take a quick photo for facial-expression analysis")
    if uploaded is not None:
        try:
            import numpy as np
            import cv2
            from emotion.detector import EmotionDetector
            detector = EmotionDetector()
            if not detector.available:
                st.info("Facial emotion model not installed. Activity/PERMA parts are fully usable.")
                if detector.load_error:
                    st.caption(detector.load_error)
            else:
                frame = cv2.imdecode(np.frombuffer(uploaded.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR)
                emotion_result = detector.predict(frame)
                if emotion_result.get("face_found"):
                    st.success(f"Detected: {emotion_result['emotion']} ({emotion_result['confidence']*100:.1f}%)")
                    st.json(emotion_result["probabilities"])
                else:
                    st.warning(emotion_result.get("message", "No face detected"))
        except ImportError:
            st.info("TensorFlow/OpenCV not installed. Facial analysis unavailable.")
        except Exception as exc:
            st.error(f"Emotion prediction failed: {exc}")

    # A plan appears during the check-in itself, so morning and evening use
    # the same forward-looking, personalized logic.  It remains optional and
    # never labels an emotion or makes a health claim.
    st.subheader("Your next small step")
    phase = "morning" if datetime.now().hour < 15 else "evening"
    st.caption(f"{phase.title()} planning uses your prior check-ins, logged activities, and any optional facial-expression signal above.")
    try:
        from learning.personalize import choose_perma_model
        from perma.model import load as load_perma
        from perma.recommendations import wellbeing_activity_suggestions
        perma_path = choose_perma_model(user_id, COMMON_MODELS_DIR / "perma_common.joblib")
        if perma_path.exists():
            plan = wellbeing_activity_suggestions(
                load_perma(perma_path),
                [dict(c) for c in get_user_checkins(user_id)],
                [dict(a) for a in get_user_activities(user_id)],
                today,
                minutes=20.0 if phase == "morning" else 15.0,
                emotion_probabilities=emotion_result.get("probabilities", {}),
                phase=phase,
            )
            st.caption(plan["facial_signal"]["label"])
            for item in plan["suggestions"]:
                st.write(f"**{item['activity'].title()} ({item['minutes']:.0f} min)** — {item['prompt']}")
        else:
            st.caption("Train the common PERMA model to enable personalized planning prompts.")
    except Exception as exc:
        st.caption(f"Planning prompt unavailable: {exc}")

    st.subheader("2. Today's activities")
    activity_choice = st.selectbox("Activity", ACTIVITY_LOGGING_CHOICES)
    custom_activity = ""
    if activity_choice == "other (write your own)":
        custom_activity = st.text_input(
            "Your activity",
            max_chars=80,
            placeholder="For example: cooking, drawing, gardening, prayer",
        )
    duration = st.number_input("Duration (minutes)", min_value=0.0, max_value=1440.0, value=60.0, step=15.0)
    start_time = st.time_input("Start time", value=time(datetime.now().hour, datetime.now().minute))
    end_time = st.time_input("End time", value=time((datetime.now().hour + 1) % 24, datetime.now().minute))
    st.caption("Optional feedback helps your personal recommendation model learn from this activity.")
    before_mood = st.slider("Mood before this activity", 1.0, 6.0, 4.0, 0.5, key="activity_before_mood")
    after_mood = st.slider("Mood after this activity", 1.0, 6.0, 4.0, 0.5, key="activity_after_mood")
    enjoyment = st.slider("How enjoyable was it?", 1.0, 6.0, 4.0, 0.5, key="activity_enjoyment")
    helpfulness = st.slider("How helpful was it for your well-being?", 1.0, 6.0, 4.0, 0.5, key="activity_helpfulness")
    activity_note = st.text_input("Optional note about this activity", max_chars=250)
    if st.button("Add activity"):
        activity = custom_activity.strip() if activity_choice == "other (write your own)" else activity_choice
        if not activity:
            st.warning("Please write the activity before saving it.")
            st.stop()
        add_activity(user_id, today, activity, duration,
                     start_time.strftime("%H:%M"), end_time.strftime("%H:%M"),
                     source="manual", confirmed=True, mood_before=before_mood,
                     mood_after=after_mood, enjoyment_rating=enjoyment,
                     helpfulness_rating=helpfulness, reflection_note=activity_note)
        _maybe_retrain(user_id)
        st.success("Activity saved.")

    st.subheader("3. PERMA / daily well-being")
    st.write("Scale: 1 = Strongly Disagree … 6 = Strongly Agree")
    q1 = st.slider("Q1. I am satisfied with my life today compared with other days of the week.", 1, 6, 4)
    q2 = st.slider("Q2. I feel happy today. *(Positive Emotion — P)*", 1, 6, 4)
    q3 = st.slider("Q3. I am satisfied with my relationships with others today. *(Relationships — R)*", 1, 6, 4)
    q4 = st.slider("Q4. I feel engaged and absorbed in my activities today. *(Engagement — E)*", 1, 6, 4)
    q5 = st.slider("Q5. I gained a sense of accomplishment today. *(Accomplishment — A)*", 1, 6, 4)
    q6 = st.slider("Q6. I experienced a strong sense of meaning today. *(Meaning — M)*", 1, 6, 4)
    q7 = st.text_area("Q7. What were the most impressive or important events of your day?", max_chars=500)
    mood = st.slider("Optional overall mood rating", 1.0, 6.0, 4.0, 0.5)

    if st.button("Save Daily Check-in", type="primary"):
        em_version = "common-fer-v1" if emotion_result.get("face_found") else "not-available"
        save_daily_checkin(user_id, {
            "date": today, "time": now, "self_reported_mood": mood,
            "q1_life_satisfaction": q1, "q2_positive_emotion": q2,
            "q3_relationships": q3, "q4_engagement": q4,
            "q5_accomplishment": q5, "q6_meaning": q6,
            "daily_event_text": q7,
            "emotion": emotion_result.get("probabilities", {}),
            "emotion_model_version": em_version,
        })
        _maybe_retrain(user_id)
        st.success("Daily check-in saved ✓")

# ═══════════════════ PAGE 2 — Dashboard ═══════════════════
elif page == "Dashboard":
    from dashboard.dashboard import show_dashboard
    show_dashboard(user_id)

# ═══════════════════ PAGE 3 — Activity Prediction ═══════════════════
else:
    st.header("Activity Prediction")
    from activity.model import load as load_act
    from activity.recommendations import next_activity_suggestions
    from learning.personalize import choose_activity_model

    path = choose_activity_model(user_id, COMMON_MODELS_DIR / "activity_common.joblib")
    st.caption(f"Using **{'personalized' if _pa else 'common'}** activity model.")

    if not path.exists():
        st.info("Activity model not trained. Run: `python -m activity.train_activity`")
    else:
        try:
            model = load_act(path)
        except ValueError as exc:
            st.error(str(exc))
            st.stop()

        events = [dict(a) for a in get_user_activities(user_id)]
        checkins = [dict(c) for c in get_user_checkins(user_id)]
        try:
            suggestion = next_activity_suggestions(model, events)
            planned_options = [label for label, _ in suggestion["predictions"]]
            st.subheader("Your usual next activity")
            st.caption("This machine-learning model predicts what you are likely to do next from time, weekday, and activity history. It does not predict what will improve your mood.")
            columns = st.columns(len(suggestion["predictions"]))
            for col, (label, probability) in zip(columns, suggestion["predictions"]):
                col.metric(label.title(), f"{probability * 100:.0f}% likely")

            st.subheader("Today so far")
            if suggestion["logged_today"]:
                st.write("Logged today: " + ", ".join(sorted(suggestion["logged_today"])))
            else:
                st.info("No activities logged today yet.")
            if suggestion["not_logged_today"]:
                st.caption("Not logged today (optional ideas, not things you have ‘missed’): " +
                           ", ".join(suggestion["not_logged_today"]))

            # This is the primary recommendation: it ranks activities against
            # predicted PERMA outcomes, not just what the routine predicts.
            st.subheader("Your recommended next step")
            from learning.personalize import choose_perma_model
            from perma.model import load as load_perma
            from perma.recommendations import wellbeing_activity_suggestions, low_mood_signal
            perma_path = choose_perma_model(user_id, COMMON_MODELS_DIR / "perma_common.joblib")
            if perma_path.exists():
                perma_model = load_perma(perma_path)
                latest_today = next((c for c in reversed(checkins)
                                     if str(c.get("checkin_date")) == date.today().isoformat()), None)
                try:
                    today_emotion = json.loads((latest_today or {}).get("emotion_json") or "{}")
                except (TypeError, ValueError, json.JSONDecodeError):
                    today_emotion = {}
                phase = "morning" if datetime.now().hour < 15 else "evening"
                timing = "for today" if phase == "morning" else "for this evening or tomorrow morning"
                plan = wellbeing_activity_suggestions(
                    perma_model, checkins, events, date.today().isoformat(),
                    minutes=20.0 if phase == "morning" else 15.0,
                    emotion_probabilities=today_emotion, phase=phase,
                )
                if low_mood_signal(checkins, date.today().isoformat()):
                    st.info("You recorded a difficult mood today. Be gentle with yourself; these are optional, low-pressure planning prompts—not treatment or a promise of feeling better.")
                    st.caption("If you feel unsafe or at risk of harming yourself, contact local emergency services or a trusted person now.")
                else:
                    st.caption("These optional prompts are ranked by the selected PERMA model. They are estimates, not proof that an activity causes happiness.")
                st.caption(plan["facial_signal"]["label"])
                st.write(f"Small actions {timing}:")
                planned_options = [item["activity"] for item in plan["suggestions"]]
                for item in plan["suggestions"]:
                    st.write(f"**{item['activity'].title()} ({item['minutes']:.0f} min)** — {item['prompt']}")
                st.caption(f"Using **{'your personalized' if _pp else 'the common bootstrap'}** PERMA model; today's questionnaire answers are not model inputs.")
            else:
                st.info("Well-being suggestions will appear after the common PERMA model is trained.")

            chosen = st.selectbox("Choose an activity to plan or log", planned_options,
                                  key="suggested_activity")
            suggested_minutes = st.number_input("Planned duration (minutes)", min_value=1.0, max_value=1440.0,
                                                value=30.0, step=15.0, key="suggested_duration")
            if st.button("Confirm and log this activity"):
                current = datetime.now()
                add_activity(user_id, current.date().isoformat(), chosen, suggested_minutes,
                             current.strftime("%H:%M"), source="model_suggestion", confirmed=True)
                _maybe_retrain(user_id)
                st.success("Activity logged as user-confirmed. It can contribute to future personalization.")
                st.rerun()
            with st.expander("Prediction context"):
                st.json(suggestion["context"])
        except Exception as exc:
            st.warning(f"Activity prediction unavailable: {exc}")

import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from activity.features import ActivityFeatureBuilder, FEATURE_COLUMNS as ACT_FEATURES
from activity.model import train as train_activity, save as save_activity, load as load_activity, predict as predict_activity
from perma.features import PermaFeatureBuilder, FEATURE_COLUMNS as PERMA_FEATURES, TARGET_COLUMNS
from perma.model import train as train_perma, save as save_perma, load as load_perma, predict as predict_perma
from learning.personalize import choose_activity_model, choose_perma_model, _chrono_split
from learning.import_atus import build_rows
from perma.recommendations import wellbeing_activity_suggestions, low_mood_signal, facial_signal
from config import canonical_activity

def activity_rows():
    return pd.DataFrame([{"day_of_week":"Monday","hour":i+8,"previous_activity":"none","previous_2_activity":"none","previous_activity_streak":0,"recent_study_minutes":0,"recent_exercise_minutes":0,"recent_social_minutes":0,"recent_music_minutes":0,"actual_activity":label} for i,label in enumerate(["studying","rest","studying","rest","studying","rest"])])
def perma_rows():
    rows=[]
    for i in range(8):
        r={c:0.0 for c in PERMA_FEATURES}; r.update({"day_of_week_num":i%7,"has_previous_day":1,"previous_p":3.5,"previous_e":3.5,"previous_r":3.5,"previous_m":3.5,"previous_a":3.5,"previous_life_satisfaction":3.5}); r.update({t:float(2+i%4) for t in TARGET_COLUMNS}); rows.append(r)
    return pd.DataFrame(rows)
def test_activity_history_excludes_future_and_target():
    row=ActivityFeatureBuilder.from_history(pd.Timestamp("2026-01-02 10:00"),[{"activity":"rest","activity_date":"2026-01-02","start_time":"09:00","duration_minutes":30},{"activity":"gaming","activity_date":"2026-01-02","start_time":"11:00","duration_minutes":50}])
    assert row["previous_activity"]=="rest" and set(row)==set(ACT_FEATURES) and "actual_activity" not in row
def test_activity_schema_and_serialization(tmp_path):
    df=activity_rows(); model=train_activity(df); p=tmp_path/"a.joblib"; save_activity(model,p); assert predict_activity(load_activity(p),df.iloc[0].to_dict(),2)
def test_activity_rejects_incomplete_schema():
    try: train_activity(activity_rows().drop(columns=["hour"]))
    except ValueError as e: assert "required columns" in str(e)
    else: assert False
def test_perma_schema_and_serialization(tmp_path):
    df=perma_rows(); model=train_perma(df,"ridge"); p=tmp_path/"p.joblib"; save_perma(model,p); out=predict_perma(load_perma(p),df.iloc[0].to_dict()); assert set(out)==set(TARGET_COLUMNS) and all(1<=v<=6 for v in out.values())
def test_perma_rejects_incomplete_schema():
    try: PermaFeatureBuilder.validate_frame(perma_rows().drop(columns=["happy_pct"]),require_targets=True)
    except ValueError as e: assert "required columns" in str(e)
    else: assert False
def test_personalization_uses_chronological_holdout_and_common_fallback(tmp_path):
    frame=pd.DataFrame({"n":range(10)})
    train,test=_chrono_split(frame)
    assert train.n.max()<test.n.min()
    common=tmp_path/"common.joblib"
    assert choose_activity_model("never-trained-test-user",common)==common
    assert choose_perma_model("never-trained-test-user",common)==common
def test_wellbeing_prompts_exclude_current_questionnaire_from_features():
    class FakePerma:
        def predict(self, frame):
            import numpy as np
            return np.array([[3.0, 3.0, 3.0, 3.0, 3.0]])
    current={"checkin_date":"2026-01-02","self_reported_mood":1.0,"q2_positive_emotion":1,
             "q4_engagement":1,"q3_relationships":1,"q6_meaning":1,"q5_accomplishment":1}
    result=wellbeing_activity_suggestions(FakePerma(),[current],[],"2026-01-02")
    assert result["base_features"]["previous_p"]==3.5
    assert low_mood_signal([current],"2026-01-02") is True

def test_facial_signal_is_optional_context_and_difficult_signal_prefers_gentle_actions():
    class FakePerma:
        def predict(self, frame):
            import numpy as np
            return np.array([[3.0, 3.0, 3.0, 3.0, 3.0]])
    signal = facial_signal({"sad": 0.75, "neutral": 0.25})
    assert signal["supportive"] is True
    result = wellbeing_activity_suggestions(FakePerma(), [], [], "2026-01-02",
                                            emotion_probabilities={"sad": 0.75, "neutral": 0.25})
    assert result["base_features"]["sad_pct"] == 0.75
    assert all(item["activity"] in {"exercise", "friends", "family", "music", "hobby", "outdoor", "rest"}
               for item in result["suggestions"])

def test_extra_logger_choices_map_to_perma_categories_when_possible():
    assert canonical_activity("journaling") == "hobby"
    assert canonical_activity("meditation / breathing") == "rest"
    assert canonical_activity("cooking") is None


def test_atus_import_keeps_history_within_diary_across_midnight():
    activities = pd.DataFrame(
        [
            ("1", "3", "010101", "24:00:00", "240"),
            ("1", "1", "130131", "21:00:00", "15"),
            ("1", "2", "110101", "22:00:00", "20"),
            ("2", "1", "120307", "20:00:00", "25"),
        ],
        columns=["TUCASEID", "TUACTIVITY_N", "TRCODE", "TUSTARTTIM", "TUACTDUR24"],
    )
    respondents = pd.DataFrame(
        [("1", "20241229"), ("2", "20241229")], columns=["TUCASEID", "TUDIARYDATE"]
    )
    rows = build_rows(activities, respondents)
    assert rows["actual_activity"].tolist() == ["exercise", "rest", "gaming"]
    assert rows["date"].tolist() == ["2024-12-29", "2024-12-30", "2024-12-29"]
    assert rows["hour"].tolist() == [21, 0, 20]
    assert rows["previous_activity"].tolist() == ["none", "exercise", "none"]
    assert rows["recent_exercise_minutes"].tolist() == [0, 15, 0]

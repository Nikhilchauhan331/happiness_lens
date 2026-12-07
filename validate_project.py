"""Happiness Lens — Project Validation Script.

Run:  python validate_project.py

Checks all critical components and prints PASS/FAIL for each.
"""
from __future__ import annotations

import importlib
import sys
import traceback
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

PASS = 0
FAIL = 0


def check(name: str, fn):
    global PASS, FAIL
    try:
        fn()
        print(f"  [PASS] {name}")
        PASS += 1
    except Exception as exc:
        print(f"  [FAIL] {name}: {exc}")
        FAIL += 1


def main():
    global PASS, FAIL
    print("=" * 60)
    print("Happiness Lens — Project Validation")
    print("=" * 60)

    # 1. Python version
    print("\n1. Python version")
    v = sys.version_info
    check(f"Python {v.major}.{v.minor}.{v.micro}", lambda: None if v >= (3, 10) else (_ for _ in ()).throw(
        RuntimeError(f"Python 3.10+ required, got {v.major}.{v.minor}")))

    # 2. Required packages
    print("\n2. Required packages")
    for pkg in ["pandas", "numpy", "sklearn", "joblib", "streamlit", "plotly", "cv2", "PIL", "lightgbm"]:
        check(f"import {pkg}", lambda p=pkg: importlib.import_module(p))

    # 3. Config
    print("\n3. Config")
    check("import config", lambda: importlib.import_module("config"))
    from config import (DATABASE_PATH, COMMON_MODELS_DIR, TRAINING_DATA_DIR,
                        ACTIVITY_TO_FEATURE, PERMA_ACTIVITY_FEATURES, EMOTIONS)
    check("ACTIVITY_TO_FEATURE has 12 entries", lambda: None if len(ACTIVITY_TO_FEATURE) == 12 else (_ for _ in ()).throw(
        ValueError(f"Expected 12, got {len(ACTIVITY_TO_FEATURE)}")))
    check("EMOTIONS has 7 entries", lambda: None if len(EMOTIONS) == 7 else (_ for _ in ()).throw(ValueError()))

    # 4. Database
    print("\n4. Database")
    from database.database import init_db, ensure_user, get_user_checkins, get_user_activities
    check("init_db()", init_db)
    check("ensure_user('TEST_VALIDATE')", lambda: ensure_user("TEST_VALIDATE"))

    # 5. Training data
    print("\n5. Training data")
    act_csv = TRAINING_DATA_DIR / "activity_training.csv"
    perma_csv = TRAINING_DATA_DIR / "perma_training.csv"
    check(f"activity_training.csv exists", lambda: None if act_csv.exists() else (_ for _ in ()).throw(
        FileNotFoundError(str(act_csv))))
    check(f"perma_training.csv exists", lambda: None if perma_csv.exists() else (_ for _ in ()).throw(
        FileNotFoundError(str(perma_csv))))

    # 6. Activity model
    print("\n6. Activity model")
    from activity.model import FEATURES as ACT_FEATURES, ACTIVITY_TARGET, train as act_train, load as act_load, predict as act_predict
    check("activity.model imports", lambda: None)

    act_model_path = COMMON_MODELS_DIR / "activity_common.joblib"
    if act_model_path.exists():
        check("load activity model", lambda: act_load(act_model_path))
        try:
            model = act_load(act_model_path)
            row = {
                "day_of_week": "Monday", "hour": 10,
                "previous_activity": "none", "previous_2_activity": "none",
                "previous_activity_streak": 0,
                "recent_study_minutes": 30.0, "recent_exercise_minutes": 0.0,
                "recent_social_minutes": 0.0, "recent_music_minutes": 0.0,
            }
            check("activity prediction", lambda: act_predict(model, row, top_k=3))
            preds = act_predict(model, row, top_k=3)
            print(f"    Sample prediction: {preds}")
        except Exception:
            pass
    else:
        print(f"  [SKIP] Activity model not trained yet ({act_model_path})")

    # 7. PERMA model
    print("\n7. PERMA model")
    from perma.model import FEATURES as PERMA_FEATURES, TARGETS, train as perma_train, load as perma_load, predict as perma_predict
    check("perma.model imports", lambda: None)

    perma_model_path = COMMON_MODELS_DIR / "perma_common.joblib"
    if perma_model_path.exists():
        check("load PERMA model", lambda: perma_load(perma_model_path))
        try:
            model = perma_load(perma_model_path)
            row = {"day_of_week": "Monday", "has_previous_day": 0,
                   "previous_p": 3.5, "previous_e": 3.5, "previous_r": 3.5,
                   "previous_m": 3.5, "previous_a": 3.5, "previous_life_satisfaction": 3.5}
            for feature in PERMA_FEATURES[:19]:
                row.setdefault(feature, 0.0)
            check("PERMA prediction", lambda: perma_predict(model, row))
            preds = perma_predict(model, row)
            print(f"    Sample prediction: {preds}")
        except Exception:
            pass
    else:
        print(f"  [SKIP] PERMA model not trained yet ({perma_model_path})")

    # 8. Feature schema consistency
    print("\n8. Feature schema consistency")
    check("PERMA activity features match config",
          lambda: None if PERMA_FEATURES[:12] == PERMA_ACTIVITY_FEATURES else (_ for _ in ()).throw(
              ValueError(f"Mismatch: {PERMA_FEATURES[:12]} vs {PERMA_ACTIVITY_FEATURES}")))

    # 9. Dashboard imports
    print("\n9. Dashboard imports")
    check("dashboard.dashboard", lambda: importlib.import_module("dashboard.dashboard"))
    check("dashboard.insights", lambda: importlib.import_module("dashboard.insights"))

    # 10. Emotion module
    print("\n10. Emotion module")
    check("emotion.detector import", lambda: importlib.import_module("emotion.detector"))

    # 11. Learning module
    print("\n11. Learning / personalization")
    check("learning.personalize", lambda: importlib.import_module("learning.personalize"))
    check("learning.data_builder", lambda: importlib.import_module("learning.data_builder"))
    check("learning.auto_retrain", lambda: importlib.import_module("learning.auto_retrain"))

    from learning.personalize import choose_perma_model, choose_activity_model
    check("choose_perma_model returns Path",
          lambda: None if isinstance(choose_perma_model("X", COMMON_MODELS_DIR / "x.joblib"), Path) else (_ for _ in ()).throw(TypeError()))
    check("choose_activity_model returns Path",
          lambda: None if isinstance(choose_activity_model("X", COMMON_MODELS_DIR / "x.joblib"), Path) else (_ for _ in ()).throw(TypeError()))

    # 12. No target leakage check
    print("\n12. Target leakage check")
    check("PERMA targets NOT in PERMA features",
          lambda: None if not set(TARGETS) & set(PERMA_FEATURES) else (_ for _ in ()).throw(
              ValueError(f"Leakage: {set(TARGETS) & set(PERMA_FEATURES)}")))
    check("activity target NOT in activity features",
          lambda: None if ACTIVITY_TARGET not in ACT_FEATURES else (_ for _ in ()).throw(
              ValueError("actual_activity in features!")))

    # 13. Streamlit app import
    print("\n13. Streamlit app (import-only)")
    try:
        # We can't run streamlit fully but we can check the file compiles
        import py_compile
        py_compile.compile(str(BASE / "app.py"), doraise=True)
        print("  [PASS] app.py compiles")
        PASS += 1
    except Exception as exc:
        print(f"  [FAIL] app.py compile: {exc}")
        FAIL += 1

    # Summary
    print("\n" + "=" * 60)
    total = PASS + FAIL
    print(f"Results: {PASS}/{total} passed, {FAIL}/{total} failed")
    if FAIL == 0:
        print("ALL CHECKS PASSED")
    else:
        print("SOME CHECKS FAILED - see above")
    print("=" * 60)
    return FAIL


if __name__ == "__main__":
    sys.exit(main())

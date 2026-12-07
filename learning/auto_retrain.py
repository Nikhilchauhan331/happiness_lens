"""Automatic retraining for all users with enough verified data.

Usage:  python -m learning.auto_retrain
"""
from __future__ import annotations

import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from config import AUTO_RETRAIN_MIN_PERMA_RECORDS, AUTO_RETRAIN_MIN_ACTIVITY_RECORDS, USER_MODELS_DIR
from database.database import get_all_users, count_verified_checkins, count_verified_activities
from learning.personalize import personalize_user


def _trained_rows(path: Path) -> int:
    meta = path.with_suffix(".meta.json")
    if not meta.exists():
        return 0
    try:
        return int(json.loads(meta.read_text(encoding="utf-8")).get("rows", 0))
    except (ValueError, OSError):
        return 0


def retrain_if_due(user_id: str, increment: int = 10) -> dict | None:
    """Train only when enough new verified data has accumulated.

    This avoids retraining on every Streamlit interaction and never replaces a
    personal model unless ``personalize_user`` promotes its candidate.
    """
    perma_n, activity_n = count_verified_checkins(user_id), count_verified_activities(user_id)
    perma_path = USER_MODELS_DIR / user_id / "perma_personal.joblib"
    activity_path = USER_MODELS_DIR / user_id / "activity_personal.joblib"
    perma_due = perma_n >= AUTO_RETRAIN_MIN_PERMA_RECORDS and perma_n - _trained_rows(perma_path) >= increment
    activity_due = activity_n >= AUTO_RETRAIN_MIN_ACTIVITY_RECORDS and activity_n - _trained_rows(activity_path) >= increment
    if not (perma_due or activity_due):
        return None
    return personalize_user(user_id, AUTO_RETRAIN_MIN_PERMA_RECORDS, AUTO_RETRAIN_MIN_ACTIVITY_RECORDS)


def main():
    ap = argparse.ArgumentParser(description="Train/update personal models.")
    ap.add_argument("--min-perma", type=int, default=AUTO_RETRAIN_MIN_PERMA_RECORDS)
    ap.add_argument("--min-activity", type=int, default=AUTO_RETRAIN_MIN_ACTIVITY_RECORDS)
    args = ap.parse_args()

    users = get_all_users()
    if not users:
        print("No users in database.")
        return

    for user in users:
        uid = user["user_id"]
        np, na = count_verified_checkins(uid), count_verified_activities(uid)
        print(f"\nUser {uid}: {np} check-ins, {na} activities")
        if np < args.min_perma and na < args.min_activity:
            print(f"  Skipped (thresholds: perma>={args.min_perma}, activity>={args.min_activity})")
            continue
        result = personalize_user(uid, args.min_perma, args.min_activity)
        print(f"  {json.dumps(result, indent=2, default=str)}")


if __name__ == "__main__":
    main()

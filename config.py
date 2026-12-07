"""Happiness Lens — Central configuration.

All path constants, model settings, feature mappings, and shared parameters
live here so that every other module imports from one place.
"""
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
TRAINING_DATA_DIR = DATA_DIR / "training"
MODELS_DIR = BASE_DIR / "models"
COMMON_MODELS_DIR = MODELS_DIR / "common"
USER_MODELS_DIR = MODELS_DIR / "users"
DATABASE_DIR = BASE_DIR / "database"
DATABASE_PATH = DATABASE_DIR / "happiness.db"
EMOTION_MODEL_PATH = COMMON_MODELS_DIR / "base_emotion_model.h5"
HAAR_CASCADE_PATH = BASE_DIR / "emotion" / "haarcascade_frontalface_default.xml"

# Create directories on first import so every module can rely on them.
for _p in [DATA_DIR, TRAINING_DATA_DIR, MODELS_DIR, COMMON_MODELS_DIR,
           USER_MODELS_DIR, DATABASE_DIR]:
    _p.mkdir(parents=True, exist_ok=True)

# ── Emotion ──────────────────────────────────────────────────────────────
EMOTIONS: list[str] = [
    "angry", "disgust", "scared", "happy", "sad", "surprised", "neutral",
]
EMOTION_INPUT_SIZE: tuple[int, int] = (48, 48)
CAMERA_INDEX: int = 0

# ── PERMA ────────────────────────────────────────────────────────────────
PERMA_MIN: int = 1
PERMA_MAX: int = 6

# ── Activity categories ─────────────────────────────────────────────────
# These are the user-facing activity names stored in the database.
ACTIVITY_CATEGORIES: list[str] = [
    "studying", "classes", "exercise", "friends", "family",
    "music", "gaming", "work", "hobby", "outdoor", "travel", "rest",
]

# Choices shown in the daily logger.  The first twelve are the model's core
# recommendation categories; the additional entries are mapped to a related
# core category when calculating PERMA features.
ACTIVITY_LOGGING_CHOICES: list[str] = ACTIVITY_CATEGORIES + [
    "reading", "journaling", "meditation / breathing", "chores",
    "self-care", "sleep", "volunteering", "spiritual practice",
    "other (write your own)",
]

# Maps a user-facing activity name to the feature column name expected by
# the PERMA model.  Most are just  "<name>_minutes" but three differ.
ACTIVITY_TO_FEATURE: dict[str, str] = {
    "studying": "study_minutes",
    "classes":  "class_minutes",
    "friends":  "social_minutes",
    # Everything else follows the pattern "<activity>_minutes".
    "exercise": "exercise_minutes",
    "family":   "family_minutes",
    "music":    "music_minutes",
    "gaming":   "gaming_minutes",
    "work":     "work_minutes",
    "hobby":    "hobby_minutes",
    "outdoor":  "outdoor_minutes",
    "travel":   "travel_minutes",
    "rest":     "rest_minutes",
}

# Keep the prediction model's category schema stable while treating common
# everyday labels as meaningful activity evidence in the PERMA history.
ACTIVITY_ALIASES: dict[str, str] = {
    "reading": "studying",
    "journaling": "hobby",
    "meditation / breathing": "rest",
    "chores": "work",
    "self-care": "rest",
    "sleep": "rest",
    "volunteering": "friends",
    "spiritual practice": "hobby",
}


def canonical_activity(activity: object) -> str | None:
    """Return a core model category for a logged activity, if one exists."""
    label = str(activity or "").strip().lower()
    if label in ACTIVITY_TO_FEATURE:
        return label
    return ACTIVITY_ALIASES.get(label)

# Ordered list of PERMA-model activity feature columns (derived from map).
PERMA_ACTIVITY_FEATURES: list[str] = [
    "study_minutes", "class_minutes", "exercise_minutes", "social_minutes",
    "family_minutes", "music_minutes", "gaming_minutes", "work_minutes",
    "hobby_minutes", "outdoor_minutes", "travel_minutes", "rest_minutes",
]

# ── Retraining thresholds ───────────────────────────────────────────────
AUTO_RETRAIN_MIN_PERMA_RECORDS: int = 30
AUTO_RETRAIN_MIN_ACTIVITY_RECORDS: int = 80

# ── Reproducibility ─────────────────────────────────────────────────────
RANDOM_STATE: int = 42

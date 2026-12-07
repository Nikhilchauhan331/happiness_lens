from __future__ import annotations

import json
import sqlite3
import base64
import hashlib
import hmac
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from config import DATABASE_PATH

USER_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{3,64}$")


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db() -> None:
    with get_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                display_name TEXT
            );

            CREATE TABLE IF NOT EXISTS daily_checkins (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                checkin_date TEXT NOT NULL,
                checkin_time TEXT NOT NULL,
                self_reported_mood REAL,
                q1_life_satisfaction INTEGER,
                q2_positive_emotion INTEGER,
                q3_relationships INTEGER,
                q4_engagement INTEGER,
                q5_accomplishment INTEGER,
                q6_meaning INTEGER,
                daily_event_text TEXT,
                emotion_json TEXT,
                emotion_model_version TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(user_id),
                UNIQUE(user_id, checkin_date)
            );

            CREATE TABLE IF NOT EXISTS activities (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                activity_date TEXT NOT NULL,
                start_time TEXT NOT NULL,
                end_time TEXT,
                activity TEXT NOT NULL,
                duration_minutes REAL NOT NULL,
                mood_before REAL,
                mood_after REAL,
                enjoyment_rating REAL,
                helpfulness_rating REAL,
                reflection_note TEXT,
                source TEXT NOT NULL DEFAULT 'manual',
                confirmed INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(user_id)
            );

            CREATE INDEX IF NOT EXISTS idx_checkins_user_date
                ON daily_checkins(user_id, checkin_date);
            CREATE INDEX IF NOT EXISTS idx_activities_user_date
                ON activities(user_id, activity_date);
            """
        )
        # Lightweight migration for databases created before local accounts.
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(users)")}
        if "password_hash" not in columns:
            conn.execute("ALTER TABLE users ADD COLUMN password_hash TEXT")
        activity_columns = {row["name"] for row in conn.execute("PRAGMA table_info(activities)")}
        for name, definition in {
            "mood_before": "REAL", "mood_after": "REAL", "enjoyment_rating": "REAL",
            "helpfulness_rating": "REAL", "reflection_note": "TEXT",
        }.items():
            if name not in activity_columns:
                conn.execute(f"ALTER TABLE activities ADD COLUMN {name} {definition}")


def _validate_user_id(user_id: str) -> str:
    user_id = str(user_id).strip()
    if not USER_ID_PATTERN.fullmatch(user_id):
        raise ValueError("User ID must be 3–64 letters, numbers, hyphens, or underscores.")
    return user_id


def _hash_password(password: str, salt: bytes | None = None) -> str:
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters.")
    salt = salt or os.urandom(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1)
    return "scrypt$" + base64.b64encode(salt).decode() + "$" + base64.b64encode(digest).decode()


def register_user(user_id: str, password: str, display_name: Optional[str] = None) -> None:
    user_id = _validate_user_id(user_id)
    encoded = _hash_password(password)
    now = datetime.now().isoformat(timespec="seconds")
    try:
        with get_connection() as conn:
            conn.execute("INSERT INTO users(user_id, created_at, display_name, password_hash) VALUES (?, ?, ?, ?)",
                         (user_id, now, display_name or None, encoded))
    except sqlite3.IntegrityError as exc:
        raise ValueError("That User ID is already registered.") from exc


def authenticate_user(user_id: str, password: str) -> bool:
    try:
        user_id = _validate_user_id(user_id)
    except ValueError:
        return False
    with get_connection() as conn:
        row = conn.execute("SELECT password_hash FROM users WHERE user_id=?", (user_id,)).fetchone()
    stored = row["password_hash"] if row else None
    if not stored:
        return False
    try:
        scheme, salt_b64, digest_b64 = stored.split("$", 2)
        if scheme != "scrypt": return False
        actual = _hash_password(password, base64.b64decode(salt_b64))
        return hmac.compare_digest(actual, stored)
    except (ValueError, TypeError):
        return False


def ensure_user(user_id: str, display_name: Optional[str] = None) -> None:
    user_id = _validate_user_id(user_id)
    now = datetime.now().isoformat(timespec="seconds")
    with get_connection() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO users(user_id, created_at, display_name) VALUES (?, ?, ?)",
            (user_id, now, display_name),
        )


def save_daily_checkin(user_id: str, record: Dict[str, Any]) -> None:
    ensure_user(user_id)
    now = datetime.now().isoformat(timespec="seconds")
    emotion_json = json.dumps(record.get("emotion", {}), sort_keys=True)
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO daily_checkins (
                user_id, checkin_date, checkin_time, self_reported_mood,
                q1_life_satisfaction, q2_positive_emotion, q3_relationships,
                q4_engagement, q5_accomplishment, q6_meaning,
                daily_event_text, emotion_json, emotion_model_version, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id, checkin_date) DO UPDATE SET
                checkin_time=excluded.checkin_time,
                self_reported_mood=excluded.self_reported_mood,
                q1_life_satisfaction=excluded.q1_life_satisfaction,
                q2_positive_emotion=excluded.q2_positive_emotion,
                q3_relationships=excluded.q3_relationships,
                q4_engagement=excluded.q4_engagement,
                q5_accomplishment=excluded.q5_accomplishment,
                q6_meaning=excluded.q6_meaning,
                daily_event_text=excluded.daily_event_text,
                emotion_json=excluded.emotion_json,
                emotion_model_version=excluded.emotion_model_version,
                created_at=excluded.created_at
            """,
            (
                user_id,
                record["date"],
                record.get("time", ""),
                record.get("self_reported_mood"),
                record.get("q1_life_satisfaction"),
                record.get("q2_positive_emotion"),
                record.get("q3_relationships"),
                record.get("q4_engagement"),
                record.get("q5_accomplishment"),
                record.get("q6_meaning"),
                record.get("daily_event_text", ""),
                emotion_json,
                record.get("emotion_model_version", "unknown"),
                now,
            ),
        )


def add_activity(
    user_id: str,
    activity_date: str,
    activity: str,
    duration_minutes: float,
    start_time: str,
    end_time: str = "",
    source: str = "manual",
    confirmed: bool = True,
    mood_before: float | None = None,
    mood_after: float | None = None,
    enjoyment_rating: float | None = None,
    helpfulness_rating: float | None = None,
    reflection_note: str = "",
) -> int:
    ensure_user(user_id)
    now = datetime.now().isoformat(timespec="seconds")
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO activities(
                user_id, activity_date, start_time, end_time, activity,
                duration_minutes, mood_before, mood_after, enjoyment_rating,
                helpfulness_rating, reflection_note, source, confirmed, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id, activity_date, start_time, end_time, activity,
                float(duration_minutes), mood_before, mood_after, enjoyment_rating,
                helpfulness_rating, reflection_note, source, int(bool(confirmed)), now,
            ),
        )
        return int(cur.lastrowid)


def get_user_checkins(user_id: str) -> List[sqlite3.Row]:
    with get_connection() as conn:
        return conn.execute(
            "SELECT * FROM daily_checkins WHERE user_id=? ORDER BY checkin_date",
            (user_id,),
        ).fetchall()


def get_user_activities(user_id: str) -> List[sqlite3.Row]:
    with get_connection() as conn:
        return conn.execute(
            "SELECT * FROM activities WHERE user_id=? ORDER BY activity_date, start_time, id",
            (user_id,),
        ).fetchall()


def count_verified_checkins(user_id: str) -> int:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM daily_checkins WHERE user_id=? AND q2_positive_emotion IS NOT NULL",
            (user_id,),
        ).fetchone()
        return int(row["n"])


def count_verified_activities(user_id: str) -> int:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM activities WHERE user_id=? AND confirmed=1",
            (user_id,),
        ).fetchone()
        return int(row["n"])


def get_all_users() -> List[sqlite3.Row]:
    with get_connection() as conn:
        return conn.execute("SELECT * FROM users ORDER BY user_id").fetchall()

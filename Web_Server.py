#!/usr/bin/env python3
"""
Web_Server.py
Local web bridge for the Chinese Learning Application.

Serves app_config.html and exposes JSON API endpoints for:
- status / built-in default paths
- user history
- database-backed reading materials and material vocabulary quizzes
- vocabulary quiz
- adaptive quiz via Brain.py
- proficiency-based knowledge questions
- attempt logging
- Gemini AI Buddy
- external AI/ML training via AI_Trainer.py

Run:
    python3 Web_Server.py

Then open:
    http://127.0.0.1:8000

This server is intended for LOCAL development.
Do not expose it directly to the public internet.
"""

from __future__ import annotations

import json
import hmac
import csv
import base64
import hashlib
import os
import random
import re
import secrets
import sqlite3
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import webbrowser
from copy import deepcopy
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

PROJECT_DIR = Path(__file__).resolve().parent
HTML_FILE = PROJECT_DIR / "app_config.html"
MAIN_FILE = PROJECT_DIR / "Main.py"
IS_VERCEL = bool(os.getenv("VERCEL"))
RUNTIME_DIR = Path(
    os.getenv(
        "HANZI_RUNTIME_DIR",
        "/tmp/hanzi-zero" if IS_VERCEL else str(PROJECT_DIR),
    )
)
_RUNTIME_PATH_KEYS = {
    "grammar_db",
    "vocab_db",
    "question_db",
    "model_file",
    "training_meta",
    "llm_report",
}
_RUNTIME_INIT_LOCK = threading.Lock()

# ---------------------------------------------------------------------
# Default application settings
# ---------------------------------------------------------------------

DEFAULT_CONFIG = {
    "app": {
        "name": "Chinese Language Learning Application",
        "version": "2.0",
        "default_user_id": "user001"
    },
    "paths": {
        "grammar_db": "bahasa_database.db",
        "vocab_db": "bahasa_book1_2.db",
        "question_db": "mandarin-questions-bank-4800.db",
        "model_file": "confucius_model.joblib",
        "trainer_file": "AI_Trainer.py",
        "training_meta": "confucius_training_meta.json",
        "llm_report": "confucius_llm_training_report.txt",
        "env_file": ".env"
    },
    "gemini": {
        "enabled": True,
        "model": "gemini-3.8-flash",
        "api_key_env": "GEMINI_API_KEY"
    },
    "training": {
        "mode": "auto",
        "min_new_attempts": 20,
        "validation_fraction": 0.20,
        "min_validation_rows": 10,
        "min_relative_improvement": 0.01,
        "llm_report": True
    },
    "adaptive_learning": {
        "target_success_probability": 0.68,
        "candidate_pool": 8,
        "gemini_rerank": True,
        "mastery_weight": 0.30,
        "recent_error_weight": 0.20,
        "spacing_weight": 0.15,
        "challenge_weight": 0.20,
        "slow_recall_weight": 0.10,
        "exploration_weight": 0.05
    },
    "battle": {
        "starting_hp": 100,
        "ai_skill_default": 0.70,
        "ai_min_response_time": 1.5,
        "ai_max_response_time": 5.0
    }
}


def default_config() -> dict:
    return deepcopy(DEFAULT_CONFIG)


def ppath(config: dict, key: str, fallback: str) -> Path:
    name = config.get("paths", {}).get(key, fallback)
    base = RUNTIME_DIR if IS_VERCEL and key in _RUNTIME_PATH_KEYS else PROJECT_DIR
    return base / name


def _normalized_csv_headers(fieldnames):
    headers = []
    used = {}
    for index, name in enumerate(fieldnames or []):
        normalized = str(name).strip().lower().replace(" ", "_")
        normalized = {"課": "lesson", "文法": "grammar"}.get(
            normalized, normalized
        )
        normalized = normalized or f"column_{index + 1}"
        count = used.get(normalized, 0) + 1
        used[normalized] = count
        if count > 1:
            normalized = f"{normalized}_{count}"
        headers.append(normalized)
    return headers


def _build_runtime_file(target: Path, builder) -> None:
    """Publish a complete runtime database and never retain partial output."""
    temporary = target.with_name(f".{target.name}.building")
    if temporary.exists():
        temporary.unlink()
    try:
        builder(temporary)
        temporary.replace(target)
    finally:
        if temporary.exists():
            temporary.unlink()


def build_grammar_database(source_file: Path, database_file: Path) -> None:
    """Build the legacy grammar database without copying local learner data."""
    with source_file.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        raw_headers = next(reader)
        headers = _normalized_csv_headers(raw_headers)
        rows = [row + [""] * (len(headers) - len(row)) for row in reader]

    database_file.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(database_file) as conn:
        columns = ", ".join(f'"{name}" TEXT' for name in headers)
        conn.execute(f"CREATE TABLE grammar_tenses ({columns})")
        placeholders = ", ".join("?" for _ in headers)
        conn.executemany(
            f"INSERT INTO grammar_tenses VALUES ({placeholders})",
            [row[: len(headers)] for row in rows],
        )
        conn.execute(
            """
            CREATE TABLE user_logs (
                log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT,
                word_id INTEGER,
                is_correct INTEGER,
                response_time_sec REAL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
            """
        )


def build_question_database(source_file: Path, database_file: Path) -> None:
    """Build a clean question bank from the published CSV source."""
    with source_file.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    levels = {}
    question_rows = []
    for row in rows:
        label = str(row.get("level_label", "")).strip()
        match = re.search(r"Level\s*(\d+)", label, flags=re.IGNORECASE)
        level_id = int(match.group(1)) if match else int(
            float(row.get("difficulty_score") or 1)
        )
        difficulty = float(row.get("difficulty_score") or level_id)
        levels[level_id] = (label or f"Level {level_id}", difficulty)
        question_rows.append(
            (
                row.get("question_id", "").strip(),
                row.get("question_type", "").strip(),
                row.get("section", "").strip(),
                level_id,
                difficulty,
                row.get("question", "").strip(),
                row.get("option_a", "").strip(),
                row.get("option_b", "").strip(),
                row.get("option_c", "").strip(),
                row.get("option_d", "").strip(),
                row.get("correct_answer", "").strip(),
                row.get("explanation", "").strip(),
                row.get("target_feature", "").strip(),
                row.get("source_chapter", "").strip(),
            )
        )

    database_file.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(database_file) as conn:
        conn.executescript(
            """
            CREATE TABLE proficiency_levels (
                level_id INTEGER PRIMARY KEY,
                level_label TEXT NOT NULL,
                difficulty_score REAL NOT NULL
            );
            CREATE TABLE questions (
                question_id TEXT PRIMARY KEY,
                question_type TEXT NOT NULL DEFAULT '',
                section TEXT NOT NULL,
                level_id INTEGER NOT NULL,
                difficulty_score REAL NOT NULL,
                question TEXT NOT NULL,
                option_a TEXT NOT NULL,
                option_b TEXT NOT NULL,
                option_c TEXT NOT NULL,
                option_d TEXT NOT NULL,
                correct_answer TEXT NOT NULL,
                explanation TEXT NOT NULL,
                target_feature TEXT NOT NULL,
                source_chapter TEXT,
                FOREIGN KEY(level_id) REFERENCES proficiency_levels(level_id)
            );
            CREATE TABLE question_attempts (
                attempt_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                question_id TEXT NOT NULL REFERENCES questions(question_id),
                selected_answer TEXT NOT NULL,
                is_correct INTEGER NOT NULL,
                response_time_sec REAL NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE confucius_generated_assignments (
                user_id TEXT NOT NULL,
                word_id INTEGER NOT NULL,
                question_id TEXT NOT NULL UNIQUE,
                assigned_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (user_id, word_id),
                FOREIGN KEY (question_id) REFERENCES questions(question_id)
            );
            """
        )
        conn.executemany(
            "INSERT INTO proficiency_levels VALUES (?, ?, ?)",
            [
                (level_id, label, difficulty)
                for level_id, (label, difficulty) in sorted(levels.items())
            ],
        )
        conn.executemany(
            """
            INSERT INTO questions (
                question_id, question_type, section, level_id,
                difficulty_score, question, option_a, option_b, option_c,
                option_d, correct_answer, explanation, target_feature,
                source_chapter
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            question_rows,
        )
        conn.execute("CREATE INDEX idx_questions_level ON questions(level_id)")


def ensure_runtime_assets() -> None:
    """Create clean writable data files for a Vercel function instance."""
    if not IS_VERCEL:
        return
    with _RUNTIME_INIT_LOCK:
        RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
        config = default_config()
        vocab_db = ppath(config, "vocab_db", "bahasa_book1_2.db")
        grammar_db = ppath(config, "grammar_db", "bahasa_database.db")
        question_db = ppath(
            config, "question_db", "mandarin-questions-bank-4800.db"
        )

        if not vocab_db.is_file():
            from Build_Book1_2_DB import build_database

            _build_runtime_file(
                vocab_db,
                lambda temporary: build_database(
                    source_file=str(PROJECT_DIR / "Bahasa_Word.csv"),
                    db_file=str(temporary),
                ),
            )
        if not grammar_db.is_file():
            _build_runtime_file(
                grammar_db,
                lambda temporary: build_grammar_database(
                    PROJECT_DIR / "Bahasa_Tense.csv", temporary
                ),
            )
        if not question_db.is_file():
            _build_runtime_file(
                question_db,
                lambda temporary: build_question_database(
                    PROJECT_DIR / "mandarin-questions-bank-4800-v2.csv",
                    temporary,
                ),
            )


# ---------------------------------------------------------------------
# Brain lifecycle
# ---------------------------------------------------------------------

_BRAIN = None
_BRAIN_LOCK = threading.Lock()
_BRAIN_ERROR = None
_AUTO_TRAIN_LOCK = threading.Lock()
_AUTO_TRAIN_ACTIVE = False
_SESSION_LOCK = threading.Lock()
_SESSIONS = {}
_SESSION_TTL_SECONDS = 12 * 60 * 60
_HISTORY_SYNC_LOCK = threading.Lock()


def learner_usernames():
    return [f"user{number:03d}" for number in range(1, 11)]


def authenticate_account(username: str, password: str):
    """Authenticate local learner accounts and the administrator account."""
    username = str(username or "").strip()
    password = str(password or "")
    shared_learner_password = os.getenv("LEARNER_PASSWORD")
    learner_accounts = {
        learner_username: {
            "password": (
                os.getenv(f"{learner_username.upper()}_PASSWORD")
                or shared_learner_password
                or (None if IS_VERCEL else learner_username)
            ),
            "role": "learner",
        }
        for learner_username in learner_usernames()
    }
    accounts = {
        **learner_accounts,
        "admin": {
            "password": os.getenv("ADMIN_PASSWORD") or (
                None if IS_VERCEL else "admin"
            ),
            "role": "admin",
        },
    }
    account = accounts.get(username)
    if (
        account is None
        or account["password"] is None
        or not hmac.compare_digest(password, account["password"])
    ):
        return None
    return {"username": username, "role": account["role"]}


def create_session(account: dict) -> str:
    if IS_VERCEL:
        payload = json.dumps(
            {
                "username": account["username"],
                "role": account["role"],
                "expires_at": time.time() + _SESSION_TTL_SECONDS,
            },
            separators=(",", ":"),
        ).encode("utf-8")
        encoded = base64.urlsafe_b64encode(payload).rstrip(b"=").decode("ascii")
        signature = hmac.new(
            _session_secret(), encoded.encode("ascii"), hashlib.sha256
        ).hexdigest()
        return f"{encoded}.{signature}"

    token = secrets.token_urlsafe(32)
    with _SESSION_LOCK:
        _SESSIONS[token] = {
            **account,
            "expires_at": time.time() + _SESSION_TTL_SECONDS,
        }
    return token


def read_session(token: str):
    if not token:
        return None
    if IS_VERCEL:
        try:
            encoded, signature = token.rsplit(".", 1)
            expected = hmac.new(
                _session_secret(), encoded.encode("ascii"), hashlib.sha256
            ).hexdigest()
            if not hmac.compare_digest(signature, expected):
                return None
            padding = "=" * (-len(encoded) % 4)
            session = json.loads(
                base64.urlsafe_b64decode(encoded + padding).decode("utf-8")
            )
            if float(session.get("expires_at", 0)) <= time.time():
                return None
            return {
                "username": str(session["username"]),
                "role": str(session["role"]),
            }
        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            return None

    with _SESSION_LOCK:
        session = _SESSIONS.get(token)
        if session is None:
            return None
        if float(session.get("expires_at", 0)) <= time.time():
            _SESSIONS.pop(token, None)
            return None
        return {
            "username": session["username"],
            "role": session["role"],
        }


def delete_session(token: str) -> None:
    if not token:
        return
    if IS_VERCEL:
        # Stateless sessions are ended by clearing the browser cookie.
        return
    with _SESSION_LOCK:
        _SESSIONS.pop(token, None)


def _session_secret() -> bytes:
    value = (
        os.getenv("SESSION_SECRET")
        or os.getenv("ADMIN_PASSWORD")
        or "hanzi-zero-local-development-only"
    )
    return value.encode("utf-8")


def get_brain(force_reload=False):
    global _BRAIN, _BRAIN_ERROR

    with _BRAIN_LOCK:
        if _BRAIN is not None and not force_reload:
            return _BRAIN

        config = default_config()
        vocab_db = ppath(config, "vocab_db", "bahasa_book1_2.db")
        grammar_db = ppath(config, "grammar_db", "bahasa_database.db")
        model_file = ppath(config, "model_file", "confucius_model.joblib")

        try:
            from Brain import BahasaBrain

            _BRAIN = BahasaBrain(
                db_path=str(vocab_db),
                grammar_db_path=str(grammar_db),
                model_path=str(model_file),
            )
            _BRAIN_ERROR = None
            return _BRAIN
        except Exception as error:
            _BRAIN = None
            _BRAIN_ERROR = f"{type(error).__name__}: {error}"
            return None


# ---------------------------------------------------------------------
# Database helpers
# ---------------------------------------------------------------------

def connect(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    return conn


def table_exists(conn, table_name: str) -> bool:
    row = conn.execute(
        """
        SELECT 1
        FROM sqlite_master
        WHERE type='table' AND name=?
        """,
        (table_name,),
    ).fetchone()
    return row is not None


def get_words_columns(conn) -> set[str]:
    return {
        row["name"]
        for row in conn.execute("PRAGMA table_info(words)").fetchall()
    }


def supabase_configured() -> bool:
    return bool(
        os.getenv("SUPABASE_URL", "").strip()
        and (
            os.getenv("SUPABASE_SECRET_KEY", "").strip()
            or os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
        )
    )


def _require_durable_history() -> None:
    if IS_VERCEL and not supabase_configured():
        raise RuntimeError(
            "Learner history is not configured. Add SUPABASE_URL and "
            "SUPABASE_SECRET_KEY to the Vercel environment."
        )


def _supabase_request(method: str, table: str, *, payload=None, headers=None):
    base_url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    secret_key = os.getenv("SUPABASE_SECRET_KEY", "").strip()
    legacy_service_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    api_key = secret_key or legacy_service_key
    if not base_url or not api_key:
        raise RuntimeError("Supabase learner-history credentials are missing.")

    request_headers = {
        "apikey": api_key,
        "Content-Type": "application/json",
        **(headers or {}),
    }
    if legacy_service_key and not secret_key:
        request_headers["Authorization"] = f"Bearer {legacy_service_key}"
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url}/rest/v1/{table}",
        data=body,
        headers=request_headers,
        method=method,
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            raw = response.read()
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Supabase {table} request failed ({error.code}): {detail}"
        ) from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"Could not reach Supabase: {error.reason}") from error
    return json.loads(raw.decode("utf-8")) if raw else None


def _supabase_fetch_rows(table: str, columns: str) -> list[dict]:
    page_size = 1000
    offset = 0
    rows = []
    while True:
        query = urlencode({"select": columns, "order": "attempted_at.asc,id.asc"})
        page = _supabase_request(
            "GET",
            f"{table}?{query}",
            headers={"Range": f"{offset}-{offset + page_size - 1}"},
        ) or []
        rows.extend(page)
        if len(page) < page_size:
            return rows
        offset += page_size


def _supabase_insert(table: str, payload: dict) -> None:
    _supabase_request(
        "POST",
        table,
        payload=payload,
        headers={"Prefer": "return=minimal"},
    )


def sync_durable_history(config: dict, *, questions=True) -> None:
    """Hydrate this function's SQLite files from durable Supabase data."""
    if not supabase_configured():
        return
    with _HISTORY_SYNC_LOCK:
        _sync_durable_history_unlocked(config, questions=questions)


def _sync_durable_history_unlocked(config: dict, *, questions=True) -> None:

    vocab_rows = _supabase_fetch_rows(
        "user_attempts",
        "id,user_id,word_id,is_correct,response_time_sec,quiz_type,attempted_at",
    )
    vocab_db = ppath(config, "vocab_db", "bahasa_book1_2.db")
    conn = connect(vocab_db)
    try:
        cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(user_logs)").fetchall()
        }
        time_col = "created_at" if "created_at" in cols else "timestamp"
        conn.execute("DELETE FROM user_logs")
        conn.executemany(
            f"""
            INSERT INTO user_logs
                (user_id, word_id, is_correct, response_time_sec, quiz_type, {time_col})
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    row["user_id"], int(row["word_id"]), int(row["is_correct"]),
                    float(row.get("response_time_sec") or 0.0),
                    row.get("quiz_type") or "web", row["attempted_at"],
                )
                for row in vocab_rows
            ],
        )
        conn.commit()
    finally:
        conn.close()

    if not questions:
        return

    question_rows = _supabase_fetch_rows(
        "question_attempts",
        "id,user_id,question_id,selected_answer,is_correct,response_time_sec,attempted_at",
    )
    question_db = ppath(config, "question_db", "mandarin-questions-bank-4800.db")
    conn = connect(question_db)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS question_attempts (
                attempt_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                question_id TEXT NOT NULL,
                selected_answer TEXT NOT NULL,
                is_correct INTEGER NOT NULL,
                response_time_sec REAL NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute("DELETE FROM question_attempts")
        conn.executemany(
            """
            INSERT INTO question_attempts
                (user_id, question_id, selected_answer, is_correct,
                 response_time_sec, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    row["user_id"], row["question_id"], row["selected_answer"],
                    int(row["is_correct"]),
                    float(row.get("response_time_sec") or 0.0),
                    row["attempted_at"],
                )
                for row in question_rows
            ],
        )
        conn.commit()
    finally:
        conn.close()


def users_payload(config: dict):
    roster = learner_usernames()
    sync_durable_history(config, questions=False)
    db = ppath(config, "vocab_db", "bahasa_book1_2.db")
    if not db.exists():
        return [
            {
                "user_id": user_id,
                "attempts": 0,
                "accuracy": 0.0,
                "average_response_time": None,
            }
            for user_id in roster
        ]

    conn = connect(db)
    try:
        if not table_exists(conn, "user_logs"):
            return [
                {
                    "user_id": user_id,
                    "attempts": 0,
                    "accuracy": 0.0,
                    "average_response_time": None,
                }
                for user_id in roster
            ]
        rows = conn.execute(
            """
            SELECT user_id, COUNT(*) AS attempts,
                   AVG(is_correct) AS accuracy,
                   AVG(response_time_sec) AS average_response_time
            FROM user_logs
            GROUP BY user_id
            ORDER BY user_id
            """
        ).fetchall()

        stats = {row["user_id"]: row for row in rows}
        return [
            {
                "user_id": user_id,
                "attempts": int((stats.get(user_id) or {})["attempts"] or 0)
                if user_id in stats else 0,
                "accuracy": float((stats.get(user_id) or {})["accuracy"] or 0.0)
                if user_id in stats else 0.0,
                "average_response_time": (
                    float(stats[user_id]["average_response_time"])
                    if user_id in stats
                    and stats[user_id]["average_response_time"] is not None
                    else None
                ),
            }
            for user_id in roster
        ]
    finally:
        conn.close()


def available_books(config: dict):
    db = ppath(config, "vocab_db", "bahasa_book1_2.db")
    if not db.exists():
        return []

    conn = connect(db)
    try:
        if table_exists(conn, "books"):
            return [
                {"book": int(row["book_id"]), "name": row["book_name"]}
                for row in conn.execute(
                    "SELECT book_id, book_name FROM books ORDER BY book_id"
                ).fetchall()
            ]

        cols = get_words_columns(conn)
        if "book" in cols:
            return [
                {"book": int(row["book"]), "name": f"Book {row['book']}"}
                for row in conn.execute(
                    "SELECT DISTINCT book FROM words WHERE book IS NOT NULL ORDER BY book"
                ).fetchall()
            ]

        return []
    finally:
        conn.close()


def available_chapters(config: dict, book=None):
    db = ppath(config, "vocab_db", "bahasa_book1_2.db")
    if not db.exists():
        return []

    conn = connect(db)
    try:
        if table_exists(conn, "chapters"):
            params = []
            where = []
            if book not in (None, "", "all"):
                where.append("book = ?")
                params.append(int(book))
            where_sql = f" WHERE {' AND '.join(where)}" if where else ""
            rows = conn.execute(
                f"SELECT chapter, display_name FROM chapters{where_sql} ORDER BY book, chapter",
                params,
            ).fetchall()
            return [
                {"chapter": int(row["chapter"]), "display_name": row["display_name"]}
                for row in rows
            ]

        cols = get_words_columns(conn)
        params = []
        where = ["chapter IS NOT NULL"]

        if book not in (None, "", "all") and "book" in cols:
            where.append("book = ?")
            params.append(int(book))

        query = (
            "SELECT DISTINCT chapter FROM words WHERE "
            + " AND ".join(where)
            + " ORDER BY chapter"
        )
        return [
            {"chapter": int(row["chapter"]), "display_name": f"Chapter {row['chapter']}"}
            for row in conn.execute(query, params).fetchall()
        ]
    finally:
        conn.close()


def available_reading_materials(config: dict, book=None, chapter=None):
    db = ppath(config, "vocab_db", "bahasa_book1_2.db")
    if not db.exists():
        raise FileNotFoundError(f"Vocabulary DB not found: {db}")

    conn = connect(db)
    try:
        if not table_exists(conn, "reading_materials"):
            raise RuntimeError("reading_materials table was not found in the vocabulary database.")

        params = []
        where = ["reading_material IS NOT NULL", "TRIM(reading_material) != ''"]
        if book not in (None, "", "all"):
            where.append("book = ?")
            params.append(int(book))
        if chapter not in (None, "", "all"):
            where.append("chapter = ?")
            params.append(int(chapter))

        rows = conn.execute(
            f"""
            SELECT MIN(reading_id) AS reading_id, book, chapter,
                   reading_material, pinyin_version
            FROM reading_materials
            WHERE {" AND ".join(where)}
            GROUP BY book, chapter, reading_material, pinyin_version
            ORDER BY book, chapter, MIN(reading_id)
            """,
            params,
        ).fetchall()
        materials = []
        for row in rows:
            material = {
                "reading_id": int(row["reading_id"]),
                "book": int(row["book"]),
                "chapter": int(row["chapter"]),
                "reading_material": row["reading_material"],
                "pinyin_version": row["pinyin_version"],
            }
            material["words"] = reading_material_words(conn, material)
            material["grammar"] = reading_material_grammar(config, material)
            materials.append(material)
        return materials
    finally:
        conn.close()


def reading_material_words(conn, material: dict):
    rows = conn.execute(
        """
        SELECT rowid AS word_id, words, meaning, pinyin, zhuyin
        FROM words
        WHERE book = ?
          AND chapter = ?
          AND words IS NOT NULL
          AND TRIM(words) != ''
          AND instr(?, words) > 0
        ORDER BY words
        """,
        (
            material["book"],
            material["chapter"],
            material["reading_material"],
        ),
    ).fetchall()
    return [
        {
            "word_id": int(row["word_id"]),
            "word": row["words"],
            "meaning": row["meaning"],
            "pinyin": row["pinyin"],
            "zhuyin": row["zhuyin"],
        }
        for row in rows
    ]


def chapter_words(conn, book: int, chapter: int):
    rows = conn.execute(
        """
        SELECT rowid AS word_id, words, meaning, pinyin, zhuyin
        FROM words
        WHERE book = ?
          AND chapter = ?
          AND words IS NOT NULL
          AND TRIM(words) != ''
        ORDER BY words
        """,
        (book, chapter),
    ).fetchall()
    return [
        {
            "word_id": int(row["word_id"]),
            "word": row["words"],
            "meaning": row["meaning"],
            "pinyin": row["pinyin"],
            "zhuyin": row["zhuyin"],
        }
        for row in rows
    ]


def available_chapter_study(config: dict, book=None, chapter=None):
    db = ppath(config, "vocab_db", "bahasa_book1_2.db")
    if not db.exists():
        raise FileNotFoundError(f"Vocabulary DB not found: {db}")

    conn = connect(db)
    try:
        cols = get_words_columns(conn)
        if "book" not in cols or "chapter" not in cols:
            raise RuntimeError("The vocabulary database must have book and chapter columns.")

        where = ["book IS NOT NULL", "chapter IS NOT NULL"]
        params = []
        if book not in (None, "", "all"):
            where.append("book = ?")
            params.append(int(book))
        if chapter not in (None, "", "all"):
            where.append("chapter = ?")
            params.append(int(chapter))

        rows = conn.execute(
            f"""
            SELECT DISTINCT book, chapter
            FROM words
            WHERE {" AND ".join(where)}
            ORDER BY book, chapter
            """,
            params,
        ).fetchall()
        chapters = []
        for row in rows:
            chapter_data = {
                "book": int(row["book"]),
                "chapter": int(row["chapter"]),
            }
            chapter_data["words"] = chapter_words(
                conn, chapter_data["book"], chapter_data["chapter"]
            )
            chapter_data["grammar"] = reading_material_grammar(
                config, chapter_data
            )
            chapters.append(chapter_data)
        return chapters
    finally:
        conn.close()


def reading_material_grammar(config: dict, material: dict):
    db = ppath(config, "grammar_db", "bahasa_database.db")
    if not db.exists():
        raise FileNotFoundError(f"Grammar DB not found: {db}")

    conn = connect(db)
    try:
        if not table_exists(conn, "grammar_tenses"):
            raise RuntimeError("grammar_tenses table was not found in the grammar database.")

        rows = conn.execute(
            """
            SELECT rowid AS grammar_id, book, lesson, grammar, notes, extra_notes
            FROM grammar_tenses
            ORDER BY rowid
            """
        ).fetchall()
        active_book = None
        active_lesson = None
        grammar = []
        for row in rows:
            raw_book = str(row["book"] or "").strip()
            raw_lesson = str(row["lesson"] or "").strip()
            if raw_book:
                next_book = int(raw_book)
                if next_book != active_book:
                    active_lesson = None
                active_book = next_book
            if raw_lesson:
                active_lesson = int(raw_lesson)
            if (
                active_book == material["book"]
                and active_lesson == material["chapter"]
                and row["grammar"]
            ):
                grammar.append(
                    {
                        "grammar_id": int(row["grammar_id"]),
                        "grammar": row["grammar"],
                        "notes": row["notes"],
                        "extra_notes": row["extra_notes"],
                    }
                )
        return grammar
    finally:
        conn.close()


def make_material_question(config: dict, reading_id):
    db = ppath(config, "vocab_db", "bahasa_book1_2.db")
    if not db.exists():
        raise FileNotFoundError(f"Vocabulary DB not found: {db}")

    conn = connect(db)
    try:
        if not table_exists(conn, "reading_materials"):
            raise RuntimeError("reading_materials table was not found in the vocabulary database.")

        material = conn.execute(
            """
            SELECT book, chapter, reading_material, pinyin_version
            FROM reading_materials
            WHERE reading_id = ?
            """,
            (int(reading_id),),
        ).fetchone()
        if material is None:
            raise ValueError("Reading material was not found.")

        word = conn.execute(
            """
            SELECT w.rowid AS word_id, w.words, w.meaning, w.pinyin
            FROM reading_materials rm
            JOIN words w ON w.rowid = rm.source_word_id
            WHERE rm.book = ?
              AND rm.chapter = ?
              AND rm.reading_material = ?
              AND rm.pinyin_version IS ?
              AND w.meaning IS NOT NULL
              AND TRIM(w.meaning) != ''
            ORDER BY RANDOM()
            LIMIT 1
            """,
            (
                material["book"],
                material["chapter"],
                material["reading_material"],
                material["pinyin_version"],
            ),
        ).fetchone()
        if word is None:
            raise RuntimeError("No linked vocabulary with a meaning was found for this reading material.")

        wrong_rows = conn.execute(
            """
            SELECT DISTINCT meaning
            FROM words
            WHERE rowid != ?
              AND meaning IS NOT NULL
              AND TRIM(meaning) != ''
              AND meaning != ?
            ORDER BY RANDOM()
            LIMIT 3
            """,
            (word["word_id"], word["meaning"]),
        ).fetchall()
        if len(wrong_rows) < 3:
            raise RuntimeError("Not enough distinct vocabulary meanings to create a quiz.")

        options = [row["meaning"] for row in wrong_rows] + [word["meaning"]]
        random.shuffle(options)
        return {
            "word_id": int(word["word_id"]),
            "word": word["words"],
            "pinyin": word["pinyin"],
            "reading_material": material["reading_material"],
            "correct_answer": word["meaning"],
            "options": options,
            "quiz_type": "material",
        }
    finally:
        conn.close()


def make_vocab_question(config: dict, book=None, chapter=None, quiz_type="meaning"):
    db = ppath(config, "vocab_db", "bahasa_book1_2.db")
    if not db.exists():
        raise FileNotFoundError(f"Vocabulary DB not found: {db}")

    conn = connect(db)
    try:
        cols = get_words_columns(conn)

        where = ["words IS NOT NULL", "meaning IS NOT NULL", "pinyin IS NOT NULL"]
        params = []

        if book not in (None, "", "all") and "book" in cols:
            where.append("book = ?")
            params.append(int(book))

        if chapter not in (None, "", "all"):
            where.append("chapter = ?")
            params.append(int(chapter))

        row = conn.execute(
            f"""
            SELECT rowid AS word_id, words, meaning, pinyin, chapter
                   {", book" if "book" in cols else ""}
            FROM words
            WHERE {" AND ".join(where)}
            ORDER BY RANDOM()
            LIMIT 1
            """,
            params,
        ).fetchone()

        if not row:
            return None

        column = "meaning" if quiz_type == "meaning" else "pinyin"
        correct = row[column]

        wrong_rows = conn.execute(
            f"""
            SELECT DISTINCT {column}
            FROM words
            WHERE rowid != ?
              AND {column} IS NOT NULL
              AND {column} != ?
            ORDER BY RANDOM()
            LIMIT 3
            """,
            (row["word_id"], correct),
        ).fetchall()

        wrong = [r[column] for r in wrong_rows]
        if len(wrong) < 3:
            return None

        options = wrong + [correct]
        random.shuffle(options)

        result = {
            "word_id": int(row["word_id"]),
            "word": row["words"],
            "meaning": row["meaning"],
            # Pinyin is a useful clue when guessing meaning, but it is the
            # answer itself in the Pinyin game and must not be revealed.
            "pinyin": row["pinyin"] if quiz_type == "meaning" else None,
            "chapter": row["chapter"],
            "quiz_type": quiz_type,
            "correct_answer": correct,
            "options": options,
        }

        if "book" in cols:
            result["book"] = row["book"]

        return result
    finally:
        conn.close()


def make_adaptive_question(config: dict, user_id: str, book=None, chapter=None):
    sync_durable_history(config, questions=False)
    brain = get_brain()
    if brain is None:
        raise RuntimeError(_BRAIN_ERROR or "Brain unavailable")

    selected = brain.choose_next_word(
        user_id,
        book=None if book in (None, "", "all") else int(book),
        chapter=None if chapter in (None, "", "all") else int(chapter),
        selection_settings=config.get("adaptive_learning", {}),
    )

    if selected is None:
        return None

    db = ppath(config, "vocab_db", "bahasa_book1_2.db")
    conn = connect(db)
    try:
        rows = conn.execute(
            """
            SELECT DISTINCT meaning
            FROM words
            WHERE rowid != ?
              AND meaning IS NOT NULL
              AND meaning != ?
            ORDER BY RANDOM()
            LIMIT 3
            """,
            (selected["word_id"], selected["meaning"]),
        ).fetchall()
    finally:
        conn.close()

    wrong = [row["meaning"] for row in rows]
    if len(wrong) < 3:
        return None

    options = wrong + [selected["meaning"]]
    random.shuffle(options)

    return {
        "word_id": int(selected["word_id"]),
        "word": selected["word"],
        "meaning": selected["meaning"],
        "pinyin": selected.get("pinyin"),
        "chapter": selected.get("chapter"),
        "book": selected.get("book"),
        "mastery": selected.get("mastery"),
        "success_probability": selected.get("success_probability"),
        "priority": selected.get("priority"),
        "practice_focus": selected.get("practice_focus"),
        "practice_reason": selected.get("practice_reason"),
        "selection_source": selected.get("selection_source"),
        "model_ready": bool(getattr(brain, "model_ready", False)),
        "quiz_type": "adaptive",
        "correct_answer": selected["meaning"],
        "options": options,
    }


def question_bank_levels(config: dict):
    db = ppath(config, "question_db", "mandarin-questions-bank-4800.db")
    if not db.is_file():
        raise FileNotFoundError(f"Question bank not found: {db}")

    conn = connect(db)
    try:
        if not table_exists(conn, "proficiency_levels"):
            raise RuntimeError("proficiency_levels table was not found.")
        levels = [
            dict(row)
            for row in conn.execute(
                """
                SELECT level_id, level_label, difficulty_score
                FROM proficiency_levels
                ORDER BY level_id
                """
            ).fetchall()
        ]
        sections = [
            row["section"]
            for row in conn.execute(
                """
                SELECT DISTINCT section
                FROM questions
                WHERE COALESCE(question_type, '') != 'Confucius Generated'
                ORDER BY section
                """
            ).fetchall()
        ]
        chapters = [
            row["source_chapter"]
            for row in conn.execute(
                """
                SELECT DISTINCT source_chapter
                FROM questions
                WHERE source_chapter IS NOT NULL
                  AND COALESCE(question_type, '') != 'Confucius Generated'
                ORDER BY source_chapter
                """
            ).fetchall()
        ]
        return {"levels": levels, "sections": sections, "chapters": chapters}
    finally:
        conn.close()


def make_knowledge_question(config: dict, level_id=None, section=None, chapter=None):
    db = ppath(config, "question_db", "mandarin-questions-bank-4800.db")
    if not db.is_file():
        raise FileNotFoundError(f"Question bank not found: {db}")

    where = []
    params = []
    where.append("COALESCE(question_type, '') != 'Confucius Generated'")
    if level_id not in (None, "", "all"):
        where.append("level_id = ?")
        params.append(int(level_id))
    if section not in (None, "", "all"):
        where.append("section = ?")
        params.append(section)
    if chapter not in (None, "", "all"):
        where.append("source_chapter = ?")
        params.append(chapter)


    conn = connect(db)
    try:
        if not table_exists(conn, "questions"):
            raise RuntimeError("questions table was not found.")
        query = """
            SELECT question_id, question_type, section, level_id, difficulty_score, question,
                   option_a, option_b, option_c, option_d, target_feature,
                   source_chapter
            FROM questions
        """
        if where:
            query += " WHERE " + " AND ".join(where)
        query += " ORDER BY RANDOM() LIMIT 1"
        row = conn.execute(query, params).fetchone()
        if row is None:
            return None
        return {
            "question_id": row["question_id"],
            "question_type": row["question_type"],
            "section": row["section"],
            "level_id": int(row["level_id"]),
            "difficulty_score": float(row["difficulty_score"]),
            "question": row["question"],
            "options": [
                {"key": key, "text": row[column]}
                for key, column in (
                    ("A", "option_a"),
                    ("B", "option_b"),
                    ("C", "option_c"),
                    ("D", "option_d"),
                )
            ],
            "target_feature": row["target_feature"],
            "source_chapter": row["source_chapter"],
        }
    finally:
        conn.close()


def get_post_test_data(config: dict = None):
    import csv

    csv_path = PROJECT_DIR / "Post test.csv"
    readings = {}
    questions = []
    if not csv_path.is_file():
        return {"readings": readings, "questions": questions}

    with open(csv_path, encoding="utf-8") as f:
        reader = csv.reader(f)
        rows = list(reader)

    for r in rows[1:]:
        if not r or not any(r):
            continue
        sec = r[0].strip() if len(r) > 0 else ""
        num = r[1].strip() if len(r) > 1 else ""
        q_text = r[2].strip() if len(r) > 2 else ""

        if sec.startswith("Reading Section"):
            continue
        if sec.startswith("Reading"):
            text = q_text
            if text.startswith("Traditional:"):
                text = text[len("Traditional:"):].strip()
            readings[sec] = text
            continue
        if num.isdigit():
            q_item = {
                "section": sec,
                "number": int(num),
                "question": q_text,
                "options": [
                    {"key": "A", "text": r[3].strip() if len(r) > 3 else ""},
                    {"key": "B", "text": r[4].strip() if len(r) > 4 else ""},
                    {"key": "C", "text": r[5].strip() if len(r) > 5 else ""},
                    {"key": "D", "text": r[6].strip() if len(r) > 6 else ""},
                ],
                "correct_answer": r[7].strip() if len(r) > 7 else "",
            }
            if sec == "C":
                q_item["reading_key"] = "Reading 1"
            elif sec == "D":
                q_item["reading_key"] = "Reading 2"
            questions.append(q_item)

    return {"readings": readings, "questions": questions}


def log_knowledge_attempt(config: dict, payload: dict):
    user_id = str(payload.get("user_id", "")).strip()
    question_id = str(payload.get("question_id", "")).strip()
    answer = str(payload.get("answer", "")).strip().upper()
    response_time = float(payload.get("response_time_sec", 0.0))
    if not user_id:
        raise ValueError("user_id is required")
    if not question_id:
        raise ValueError("question_id is required")
    if answer not in {"A", "B", "C", "D"}:
        raise ValueError("answer must be A, B, C, or D")
    if not 0 <= response_time <= 86400:
        raise ValueError("response_time_sec must be between 0 and 86400")

    db = ppath(config, "question_db", "mandarin-questions-bank-4800.db")
    if not db.is_file():
        raise FileNotFoundError(f"Question bank not found: {db}")

    conn = connect(db)
    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS question_attempts (
                attempt_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                question_id TEXT NOT NULL REFERENCES questions(question_id),
                selected_answer TEXT NOT NULL CHECK (selected_answer IN ('A', 'B', 'C', 'D')),
                is_correct INTEGER NOT NULL CHECK (is_correct IN (0, 1)),
                response_time_sec REAL NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)
        row = conn.execute(
            """
            SELECT correct_answer, explanation, target_feature, level_id
            FROM questions
            WHERE question_id = ?
            """,
            (question_id,),
        ).fetchone()
        if row is None:
            raise ValueError("Question was not found in the question bank.")
        correct = answer == row["correct_answer"]
        _require_durable_history()
        if supabase_configured():
            _supabase_insert(
                "question_attempts",
                {
                    "user_id": user_id,
                    "question_id": question_id,
                    "selected_answer": answer,
                    "is_correct": correct,
                    "response_time_sec": response_time,
                },
            )
        conn.execute(
            """
            INSERT INTO question_attempts
                (user_id, question_id, selected_answer, is_correct, response_time_sec)
            VALUES (?, ?, ?, ?, ?)
            """,
            (user_id, question_id, answer, int(correct), response_time),
        )
        conn.commit()
        return {
            "is_correct": correct,
            "correct_answer": row["correct_answer"],
            "explanation": row["explanation"],
            "target_feature": row["target_feature"],
            "level_id": int(row["level_id"]),
        }
    finally:
        conn.close()


def log_attempt(config: dict, payload: dict):
    brain = get_brain()

    user_id = str(payload.get("user_id", "")).strip()
    word_id = payload.get("word_id")
    is_correct = bool(payload.get("is_correct"))
    response_time = float(payload.get("response_time_sec", 0.0))
    quiz_type = str(payload.get("quiz_type", "web"))

    if not user_id:
        raise ValueError("user_id is required")
    if word_id is None:
        raise ValueError("word_id is required")

    _require_durable_history()
    if supabase_configured():
        _supabase_insert(
            "user_attempts",
            {
                "user_id": user_id,
                "word_id": int(word_id),
                "is_correct": is_correct,
                "response_time_sec": response_time,
                "quiz_type": quiz_type,
            },
        )

    if brain is not None:
        brain.log_attempt(
            user_id=user_id,
            word_id=int(word_id),
            is_correct=is_correct,
            response_time_sec=response_time,
            quiz_type=quiz_type,
        )
        return

    # Fallback direct DB insert.
    db = ppath(config, "vocab_db", "bahasa_book1_2.db")
    conn = connect(db)
    try:
        cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(user_logs)").fetchall()
        }

        if "quiz_type" in cols:
            conn.execute(
                """
                INSERT INTO user_logs
                (user_id, word_id, is_correct, response_time_sec, quiz_type)
                VALUES (?, ?, ?, ?, ?)
                """,
                (user_id, int(word_id), int(is_correct), response_time, quiz_type),
            )
        else:
            conn.execute(
                """
                INSERT INTO user_logs
                (user_id, word_id, is_correct, response_time_sec)
                VALUES (?, ?, ?, ?)
                """,
                (user_id, int(word_id), int(is_correct), response_time),
            )
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------

def run_trainer(config: dict, payload: dict):
    sync_durable_history(config)
    trainer = ppath(config, "trainer_file", "AI_Trainer.py")
    if not trainer.exists():
        raise FileNotFoundError(f"Trainer not found: {trainer}")

    user_id = str(
        payload.get(
            "user_id",
            config.get("app", {}).get("default_user_id", "user001"),
        )
    ).strip()

    mode = payload.get("mode", config.get("training", {}).get("mode", "auto"))
    llm_report = bool(
        payload.get(
            "llm_report",
            config.get("training", {}).get("llm_report", True),
        )
    )
    min_new = int(
        payload.get(
            "min_new_attempts",
            config.get("training", {}).get("min_new_attempts", 20),
        )
    )

    command = [
        sys.executable,
        str(trainer),
        "--user",
        user_id,
        "--db",
        str(ppath(config, "vocab_db", "bahasa_book1_2.db")),
        "--question-db",
        str(ppath(config, "question_db", "mandarin-questions-bank-4800.db")),
        "--model-path",
        str(ppath(config, "model_file", "confucius_model.joblib")),
        "--meta-path",
        str(ppath(config, "training_meta", "confucius_training_meta.json")),
        "--report-path",
        str(ppath(config, "llm_report", "confucius_llm_training_report.txt")),
        "--env",
        str(ppath(config, "env_file", ".env")),
        "--mode",
        mode,
        "--min-new-attempts",
        str(min_new),
        "--non-interactive",
    ]

    import_file = payload.get("import_file")
    if import_file:
        import_path = Path(import_file).expanduser()
        if not import_path.is_absolute():
            import_path = PROJECT_DIR / import_path
        command.extend(["--import-file", str(import_path)])

    if llm_report:
        command.append("--llm-report")

    # Vercel exposes bundled dependencies through entries added to sys.path.
    # A child Python process does not reliably inherit those entries unless
    # they are explicitly passed through PYTHONPATH.
    process_env = os.environ.copy()
    inherited_pythonpath = process_env.get("PYTHONPATH", "").split(os.pathsep)
    python_paths = list(dict.fromkeys(
        str(path) for path in [*sys.path, *inherited_pythonpath] if path
    ))
    process_env["PYTHONPATH"] = os.pathsep.join(python_paths)

    proc = subprocess.run(
        command,
        cwd=str(PROJECT_DIR),
        text=True,
        capture_output=True,
        env=process_env,
    )

    if proc.returncode == 0:
        brain = get_brain()
        if brain is not None:
            reload_fn = getattr(brain, "reload_confucius_model", None)
            if callable(reload_fn):
                try:
                    reload_fn(silent=True)
                except TypeError:
                    reload_fn()
            else:
                brain.load_confucius_model(silent=True)

    return {
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "command": command,
    }


def new_attempts_since_training(config: dict, user_id: str) -> int:
    sync_durable_history(config, questions=False)
    db = ppath(config, "vocab_db", "bahasa_book1_2.db")
    if not db.exists():
        raise FileNotFoundError(f"Vocabulary DB not found: {db}")

    metadata_path = ppath(config, "training_meta", "confucius_training_meta.json")
    latest_log_id = 0
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not isinstance(metadata, dict):
            raise ValueError(f"Training metadata must be a JSON object: {metadata_path}")
        latest_log_id = int(metadata.get("latest_log_id", 0) or 0)

    conn = connect(db)
    try:
        if not table_exists(conn, "user_logs"):
            raise RuntimeError("user_logs table was not found in the vocabulary database.")
        row = conn.execute(
            "SELECT COUNT(*) AS attempts FROM user_logs WHERE user_id = ? AND log_id > ?",
            (user_id, latest_log_id),
        ).fetchone()
        return int(row["attempts"])
    finally:
        conn.close()


def _auto_train_worker(config: dict, user_id: str, min_new_attempts: int) -> None:
    global _AUTO_TRAIN_ACTIVE

    try:
        pending = new_attempts_since_training(config, user_id)
        if pending < min_new_attempts:
            return

        print(
            f"[training] Auto-training Confucius for {user_id}: "
            f"{pending} new attempts."
        )
        result = run_trainer(
            config,
            {
                "user_id": user_id,
                "mode": "auto",
                "llm_report": False,
                "min_new_attempts": min_new_attempts,
            },
        )
        if result["stdout"]:
            print(result["stdout"], end="")
        if result["stderr"]:
            print(result["stderr"], file=sys.stderr, end="")
        if result["returncode"] != 0:
            print(f"[training] Auto-training failed with code {result['returncode']}.")
    except Exception:
        traceback.print_exc()
    finally:
        with _AUTO_TRAIN_LOCK:
            _AUTO_TRAIN_ACTIVE = False


def schedule_auto_training(config: dict, user_id: str) -> bool:
    global _AUTO_TRAIN_ACTIVE

    min_new_attempts = int(config.get("training", {}).get("min_new_attempts", 20))
    if min_new_attempts < 1:
        raise ValueError("Automatic training threshold must be at least one attempt.")

    with _AUTO_TRAIN_LOCK:
        if _AUTO_TRAIN_ACTIVE:
            return False
        pending = new_attempts_since_training(config, user_id)
        if pending < min_new_attempts:
            return False
        _AUTO_TRAIN_ACTIVE = True

    worker = threading.Thread(
        target=_auto_train_worker,
        args=(config, user_id, min_new_attempts),
        name="confucius-auto-training",
        daemon=True,
    )
    try:
        worker.start()
    except Exception:
        with _AUTO_TRAIN_LOCK:
            _AUTO_TRAIN_ACTIVE = False
        raise
    return True


# ---------------------------------------------------------------------
# HTTP API
# ---------------------------------------------------------------------

class AppHandler(BaseHTTPRequestHandler):
    server_version = "ChineseLearningWeb/1.0"

    def log_message(self, fmt, *args):
        print("[web]", fmt % args)

    def _send_json(self, data, status=200, headers=None):
        body = json.dumps(
            data,
            ensure_ascii=False,
            default=str,
        ).encode("utf-8")

        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, content, mime, status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _body_json(self):
        length = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        if not raw:
            return {}
        return json.loads(raw.decode("utf-8"))

    def _query(self):
        return parse_qs(urlparse(self.path).query)

    def _fail(self, error, status=500):
        self._send_json(
            {
                "ok": False,
                "error": str(error),
                "type": type(error).__name__,
            },
            status=status,
        )

    def _session_token(self):
        cookie = SimpleCookie()
        cookie.load(self.headers.get("Cookie", ""))
        morsel = cookie.get("bb_session")
        return morsel.value if morsel is not None else ""

    def _current_session(self):
        return read_session(self._session_token())

    def _require_session(self, admin=False):
        session = self._current_session()
        if session is None:
            self._send_json(
                {"ok": False, "error": "Please sign in to continue."},
                status=401,
            )
            return None
        if admin and session["role"] != "admin":
            self._send_json(
                {"ok": False, "error": "Administrator access is required."},
                status=403,
            )
            return None
        return session

    @staticmethod
    def _authorized_user(session, requested=None):
        if session["role"] == "learner":
            return session["username"]
        requested = str(requested or "").strip()
        return requested or session["username"]

    def do_GET(self):
        try:
            parsed = urlparse(self.path)
            path = parsed.path
            config = default_config()
            query = parse_qs(parsed.query)

            if path in ("/", "/app_config.html"):
                if not HTML_FILE.exists():
                    raise FileNotFoundError(f"HTML file not found: {HTML_FILE}")
                self._send_bytes(
                    HTML_FILE.read_bytes(),
                    "text/html; charset=utf-8",
                )
                return

            if path == "/favicon.ico":
                svg_icon = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><text y=".9em" font-size="90">🎋</text></svg>'
                self._send_bytes(svg_icon.encode("utf-8"), "image/svg+xml; charset=utf-8")
                return

            if path == "/api/session":
                session = self._current_session()
                self._send_json(
                    {
                        "ok": True,
                        "authenticated": session is not None,
                        "session": session,
                    }
                )
                return

            session = self._require_session()
            if session is None:
                return

            if path == "/api/status":
                brain = get_brain()
                self._send_json(
                    {
                        "ok": True,
                        "app": config.get("app", {}),
                        "learner_history": {
                            "store": "supabase" if supabase_configured() else "sqlite",
                            "durable": supabase_configured() or not IS_VERCEL,
                        },
                        "main": {
                            "available": MAIN_FILE.is_file(),
                            "path": str(MAIN_FILE),
                        },
                        "brain_ready": brain is not None,
                        "brain_error": _BRAIN_ERROR,
                        "gemini_ready": (
                            bool(getattr(brain, "gemini_api_ready", False))
                            if brain is not None
                            else False
                        ),
                        "gemini_model": (
                            getattr(brain, "gemini_model", None)
                            if brain is not None
                            else config.get("gemini", {}).get("model")
                        ),
                        "gemini_error": (
                            getattr(brain, "gemini_last_error", None)
                            if brain is not None
                            else None
                        ),
                        "model_ready": (
                            bool(getattr(brain, "model_ready", False))
                            if brain is not None
                            else False
                        ),
                        "databases": {
                            "grammar": {
                                "path": str(ppath(config, "grammar_db", "bahasa_database.db")),
                                "available": ppath(config, "grammar_db", "bahasa_database.db").is_file(),
                            },
                            "vocabulary": {
                                "path": str(ppath(config, "vocab_db", "bahasa_book1_2.db")),
                                "available": ppath(config, "vocab_db", "bahasa_book1_2.db").is_file(),
                            },
                            "questions": {
                                "path": str(ppath(config, "question_db", "mandarin-questions-bank-4800.db")),
                                "available": ppath(config, "question_db", "mandarin-questions-bank-4800.db").is_file(),
                            },
                        },
                        "paths": {
                            key: str(ppath(config, key, fallback))
                            for key, fallback in {
                                "grammar_db": "bahasa_database.db",
                                "vocab_db": "bahasa_book1_2.db",
                                "question_db": "mandarin-questions-bank-4800.db",
                                "model_file": "confucius_model.joblib",
                                "trainer_file": "AI_Trainer.py",
                            }.items()
                        },
                    }
                )
                return

            if path == "/api/users":
                users = users_payload(config)
                if session["role"] == "learner":
                    users = [
                        user for user in users
                        if user["user_id"] == session["username"]
                    ]
                self._send_json({"ok": True, "users": users})
                return

            if path == "/api/books":
                self._send_json({"ok": True, "books": available_books(config)})
                return

            if path == "/api/chapters":
                book = query.get("book", [None])[0]
                self._send_json(
                    {
                        "ok": True,
                        "chapters": available_chapters(config, book),
                    }
                )
                return

            if path == "/api/reading-materials":
                book = query.get("book", [None])[0]
                chapter = query.get("chapter", [None])[0]
                materials = available_reading_materials(config, book, chapter)
                self._send_json(
                    {"ok": True, "materials": materials, "count": len(materials)}
                )
                return

            if path == "/api/chapter-study":
                book = query.get("book", [None])[0]
                chapter = query.get("chapter", [None])[0]
                chapters = available_chapter_study(config, book, chapter)
                self._send_json(
                    {"ok": True, "chapters": chapters, "count": len(chapters)}
                )
                return

            if path == "/api/material-question":
                reading_id = query.get("reading_id", [None])[0]
                if reading_id is None:
                    raise ValueError("reading_id is required.")
                question = make_material_question(config, reading_id)
                self._send_json({"ok": True, "question": question})
                return

            if path == "/api/vocab-question":
                book = query.get("book", [None])[0]
                chapter = query.get("chapter", [None])[0]
                quiz_type = query.get("type", ["meaning"])[0]

                q = make_vocab_question(config, book, chapter, quiz_type)
                self._send_json({"ok": True, "question": q})
                return

            if path == "/api/adaptive-question":
                requested_user_id = query.get(
                    "user_id",
                    [config.get("app", {}).get("default_user_id", "user001")],
                )[0]
                user_id = self._authorized_user(session, requested_user_id)
                book = query.get("book", [None])[0]
                chapter = query.get("chapter", [None])[0]
                q = make_adaptive_question(
                    config,
                    user_id=user_id,
                    book=book,
                    chapter=chapter,
                )
                self._send_json({"ok": True, "question": q})
                return

            if path == "/api/knowledge-levels":
                self._send_json({"ok": True, **question_bank_levels(config)})
                return

            if path == "/api/knowledge-question":
                level_id = query.get("level_id", [None])[0]
                section = query.get("section", [None])[0]
                chapter = query.get("chapter", [None])[0]
                question = make_knowledge_question(config, level_id, section, chapter)
                self._send_json({"ok": True, "question": question})
                return

            if path == "/api/confucius-question":
                requested_user_id = str(
                    query.get(
                        "user_id",
                        [config.get("app", {}).get("default_user_id", "user001")],
                    )[0]
                ).strip()
                user_id = self._authorized_user(session, requested_user_id)
                if not user_id:
                    raise ValueError("user_id is required")
                level_id = query.get("level_id", ["1"])[0]
                book = query.get("book", [None])[0]
                chapter = query.get("chapter", [None])[0]
                book = None if book in (None, "", "all") else int(book)
                chapter = (
                    None if chapter in (None, "", "all") else int(chapter)
                )
                brain = get_brain()
                if brain is None:
                    raise RuntimeError(_BRAIN_ERROR or "Brain unavailable")
                question = brain.generate_knowledge_question(
                    user_id=user_id,
                    question_db_path=ppath(
                        config, "question_db", "mandarin-questions-bank-4800.db"
                    ),
                    level_id=level_id,
                    book=book,
                    chapter=chapter,
                )
                self._send_json({"ok": True, "question": question})
                return

            if path == "/api/post-test":
                test_data = get_post_test_data(config)
                self._send_json({"ok": True, **test_data})
                return

            if path == "/api/profile":
                requested_user_id = query.get(
                    "user_id",
                    [config.get("app", {}).get("default_user_id", "user001")],
                )[0]
                user_id = self._authorized_user(session, requested_user_id)
                brain = get_brain()
                if brain is None:
                    raise RuntimeError(_BRAIN_ERROR or "Brain unavailable")
                profile = brain.confucius_profile(user_id)
                self._send_json({"ok": True, "profile": profile})
                return

            if path == "/api/ai/history":
                requested_user_id = str(
                    query.get(
                        "user_id",
                        [config.get("app", {}).get("default_user_id", "user001")],
                    )[0]
                ).strip()
                user_id = self._authorized_user(session, requested_user_id)
                if not user_id:
                    raise ValueError("user_id is required")
                brain = get_brain()
                if brain is None:
                    raise RuntimeError(_BRAIN_ERROR or "Brain unavailable")
                history = brain.get_buddy_history(user_id, limit=20)
                self._send_json(
                    {"ok": True, "user_id": user_id, "interactions": history}
                )
                return

            self._send_json({"ok": False, "error": "Not found"}, status=404)

        except Exception as error:
            traceback.print_exc()
            self._fail(error)

    def do_POST(self):
        try:
            parsed = urlparse(self.path)
            path = parsed.path
            config = default_config()
            payload = self._body_json()

            if path == "/api/login":
                account = authenticate_account(
                    payload.get("username"),
                    payload.get("password"),
                )
                if account is None:
                    self._send_json(
                        {"ok": False, "error": "Incorrect username or password."},
                        status=401,
                    )
                    return
                token = create_session(account)
                self._send_json(
                    {"ok": True, "session": account},
                    headers={
                        "Set-Cookie": (
                            f"bb_session={token}; Path=/; HttpOnly; "
                            f"SameSite=Strict; "
                            f"{'Secure; ' if IS_VERCEL else ''}"
                            f"Max-Age={_SESSION_TTL_SECONDS}"
                        )
                    },
                )
                return

            if path == "/api/logout":
                delete_session(self._session_token())
                self._send_json(
                    {"ok": True},
                    headers={
                        "Set-Cookie": (
                            "bb_session=; Path=/; HttpOnly; SameSite=Strict; "
                            f"{'Secure; ' if IS_VERCEL else ''}"
                            "Max-Age=0"
                        )
                    },
                )
                return

            session = self._require_session()
            if session is None:
                return
            if session["role"] == "learner":
                payload["user_id"] = session["username"]

            if path == "/api/log-attempt":
                log_attempt(config, payload)
                user_id = str(payload.get("user_id", "")).strip()
                scheduled = False
                auto_training_error = None
                try:
                    scheduled = schedule_auto_training(config, user_id)
                except Exception as error:
                    auto_training_error = f"{type(error).__name__}: {error}"
                    print(f"[training] Could not check auto-training threshold: {auto_training_error}")
                self._send_json(
                    {
                        "ok": True,
                        "auto_training_scheduled": scheduled,
                        "training_threshold": config["training"]["min_new_attempts"],
                        "auto_training_error": auto_training_error,
                    }
                )
                return

            if path == "/api/knowledge-answer":
                result = log_knowledge_attempt(config, payload)
                self._send_json({"ok": True, **result})
                return

            if path == "/api/gemini-test":
                if self._require_session(admin=True) is None:
                    return
                brain = get_brain()
                if brain is None:
                    raise RuntimeError(_BRAIN_ERROR or "Brain unavailable")
                connected = brain.test_gemini_connection()
                self._send_json(
                    {
                        "ok": connected,
                        "gemini_ready": connected,
                        "gemini_model": brain.gemini_model,
                        "error": brain.gemini_last_error,
                    },
                    status=200 if connected else 503,
                )
                return

            if path == "/api/ai/chat":
                brain = get_brain()
                if brain is None:
                    raise RuntimeError(_BRAIN_ERROR or "Brain unavailable")
                requested_user_id = str(
                    payload.get(
                        "user_id",
                        config.get("app", {}).get("default_user_id", "user001"),
                    )
                ).strip()
                user_id = self._authorized_user(session, requested_user_id)
                if not user_id:
                    raise ValueError("user_id is required")
                result = brain.buddy_chat(
                    str(payload.get("question", "")),
                    user_id=user_id,
                )
                self._send_json({"ok": True, "answer": result})
                return

            if path == "/api/ai/word":
                brain = get_brain()
                if brain is None:
                    raise RuntimeError(_BRAIN_ERROR or "Brain unavailable")
                user_id = self._authorized_user(
                    session, payload.get("user_id", "")
                )
                result = brain.buddy_explain_word(
                    str(payload.get("word", "")),
                    user_id=user_id
                )
                self._send_json({"ok": True, "answer": result})
                return

            if path == "/api/ai/sentence":
                brain = get_brain()
                if brain is None:
                    raise RuntimeError(_BRAIN_ERROR or "Brain unavailable")
                result = brain.buddy_sentence_feedback(
                    str(payload.get("sentence", "")),
                    str(payload.get("target_grammar", "")),
                )
                self._send_json({"ok": True, "answer": result})
                return

            if path == "/api/ai/coaching":
                brain = get_brain()
                if brain is None:
                    raise RuntimeError(_BRAIN_ERROR or "Brain unavailable")
                requested_user_id = str(
                    payload.get(
                        "user_id",
                        config.get("app", {}).get("default_user_id", "user001"),
                    )
                )
                user_id = self._authorized_user(session, requested_user_id)
                result = brain.buddy_coaching_report(user_id)
                self._send_json({"ok": True, "answer": result})
                return

            if path == "/api/train":
                if self._require_session(admin=True) is None:
                    return
                result = run_trainer(config, payload)
                self._send_json(
                    {
                        "ok": result["returncode"] == 0,
                        **result,
                    },
                    status=200 if result["returncode"] == 0 else 500,
                )
                return

            if path == "/api/reload-model":
                if self._require_session(admin=True) is None:
                    return
                brain = get_brain()
                if brain is None:
                    raise RuntimeError(_BRAIN_ERROR or "Brain unavailable")

                fn = getattr(brain, "reload_confucius_model", None)
                if callable(fn):
                    try:
                        loaded = fn(silent=False)
                    except TypeError:
                        loaded = fn()
                else:
                    loaded = brain.load_confucius_model(silent=False)

                self._send_json(
                    {
                        "ok": bool(loaded),
                        "model_ready": bool(getattr(brain, "model_ready", False)),
                    }
                )
                return

            self._send_json({"ok": False, "error": "Not found"}, status=404)

        except ValueError as error:
            self._fail(error, status=400)
        except Exception as error:
            traceback.print_exc()
            self._fail(error)


def main():
    if not HTML_FILE.exists():
        print(f"ERROR: {HTML_FILE.name} was not found in {PROJECT_DIR}")
        raise SystemExit(1)

    host = os.getenv("HOST", "0.0.0.0" if IS_VERCEL else "127.0.0.1")
    port = int(os.getenv("PORT", os.getenv("CHINESE_APP_PORT", "8000")))

    print("=" * 72)
    print("CHINESE LEARNING WEB APPLICATION")
    print("=" * 72)
    print(f"Project : {PROJECT_DIR}")
    print(f"URL     : http://{host}:{port}")
    print("Terminal menu is also available with: python3 Menu.py")
    print("Press Ctrl+C to stop.")
    print("=" * 72)

    # Warm up Brain but do not block server startup if it fails.
    get_brain()

    server = ThreadingHTTPServer((host, port), AppHandler)

    try:
        webbrowser.open(f"http://{host}:{port}")
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

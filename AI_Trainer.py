#!/usr/bin/env python3
"""
AI_Trainer_Import.py
External trainer + importer for Confucius adaptive-learning system.

Compatible with:
- Brain.py / Brain(1).py
- bahasa_book1_2.db
- Menu.py / Menu(1).py
- Main.py / Main(1).py

Features
--------
1. Train from REAL user_logs data.
2. Create a new learner automatically.
3. Import historical attempts from CSV or TXT.
4. Validate word_id against the words table.
5. Insert valid attempts into user_logs.
6. Train several ML candidates.
7. Compare challenger vs current champion.
8. Replace confucius_model.joblib only when the new model is better.
9. Optional Gemini analysis report.
10. Never use LLM-generated correctness labels as ML ground truth.

TXT format
----------
user001|12|1|3.2
user001|25|0|7.5

CSV format
----------
user_id,word_id,is_correct,response_time_sec
user001,12,1,3.2
user001,25,0,7.5

Required fields:
- user_id
- word_id
- is_correct (0 or 1)
- response_time_sec
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

try:
    from google import genai
except ImportError:
    genai = None


PROJECT_DIR = Path(__file__).resolve().parent

DEFAULT_DB = PROJECT_DIR / "bahasa_book1_2.db"
DEFAULT_QUESTION_DB = PROJECT_DIR / "mandarin-questions-bank-4800.db"
DEFAULT_MODEL = PROJECT_DIR / "confucius_model.joblib"
DEFAULT_META = PROJECT_DIR / "confucius_training_meta.json"
DEFAULT_REPORT = PROJECT_DIR / "confucius_llm_training_report.txt"
DEFAULT_ENV = PROJECT_DIR / ".env"

FEATURE_NAMES = [
    "word_length",
    "chapter",
    "user_mastery",
    "days_since_last_seen",
    "attempts",
    "recent_accuracy",
    "average_response_time",
]


@dataclass
class Metrics:
    n_rows: int
    accuracy: float
    brier: float
    log_loss: float
    roc_auc: Optional[float]

    def selection_score(self) -> float:
        # Lower is better.
        # Brier is emphasized because Brain.py consumes probabilities.
        return float(self.brier + (0.20 * self.log_loss))


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_environment(env_path: Path) -> None:
    if load_dotenv is not None and env_path.exists():
        load_dotenv(dotenv_path=env_path, override=True)


def open_db(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def table_exists(conn: sqlite3.Connection, table: str) -> bool:
    row = conn.execute(
        """
        SELECT name
        FROM sqlite_master
        WHERE type='table' AND name=?
        """,
        (table,),
    ).fetchone()
    return row is not None


def detect_time_column(conn: sqlite3.Connection) -> str:
    cols = [
        r[1]
        for r in conn.execute(
            "PRAGMA table_info(user_logs)"
        ).fetchall()
    ]

    if "created_at" in cols:
        return "created_at"

    if "timestamp" in cols:
        return "timestamp"

    raise RuntimeError(
        "user_logs needs either created_at or timestamp."
    )


def detect_quiz_type_column(conn: sqlite3.Connection) -> bool:
    cols = [
        r[1]
        for r in conn.execute(
            "PRAGMA table_info(user_logs)"
        ).fetchall()
    ]
    return "quiz_type" in cols


def ensure_required_tables(db_path: Path) -> None:
    conn = open_db(db_path)
    try:
        if not table_exists(conn, "words"):
            raise RuntimeError(
                "Table 'words' was not found."
            )

        if not table_exists(conn, "user_logs"):
            raise RuntimeError(
                "Table 'user_logs' was not found."
            )
    finally:
        conn.close()


def list_users(db_path: Path) -> List[Tuple[str, int]]:
    conn = open_db(db_path)
    try:
        rows = conn.execute(
            """
            SELECT user_id, COUNT(*)
            FROM user_logs
            GROUP BY user_id
            ORDER BY user_id
            """
        ).fetchall()

        return [
            (str(user_id), int(count))
            for user_id, count in rows
        ]
    finally:
        conn.close()


def user_attempt_count(
    db_path: Path,
    user_id: str,
) -> int:
    conn = open_db(db_path)
    try:
        if user_id.lower() == "all":
            row = conn.execute(
                """
                SELECT COUNT(*)
                FROM user_logs
                """
            ).fetchone()
        else:
            row = conn.execute(
                """
                SELECT COUNT(*)
                FROM user_logs
                WHERE user_id = ?
                """,
                (user_id,),
            ).fetchone()

        return int(row[0] or 0)
    finally:
        conn.close()


def valid_word_ids(db_path: Path) -> set[int]:
    conn = open_db(db_path)
    try:
        rows = conn.execute(
            """
            SELECT rowid
            FROM words
            """
        ).fetchall()

        return {
            int(row[0])
            for row in rows
        }
    finally:
        conn.close()


def normalize_import_dataframe(
    df: pd.DataFrame,
    default_user: Optional[str] = None,
) -> pd.DataFrame:
    df = df.copy()

    df.columns = (
        df.columns
        .astype(str)
        .str.strip()
        .str.lower()
    )

    rename_map = {
        "userid": "user_id",
        "user": "user_id",
        "wordid": "word_id",
        "correct": "is_correct",
        "answer_correct": "is_correct",
        "response_time": "response_time_sec",
        "time": "response_time_sec",
        "seconds": "response_time_sec",
        "quiz": "quiz_type",
    }

    df = df.rename(columns=rename_map)

    if "user_id" not in df.columns:
        if default_user:
            df["user_id"] = default_user
        else:
            raise ValueError(
                "Import file needs a user_id column, "
                "or use --user to provide one."
            )

    required = [
        "user_id",
        "word_id",
        "is_correct",
        "response_time_sec",
    ]

    missing = [
        col
        for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            "Missing import columns: "
            + ", ".join(missing)
        )

    if "quiz_type" not in df.columns:
        df["quiz_type"] = "imported"

    df["user_id"] = (
        df["user_id"]
        .astype(str)
        .str.strip()
    )

    df["word_id"] = pd.to_numeric(
        df["word_id"],
        errors="coerce",
    )

    df["is_correct"] = pd.to_numeric(
        df["is_correct"],
        errors="coerce",
    )

    df["response_time_sec"] = pd.to_numeric(
        df["response_time_sec"],
        errors="coerce",
    )

    df["quiz_type"] = (
        df["quiz_type"]
        .fillna("imported")
        .astype(str)
        .str.strip()
    )

    return df


def read_import_file(
    file_path: Path,
    default_user: Optional[str] = None,
) -> pd.DataFrame:
    suffix = file_path.suffix.lower()

    if suffix == ".csv":
        df = pd.read_csv(file_path)

    elif suffix == ".txt":
        # Accept:
        # user001|12|1|3.2
        # or with optional fifth field quiz_type
        rows = []

        with file_path.open(
            "r",
            encoding="utf-8",
        ) as f:
            for line_no, raw_line in enumerate(f, 1):
                line = raw_line.strip()

                if not line:
                    continue

                if line.startswith("#"):
                    continue

                parts = [
                    p.strip()
                    for p in line.split("|")
                ]

                if len(parts) not in (4, 5):
                    raise ValueError(
                        f"TXT line {line_no} needs "
                        "4 or 5 fields separated by '|'."
                    )

                row = {
                    "user_id": parts[0],
                    "word_id": parts[1],
                    "is_correct": parts[2],
                    "response_time_sec": parts[3],
                    "quiz_type": (
                        parts[4]
                        if len(parts) == 5
                        else "imported"
                    ),
                }

                rows.append(row)

        df = pd.DataFrame(rows)

    else:
        raise ValueError(
            "Only .csv and .txt import files are supported."
        )

    return normalize_import_dataframe(
        df,
        default_user=default_user,
    )


def validate_import_rows(
    db_path: Path,
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    valid_ids = valid_word_ids(db_path)

    valid_rows = []
    invalid_rows = []

    for index, row in df.iterrows():
        reasons = []

        user_id = str(
            row.get("user_id", "")
        ).strip()

        word_id = row.get("word_id")
        is_correct = row.get("is_correct")
        response_time = row.get(
            "response_time_sec"
        )

        if not user_id:
            reasons.append("empty user_id")

        if pd.isna(word_id):
            reasons.append("invalid word_id")
        else:
            word_id = int(word_id)

            if word_id not in valid_ids:
                reasons.append(
                    f"word_id {word_id} not found"
                )

        if pd.isna(is_correct):
            reasons.append("invalid is_correct")
        else:
            is_correct = int(is_correct)

            if is_correct not in (0, 1):
                reasons.append(
                    "is_correct must be 0 or 1"
                )

        if pd.isna(response_time):
            reasons.append(
                "invalid response_time_sec"
            )
        else:
            response_time = float(response_time)

            if response_time < 0:
                reasons.append(
                    "response_time_sec cannot be negative"
                )

        clean = {
            "user_id": user_id,
            "word_id": (
                int(word_id)
                if not pd.isna(word_id)
                else None
            ),
            "is_correct": (
                int(is_correct)
                if not pd.isna(is_correct)
                else None
            ),
            "response_time_sec": (
                float(response_time)
                if not pd.isna(response_time)
                else None
            ),
            "quiz_type": str(
                row.get(
                    "quiz_type",
                    "imported",
                )
            ),
        }

        if reasons:
            clean["reason"] = "; ".join(reasons)
            invalid_rows.append(clean)
        else:
            valid_rows.append(clean)

    return (
        pd.DataFrame(valid_rows),
        pd.DataFrame(invalid_rows),
    )


def insert_imported_attempts(
    db_path: Path,
    valid_df: pd.DataFrame,
) -> int:
    if valid_df.empty:
        return 0

    conn = open_db(db_path)
    try:
        has_quiz_type = detect_quiz_type_column(
            conn
        )

        inserted = 0

        for _, row in valid_df.iterrows():
            if has_quiz_type:
                conn.execute(
                    """
                    INSERT INTO user_logs
                    (
                        user_id,
                        word_id,
                        is_correct,
                        response_time_sec,
                        quiz_type
                    )
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        row["user_id"],
                        int(row["word_id"]),
                        int(row["is_correct"]),
                        float(row["response_time_sec"]),
                        row["quiz_type"],
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO user_logs
                    (
                        user_id,
                        word_id,
                        is_correct,
                        response_time_sec
                    )
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        row["user_id"],
                        int(row["word_id"]),
                        int(row["is_correct"]),
                        float(row["response_time_sec"]),
                    ),
                )

            inserted += 1

        conn.commit()
        return inserted

    finally:
        conn.close()


def load_user_logs(
    db_path: Path,
    user_id: str,
) -> pd.DataFrame:
    conn = open_db(db_path)

    try:
        time_col = detect_time_column(
            conn
        )

        if user_id.lower() == "all":
            query = f"""
            SELECT
                l.log_id,
                l.user_id,
                l.word_id,
                l.is_correct,
                l.response_time_sec,
                l.{time_col} AS timestamp,
                w.words,
                w.chapter
            FROM user_logs l
            JOIN words w
                ON l.word_id = w.rowid
            ORDER BY l.log_id ASC
            """
            df = pd.read_sql_query(query, conn)
        else:
            query = f"""
            SELECT
                l.log_id,
                l.user_id,
                l.word_id,
                l.is_correct,
                l.response_time_sec,
                l.{time_col} AS timestamp,
                w.words,
                w.chapter
            FROM user_logs l
            JOIN words w
                ON l.word_id = w.rowid
            WHERE l.user_id = ?
            ORDER BY l.log_id ASC
            """
            df = pd.read_sql_query(query, conn, params=[user_id])

    finally:
        conn.close()

    if df.empty:
        return df

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce",
    )

    df["is_correct"] = pd.to_numeric(
        df["is_correct"],
        errors="coerce",
    ).fillna(0).astype(int)

    df["response_time_sec"] = pd.to_numeric(
        df["response_time_sec"],
        errors="coerce",
    )

    return df


def build_training_rows(
    logs: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for i, row in logs.iterrows():
        previous_all = logs[
            (logs.index < i) &
            (logs["user_id"] == row["user_id"])
        ]

        previous_same = previous_all[
            previous_all["word_id"]
            == row["word_id"]
        ]

        attempts = len(previous_same)

        if attempts:
            mastery = float(
                previous_same[
                    "is_correct"
                ].mean()
            )

            recent_accuracy = float(
                previous_same
                .tail(5)["is_correct"]
                .mean()
            )

            old_times = previous_same[
                "response_time_sec"
            ].dropna()

            avg_response = (
                float(old_times.mean())
                if not old_times.empty
                else 5.0
            )

            previous_time = (
                previous_same
                .iloc[-1]["timestamp"]
            )

            current_time = row["timestamp"]

            if (
                pd.notna(previous_time)
                and pd.notna(current_time)
            ):
                days = max(
                    0.0,
                    (
                        current_time
                        - previous_time
                    ).total_seconds()
                    / 86400.0,
                )
            else:
                days = 30.0

        else:
            mastery = 0.0
            recent_accuracy = 0.0

            recent_times = previous_all[
                "response_time_sec"
            ].dropna().tail(10)

            avg_response = (
                float(
                    recent_times.mean()
                )
                if not recent_times.empty
                else 5.0
            )

            days = 30.0

        chapter = row["chapter"]

        if pd.isna(chapter):
            chapter = 1

        rows.append({
            "log_id": int(row["log_id"]),
            "word_id": int(row["word_id"]),
            "timestamp": row["timestamp"],
            "word_length": float(
                len(str(row["words"]))
            ),
            "chapter": float(chapter),
            "user_mastery": float(mastery),
            "days_since_last_seen": min(
                float(days),
                365.0,
            ),
            "attempts": float(attempts),
            "recent_accuracy": float(
                recent_accuracy
            ),
            "average_response_time": float(
                avg_response
            ),
            "is_correct": int(
                row["is_correct"]
            ),
        })

    return pd.DataFrame(rows)


def chronological_split(
    df: pd.DataFrame,
    validation_fraction: float = 0.20,
    min_validation_rows: int = 10,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if len(df) < 20:
        raise ValueError(
            "Need at least 20 attempts "
            f"for external training. Current: {len(df)}"
        )

    validation_size = max(
        min_validation_rows,
        int(
            math.ceil(
                len(df)
                * validation_fraction
            )
        ),
    )

    validation_size = min(
        validation_size,
        max(
            1,
            int(len(df) * 0.40),
        ),
    )

    train_df = (
        df.iloc[:-validation_size]
        .copy()
    )

    valid_df = (
        df.iloc[-validation_size:]
        .copy()
    )

    if train_df[
        "is_correct"
    ].nunique() < 2:
        raise ValueError(
            "Training portion needs both "
            "correct and wrong answers."
        )

    return train_df, valid_df


def candidate_models() -> Dict[str, object]:
    return {
        "random_forest":
            RandomForestClassifier(
                n_estimators=500,
                max_depth=8,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),

        "hist_gradient_boosting":
            HistGradientBoostingClassifier(
                learning_rate=0.06,
                max_iter=250,
                max_leaf_nodes=15,
                l2_regularization=1.0,
                random_state=42,
            ),

        "logistic_regression":
            Pipeline(
                [
                    (
                        "scaler",
                        StandardScaler(),
                    ),
                    (
                        "model",
                        LogisticRegression(
                            max_iter=2000,
                            class_weight="balanced",
                            random_state=42,
                        ),
                    ),
                ]
            ),
    }


def evaluate(
    model,
    X: pd.DataFrame,
    y: pd.Series,
) -> Metrics:
    probabilities = (
        model.predict_proba(X)[:, 1]
    )

    predictions = (
        probabilities >= 0.50
    ).astype(int)

    auc = None

    if y.nunique() == 2:
        auc = float(
            roc_auc_score(
                y,
                probabilities,
            )
        )

    return Metrics(
        n_rows=len(y),
        accuracy=float(
            accuracy_score(
                y,
                predictions,
            )
        ),
        brier=float(
            brier_score_loss(
                y,
                probabilities,
            )
        ),
        log_loss=float(
            log_loss(
                y,
                np.column_stack(
                    [
                        1.0 - probabilities,
                        probabilities,
                    ]
                ),
                labels=[0, 1],
            )
        ),
        roc_auc=auc,
    )


def train_best_candidate(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
):
    X_train = train_df[
        FEATURE_NAMES
    ]

    y_train = train_df[
        "is_correct"
    ]

    X_valid = valid_df[
        FEATURE_NAMES
    ]

    y_valid = valid_df[
        "is_correct"
    ]

    best_name = None
    best_model = None
    best_metrics = None
    results = {}

    for name, model in (
        candidate_models().items()
    ):
        try:
            model.fit(
                X_train,
                y_train,
            )

            metrics = evaluate(
                model,
                X_valid,
                y_valid,
            )

            results[name] = {
                "status": "ok",
                **asdict(metrics),
                "selection_score":
                    metrics.selection_score(),
            }

            if (
                best_metrics is None
                or
                metrics.selection_score()
                <
                best_metrics.selection_score()
            ):
                best_name = name
                best_model = model
                best_metrics = metrics

        except Exception as error:
            results[name] = {
                "status": "failed",
                "error": str(error),
            }

    if best_model is None:
        raise RuntimeError(
            "All candidate ML models failed."
        )

    return (
        best_name,
        best_model,
        best_metrics,
        results,
    )


def load_existing_champion(
    model_path: Path,
):
    if not model_path.exists():
        return None, None

    try:
        payload = joblib.load(
            model_path
        )

        if isinstance(payload, dict):
            return (
                payload.get("model"),
                payload.get(
                    "feature_names"
                ),
            )

        return payload, None

    except Exception:
        return None, None


def evaluate_existing_champion(
    model_path: Path,
    valid_df: pd.DataFrame,
) -> Optional[Metrics]:
    model, features = (
        load_existing_champion(
            model_path
        )
    )

    if model is None:
        return None

    if (
        features is not None
        and list(features)
        != FEATURE_NAMES
    ):
        return None

    try:
        return evaluate(
            model,
            valid_df[FEATURE_NAMES],
            valid_df["is_correct"],
        )
    except Exception:
        return None


def should_promote(
    candidate: Metrics,
    champion: Optional[Metrics],
    min_relative_improvement: float = 0.01,
) -> Tuple[bool, str]:
    if champion is None:
        return (
            True,
            "No compatible champion exists.",
        )

    if (
        candidate.accuracy + 0.05
        < champion.accuracy
    ):
        return (
            False,
            "Candidate accuracy dropped "
            "by more than 5 percentage points.",
        )

    required = (
        champion.selection_score()
        * (
            1.0
            - min_relative_improvement
        )
    )

    if (
        candidate.selection_score()
        <= required
    ):
        return (
            True,
            "Candidate improves validation "
            "probability quality.",
        )

    return (
        False,
        "Candidate did not improve enough.",
    )


def fit_selected_model(
    model_name: str,
    full_df: pd.DataFrame,
):
    model = candidate_models()[
        model_name
    ]

    model.fit(
        full_df[FEATURE_NAMES],
        full_df["is_correct"],
    )

    return model


def feature_importance(
    model,
) -> Dict[str, float]:
    if hasattr(
        model,
        "feature_importances_",
    ):
        return {
            name: float(value)
            for name, value
            in zip(
                FEATURE_NAMES,
                model.feature_importances_,
            )
        }

    if isinstance(
        model,
        Pipeline,
    ):
        final_model = (
            model.named_steps.get(
                "model"
            )
        )

        if hasattr(
            final_model,
            "coef_",
        ):
            values = np.abs(
                final_model.coef_[0]
            )

            return {
                name: float(value)
                for name, value
                in zip(
                    FEATURE_NAMES,
                    values,
                )
            }

    return {}


def save_champion(
    model,
    model_path: Path,
    user_id: str,
    model_name: str,
    metrics: Metrics,
    total_rows: int,
):
    payload = {
        "name": "Confucius",
        "version":
            "2.1-external-import-trainer",
        "user_id": user_id,
        "feature_names":
            FEATURE_NAMES,
        "model": model,

        # Extra metadata
        "trainer_model_name":
            model_name,
        "trained_at_utc":
            utc_now(),
        "training_rows":
            int(total_rows),
        "validation_metrics":
            asdict(metrics),
    }

    if model_path.exists():
        backup = (
            model_path
            .with_suffix(
                model_path.suffix
                + ".backup"
            )
        )

        try:
            backup.write_bytes(
                model_path.read_bytes()
            )
        except Exception:
            pass

    joblib.dump(
        payload,
        model_path,
    )


def read_metadata(
    meta_path: Path,
) -> Dict:
    if not meta_path.exists():
        return {}

    try:
        return json.loads(
            meta_path.read_text(
                encoding="utf-8"
            )
        )
    except Exception:
        return {}


def write_metadata(
    meta_path: Path,
    data: Dict,
) -> None:
    meta_path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )


def count_new_attempts(
    logs: pd.DataFrame,
    metadata: Dict,
) -> int:
    previous_log_id = int(
        metadata.get(
            "latest_log_id",
            0,
        )
        or 0
    )

    if previous_log_id == 0:
        return len(logs)

    return int(
        (
            logs["log_id"]
            > previous_log_id
        ).sum()
    )


def summarize_question_attempts(
    db_path: Path,
    user_id: str,
) -> Dict:
    if not db_path.is_file():
        return {"available": False, "reason": "Question bank database not found."}

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='question_attempts'"
        ).fetchone()
        if table is None:
            return {"available": True, "attempts": 0, "levels": [], "missed_features": []}

        rows = conn.execute(
            """
            SELECT p.level_label,
                   COUNT(*) AS attempts,
                   AVG(a.is_correct) AS accuracy,
                   AVG(a.response_time_sec) AS average_response_time
            FROM question_attempts AS a
            JOIN questions AS q ON q.question_id = a.question_id
            JOIN proficiency_levels AS p ON p.level_id = q.level_id
            WHERE a.user_id = ?
            GROUP BY p.level_id, p.level_label
            ORDER BY p.level_id
            """,
            (user_id,),
        ).fetchall()
        total = sum(int(row["attempts"]) for row in rows)
        if not total:
            return {"available": True, "attempts": 0, "levels": [], "missed_features": []}

        missed_features = conn.execute(
            """
            SELECT q.target_feature, COUNT(*) AS incorrect_answers
            FROM question_attempts AS a
            JOIN questions AS q ON q.question_id = a.question_id
            WHERE a.user_id = ? AND a.is_correct = 0
            GROUP BY q.target_feature
            ORDER BY incorrect_answers DESC, q.target_feature
            LIMIT 5
            """,
            (user_id,),
        ).fetchall()
        return {
            "available": True,
            "attempts": total,
            "levels": [
                {
                    "level": row["level_label"],
                    "attempts": int(row["attempts"]),
                    "accuracy": round(float(row["accuracy"]), 4),
                    "average_response_time_sec": round(
                        float(row["average_response_time"]), 2
                    ),
                }
                for row in rows
            ],
            "missed_features": [
                {
                    "feature": row["target_feature"],
                    "incorrect_answers": int(row["incorrect_answers"]),
                }
                for row in missed_features
            ],
        }
    finally:
        conn.close()


def create_gemini_report(
    user_id: str,
    candidate_name: str,
    candidate_metrics: Metrics,
    champion_metrics: Optional[Metrics],
    importance: Dict[str, float],
    all_results: Dict,
    question_practice_summary: Dict,
) -> Optional[str]:
    api_key = os.getenv(
        "GEMINI_API_KEY"
    )

    if (
        not api_key
        or genai is None
    ):
        return None

    model_name = os.getenv(
        "GEMINI_MODEL",
        "gemini-3.8-flash",
    )

    client = genai.Client(
        api_key=api_key
    )

    prompt = f"""
You are an ML analyst for a Mandarin adaptive-learning application.

Rules:
- Do not invent learner outcomes.
- Do not generate synthetic correctness labels.
- The ML model was trained only from real learner attempts.
- Knowledge-question results below are real learner outcomes for analysis only.
- Do not claim that these results trained the ML model or fine-tuned Gemini.
- Analyze only the supplied metrics.

User:
{user_id}

Selected model:
{candidate_name}

Candidate:
{json.dumps(asdict(candidate_metrics), indent=2)}

Champion:
{json.dumps(asdict(champion_metrics), indent=2) if champion_metrics else "None"}

Feature importance:
{json.dumps(importance, indent=2)}

All candidates:
{json.dumps(all_results, indent=2)}

Knowledge-question practice (supplemental learner context; not used to fit the ML model):
{json.dumps(question_practice_summary, indent=2)}

Provide:
1. Model stability assessment.
2. Metric interpretation.
3. Important behavioral features.
4. Possible drift or overfitting signs.
5. What real data should be collected next.
6. Suggested retraining frequency.
7. One adaptive-learning policy recommendation.

Do not claim that Gemini trained the sklearn model.
""".strip()

    response = (
        client.models.generate_content(
            model=model_name,
            contents=prompt,
        )
    )

    if getattr(
        response,
        "text",
        None,
    ):
        return response.text.strip()

    return None


def print_metrics(
    label: str,
    metrics: Optional[Metrics],
):
    if metrics is None:
        print(
            f"{label}: none"
        )
        return

    auc = (
        "n/a"
        if metrics.roc_auc is None
        else f"{metrics.roc_auc:.3f}"
    )

    print(
        f"{label}: "
        f"accuracy={metrics.accuracy:.3f} | "
        f"brier={metrics.brier:.4f} | "
        f"logloss={metrics.log_loss:.4f} | "
        f"auc={auc}"
    )


def show_users_command(
    db_path: Path,
) -> None:
    users = list_users(
        db_path
    )

    print("\nUSERS IN DATABASE")
    print("-" * 45)

    if not users:
        print(
            "No users with learning history."
        )
        return

    for user_id, attempts in users:
        print(
            f"{user_id:<20} "
            f"{attempts:>6} attempts"
        )


def create_new_user_info(
    user_id: str,
) -> None:
    print(
        f"\n✅ Learner ID '{user_id}' is ready."
    )
    print(
        "No separate users table is required."
    )
    print(
        "This learner becomes active when "
        "the first user_logs row is inserted."
    )


def interactive_missing_user(
    db_path: Path,
    user_id: str,
) -> bool:
    print()
    print(
        f"⚠️ User '{user_id}' has no training history."
    )
    print()
    print(
        "1. Create learner and continue without training"
    )
    print(
        "2. Import CSV/TXT historical training data"
    )
    print(
        "3. Show existing users"
    )
    print(
        "0. Cancel"
    )

    choice = input(
        "\nChoose: "
    ).strip()

    if choice == "1":
        create_new_user_info(
            user_id
        )
        return False

    if choice == "2":
        filename = input(
            "CSV/TXT file path: "
        ).strip()

        if not filename:
            return False

        file_path = Path(
            filename
        ).expanduser().resolve()

        if not file_path.exists():
            print(
                "❌ Import file not found."
            )
            return False

        imported = import_training_file(
            db_path=db_path,
            file_path=file_path,
            default_user=user_id,
            show_details=True,
        )

        return imported > 0

    if choice == "3":
        show_users_command(
            db_path
        )
        return False

    return False


def import_training_file(
    db_path: Path,
    file_path: Path,
    default_user: Optional[str],
    show_details: bool = True,
) -> int:
    df = read_import_file(
        file_path,
        default_user=default_user,
    )

    valid_df, invalid_df = (
        validate_import_rows(
            db_path,
            df,
        )
    )

    if show_details:
        print()
        print(
            f"Rows read     : {len(df)}"
        )
        print(
            f"Valid rows    : {len(valid_df)}"
        )
        print(
            f"Invalid rows  : {len(invalid_df)}"
        )

    if not invalid_df.empty:
        invalid_output = (
            PROJECT_DIR
            / "invalid_training_rows.csv"
        )

        invalid_df.to_csv(
            invalid_output,
            index=False,
        )

        if show_details:
            print(
                "⚠️ Invalid rows saved to:"
            )
            print(
                invalid_output
            )

    inserted = (
        insert_imported_attempts(
            db_path,
            valid_df,
        )
    )

    if show_details:
        print(
            f"✅ Inserted rows : {inserted}"
        )

    return inserted


def run_training(
    args,
) -> int:
    db_path = Path(
        args.db
    ).resolve()

    model_path = Path(
        args.model_path
    ).resolve()

    meta_path = Path(
        args.meta_path
    ).resolve()

    report_path = Path(
        args.report_path
    ).resolve()

    env_path = Path(
        args.env
    ).resolve()

    load_environment(
        env_path
    )

    if not db_path.exists():
        print(
            f"❌ Database not found: {db_path}"
        )
        return 1

    ensure_required_tables(
        db_path
    )

    if args.list_users:
        show_users_command(
            db_path
        )
        return 0

    if args.import_file:
        import_path = Path(
            args.import_file
        ).expanduser().resolve()

        if not import_path.exists():
            print(
                f"❌ Import file not found: {import_path}"
            )
            return 1

        inserted = import_training_file(
            db_path=db_path,
            file_path=import_path,
            default_user=args.user,
            show_details=True,
        )

        if args.import_only:
            return 0

        if inserted == 0:
            print(
                "❌ Nothing was imported."
            )
            return 1

    attempts = user_attempt_count(
        db_path,
        args.user,
    )

    if attempts == 0:
        if args.non_interactive:
            print(
                f"❌ User '{args.user}' has no training history."
            )
            print(
                "Use --import-file training.csv "
                "or run without --non-interactive."
            )
            return 1

        imported = interactive_missing_user(
            db_path,
            args.user,
        )

        attempts = user_attempt_count(
            db_path,
            args.user,
        )

        if attempts == 0:
            print(
                "\nNo training history yet."
            )
            print(
                "The learner can now use Menu.py "
                "to generate real attempts."
            )
            return 0

    logs = load_user_logs(
        db_path,
        args.user,
    )

    metadata = read_metadata(
        meta_path
    )

    new_attempts = count_new_attempts(
        logs,
        metadata,
    )

    if args.mode == "auto":
        print(
            f"New attempts since last training: "
            f"{new_attempts}"
        )

        if (
            new_attempts
            < args.min_new_attempts
        ):
            print(
                "ℹ️ Not enough new attempts."
            )
            print(
                "Current champion remains active."
            )
            return 0

    training_df = build_training_rows(
        logs
    )

    if (
        training_df[
            "is_correct"
        ].nunique()
        < 2
    ):
        print(
            "❌ Need both correct and "
            "incorrect answers to train."
        )
        return 1

    try:
        train_df, valid_df = (
            chronological_split(
                training_df,
                validation_fraction=
                    args.validation_fraction,
                min_validation_rows=
                    args.min_validation_rows,
            )
        )
    except ValueError as error:
        print(
            f"❌ {error}"
        )
        return 1

    print()
    print(
        "=" * 72
    )
    print(
        "CONFUCIUS EXTERNAL AI / ML TRAINER"
    )
    print(
        "=" * 72
    )
    print(
        f"User            : {args.user}"
    )
    print(
        f"Attempts        : {len(training_df)}"
    )
    print(
        f"Training rows   : {len(train_df)}"
    )
    print(
        f"Validation rows : {len(valid_df)}"
    )

    (
        candidate_name,
        candidate_model,
        candidate_metrics,
        all_results,
    ) = train_best_candidate(
        train_df,
        valid_df,
    )

    champion_metrics = (
        evaluate_existing_champion(
            model_path,
            valid_df,
        )
    )

    print()
    print(
        f"Best candidate  : {candidate_name}"
    )

    print_metrics(
        "Candidate",
        candidate_metrics,
    )

    print_metrics(
        "Champion ",
        champion_metrics,
    )

    promote, reason = should_promote(
        candidate_metrics,
        champion_metrics,
        min_relative_improvement=
            args.min_relative_improvement,
    )

    print()
    print(
        "Decision        : "
        + (
            "✅ PROMOTE NEW MODEL"
            if promote
            else "🛡️ KEEP OLD MODEL"
        )
    )

    print(
        f"Reason          : {reason}"
    )

    importance = feature_importance(
        candidate_model
    )

    llm_report = None

    if args.llm_report:
        try:
            llm_report = (
                create_gemini_report(
                    user_id=args.user,
                    candidate_name=
                        candidate_name,
                    candidate_metrics=
                        candidate_metrics,
                    champion_metrics=
                        champion_metrics,
                    importance=
                        importance,
                    all_results=
                        all_results,
                    question_practice_summary=
                        summarize_question_attempts(
                            Path(args.question_db),
                            args.user,
                        ),
                )
            )

            if llm_report:
                report_path.write_text(
                    llm_report,
                    encoding="utf-8",
                )

                print(
                    f"✅ Gemini report : "
                    f"{report_path}"
                )
            else:
                print(
                    "ℹ️ Gemini report skipped."
                )

        except Exception as error:
            print(
                "⚠️ Gemini analysis failed, "
                "but ML training continues:"
            )
            print(
                error
            )

    if promote:
        final_model = (
            fit_selected_model(
                candidate_name,
                training_df,
            )
        )

        save_champion(
            model=final_model,
            model_path=model_path,
            user_id=args.user,
            model_name=
                candidate_name,
            metrics=
                candidate_metrics,
            total_rows=
                len(training_df),
        )

        write_metadata(
            meta_path,
            {
                "trained_at_utc":
                    utc_now(),
                "user_id":
                    args.user,
                "latest_log_id":
                    int(
                        logs[
                            "log_id"
                        ].max()
                    ),
                "total_attempts":
                    int(len(logs)),
                "selected_model":
                    candidate_name,
                "validation_metrics":
                    asdict(
                        candidate_metrics
                    ),
                "previous_champion":
                    (
                        asdict(
                            champion_metrics
                        )
                        if champion_metrics
                        else None
                    ),
                "feature_importance":
                    importance,
                "all_candidates":
                    all_results,
            },
        )

        print()
        print(
            f"✅ Champion saved : "
            f"{model_path}"
        )

        print(
            f"✅ Metadata saved : "
            f"{meta_path}"
        )

    else:
        print()
        print(
            "✅ Existing champion preserved."
        )

    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "External Confucius ML trainer "
            "with CSV/TXT import support."
        )
    )

    parser.add_argument(
        "--user",
        default="user001",
        help="Learner ID.",
    )

    parser.add_argument(
        "--db",
        default=str(DEFAULT_DB),
        help="SQLite DB path.",
    )

    parser.add_argument(
        "--question-db",
        default=str(DEFAULT_QUESTION_DB),
        help="Proficiency-based question bank and practice history database.",
    )

    parser.add_argument(
        "--model-path",
        default=str(DEFAULT_MODEL),
        help="confucius_model.joblib path.",
    )

    parser.add_argument(
        "--meta-path",
        default=str(DEFAULT_META),
        help="Training metadata JSON.",
    )

    parser.add_argument(
        "--report-path",
        default=str(DEFAULT_REPORT),
        help="Gemini report output.",
    )

    parser.add_argument(
        "--env",
        default=str(DEFAULT_ENV),
        help=".env path.",
    )

    parser.add_argument(
        "--mode",
        choices=[
            "force",
            "auto",
        ],
        default="force",
    )

    parser.add_argument(
        "--min-new-attempts",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.20,
    )

    parser.add_argument(
        "--min-validation-rows",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--min-relative-improvement",
        type=float,
        default=0.01,
    )

    parser.add_argument(
        "--llm-report",
        action="store_true",
        help="Ask Gemini to analyze training results.",
    )

    parser.add_argument(
        "--import-file",
        help="CSV or TXT historical attempts file.",
    )

    parser.add_argument(
        "--import-only",
        action="store_true",
        help="Import data without training.",
    )

    parser.add_argument(
        "--list-users",
        action="store_true",
        help="Show user IDs already in user_logs.",
    )

    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Do not show interactive missing-user menu.",
    )

    return parser


def main():
    args = (
        build_parser()
        .parse_args()
    )

    raise SystemExit(
        run_training(
            args
        )
    )


if __name__ == "__main__":
    main()

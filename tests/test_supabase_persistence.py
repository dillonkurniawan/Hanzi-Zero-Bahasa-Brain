import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import Web_Server


class SupabasePersistenceTests(unittest.TestCase):
    def make_config(self, root):
        vocab_db = root / "vocab.db"
        question_db = root / "questions.db"
        with sqlite3.connect(vocab_db) as conn:
            conn.executescript(
                """
                CREATE TABLE words (
                    word_id INTEGER PRIMARY KEY, words TEXT, meaning TEXT,
                    book INTEGER, chapter INTEGER, pinyin TEXT
                );
                INSERT INTO words VALUES (1, '你好', 'hello', 1, 1, 'ni hao');
                CREATE TABLE user_logs (
                    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT, word_id INTEGER, is_correct INTEGER,
                    response_time_sec REAL, quiz_type TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
        with sqlite3.connect(question_db) as conn:
            conn.executescript(
                """
                CREATE TABLE questions (question_id TEXT PRIMARY KEY);
                INSERT INTO questions VALUES ('q1');
                CREATE TABLE question_attempts (
                    attempt_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT, question_id TEXT, selected_answer TEXT,
                    is_correct INTEGER, response_time_sec REAL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
        config = Web_Server.default_config()
        config["paths"]["vocab_db"] = str(vocab_db)
        config["paths"]["question_db"] = str(question_db)
        return config, vocab_db, question_db

    def test_sync_hydrates_both_local_training_tables(self):
        vocab_rows = [{
            "id": "v1", "user_id": "user001", "word_id": 1,
            "is_correct": False, "response_time_sec": 3.5,
            "quiz_type": "meaning", "attempted_at": "2026-12-11T06:00:00Z",
        }]
        question_rows = [{
            "id": "q1", "user_id": "user001", "question_id": "q1",
            "selected_answer": "A", "is_correct": True,
            "response_time_sec": 4.0, "attempted_at": "2026-12-11T06:01:00Z",
        }]
        with tempfile.TemporaryDirectory() as directory:
            config, vocab_db, question_db = self.make_config(Path(directory))
            with patch.dict(os.environ, {
                "SUPABASE_URL": "https://example.supabase.co",
                "SUPABASE_SERVICE_ROLE_KEY": "server-secret",
            }), patch(
                "Web_Server._supabase_fetch_rows",
                side_effect=[vocab_rows, question_rows],
            ):
                Web_Server.sync_durable_history(config)

            with sqlite3.connect(vocab_db) as conn:
                vocab = conn.execute(
                    "SELECT user_id, word_id, is_correct FROM user_logs"
                ).fetchone()
            with sqlite3.connect(question_db) as conn:
                question = conn.execute(
                    "SELECT user_id, question_id, is_correct FROM question_attempts"
                ).fetchone()

        self.assertEqual(vocab, ("user001", 1, 0))
        self.assertEqual(question, ("user001", "q1", 1))

    def test_vercel_refuses_to_pretend_an_attempt_was_saved(self):
        with tempfile.TemporaryDirectory() as directory:
            config, _, _ = self.make_config(Path(directory))
            with patch.object(Web_Server, "IS_VERCEL", True), patch.dict(
                os.environ, {}, clear=False
            ), patch.object(Web_Server, "get_brain", return_value=None):
                os.environ.pop("SUPABASE_URL", None)
                os.environ.pop("SUPABASE_SERVICE_ROLE_KEY", None)
                with self.assertRaisesRegex(RuntimeError, "SUPABASE_SECRET_KEY"):
                    Web_Server.log_attempt(config, {
                        "user_id": "user001", "word_id": 1,
                        "is_correct": True, "response_time_sec": 2.0,
                    })

    def test_supabase_insert_happens_before_local_attempt_write(self):
        with tempfile.TemporaryDirectory() as directory:
            config, vocab_db, _ = self.make_config(Path(directory))
            with patch.dict(os.environ, {
                "SUPABASE_URL": "https://example.supabase.co",
                "SUPABASE_SERVICE_ROLE_KEY": "server-secret",
            }), patch.object(Web_Server, "get_brain", return_value=None), patch(
                "Web_Server._supabase_insert"
            ) as insert:
                Web_Server.log_attempt(config, {
                    "user_id": "user001", "word_id": 1,
                    "is_correct": True, "response_time_sec": 2.0,
                    "quiz_type": "pinyin",
                })
            with sqlite3.connect(vocab_db) as conn:
                count = conn.execute("SELECT COUNT(*) FROM user_logs").fetchone()[0]

        self.assertEqual(count, 1)
        insert.assert_called_once_with(
            "user_attempts",
            {
                "user_id": "user001", "word_id": 1,
                "is_correct": True, "response_time_sec": 2.0,
                "quiz_type": "pinyin",
            },
        )


if __name__ == "__main__":
    unittest.main()

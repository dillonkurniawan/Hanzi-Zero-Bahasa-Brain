import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from Brain import BahasaBrain


class AdaptiveSelectionTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "adaptive.db"
        self._create_database()

        self.brain = BahasaBrain.__new__(BahasaBrain)
        self.brain.db_path = str(self.db_path)
        self.brain.model_ready = False
        self.brain.confucius_model = None
        self.brain.gemini_api_ready = False

    def tearDown(self):
        self.temp_dir.cleanup()

    def _create_database(self):
        now = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE words (
                    words TEXT NOT NULL,
                    meaning TEXT NOT NULL,
                    pinyin TEXT,
                    chapter INTEGER,
                    book INTEGER
                )
                """
            )
            conn.executemany(
                "INSERT INTO words VALUES (?, ?, ?, 1, 1)",
                [
                    ("強", "strong", "qiáng"),
                    ("弱", "weak", "ruò"),
                    ("新", "new", "xīn"),
                ],
            )
            conn.execute(
                """
                CREATE TABLE user_logs (
                    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    word_id INTEGER NOT NULL,
                    is_correct INTEGER NOT NULL,
                    response_time_sec REAL,
                    quiz_type TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            rows = []
            for _ in range(5):
                rows.append(("learner", 1, 1, 1.5, "vocab", now))
                rows.append(("learner", 2, 0, 9.0, "vocab", now))
            conn.executemany(
                """
                INSERT INTO user_logs
                    (user_id, word_id, is_correct, response_time_sec,
                     quiz_type, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def test_local_ai_prioritizes_repeated_mistakes(self):
        selected = self.brain.choose_next_word(
            "learner",
            book=1,
            chapter=1,
            selection_settings={"gemini_rerank": False},
        )

        self.assertEqual(selected["word_id"], 2)
        self.assertEqual(selected["practice_focus"], "Repair repeated mistakes")
        self.assertEqual(selected["selection_source"], "Confucius local adaptive AI")
        self.assertIn("needs review", selected["practice_reason"])

    def test_gemini_can_only_choose_from_local_candidate_pool(self):
        self.brain.gemini_api_ready = True
        self.brain._gemini_request = lambda *_args, **_kwargs: (
            '{"word_id": 3, "focus": "Guided expansion", '
            '"reason": "This introduces one useful new word."}'
        )

        selected = self.brain.choose_next_word(
            "learner",
            book=1,
            chapter=1,
            selection_settings={"candidate_pool": 3, "gemini_rerank": True},
        )

        self.assertEqual(selected["word_id"], 3)
        self.assertEqual(selected["selection_source"], "Gemini + Confucius local AI")
        self.assertEqual(selected["practice_focus"], "Guided expansion")

    def test_invalid_gemini_choice_falls_back_to_local_ai(self):
        self.brain.gemini_api_ready = True
        self.brain._gemini_request = lambda *_args, **_kwargs: '{"word_id": 999}'

        selected = self.brain.choose_next_word(
            "learner",
            selection_settings={"candidate_pool": 3, "gemini_rerank": True},
        )

        self.assertEqual(selected["word_id"], 2)
        self.assertEqual(selected["selection_source"], "Confucius local adaptive AI")


if __name__ == "__main__":
    unittest.main()

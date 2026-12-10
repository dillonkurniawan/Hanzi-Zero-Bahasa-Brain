import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path

from Brain import BahasaBrain


class ConfuciusQuestionGenerationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.vocab_db = root / "vocabulary.db"
        self.question_db = root / "questions.db"
        self._create_vocabulary_db()
        self._create_question_db()

        self.brain = BahasaBrain.__new__(BahasaBrain)
        self.brain.db_path = str(self.vocab_db)
        self.brain.model_ready = False
        self.brain.confucius_model = None
        self.brain._generated_question_lock = threading.Lock()
        self.brain._gemini_request = lambda *_args, **_kwargs: "Gemini unavailable"

    def tearDown(self):
        self.temp_dir.cleanup()

    def _create_vocabulary_db(self):
        with sqlite3.connect(self.vocab_db) as conn:
            conn.execute(
                """
                CREATE TABLE words (
                    words TEXT NOT NULL,
                    meaning TEXT NOT NULL,
                    book INTEGER NOT NULL,
                    chapter INTEGER NOT NULL,
                    pinyin TEXT
                )
                """
            )
            conn.executemany(
                """
                INSERT INTO words (words, meaning, book, chapter, pinyin)
                VALUES (?, ?, 1, 1, ?)
                """,
                [
                    ("詞一", "unique test meaning one", "cí yī"),
                    ("詞二", "unique test meaning two", "cí èr"),
                    ("詞三", "unique test meaning three", "cí sān"),
                    ("詞四", "unique test meaning four", "cí sì"),
                ],
            )
            conn.execute(
                """
                CREATE TABLE user_logs (
                    log_id INTEGER PRIMARY KEY,
                    word_id INTEGER,
                    user_id TEXT,
                    is_correct INTEGER,
                    response_time_sec REAL,
                    created_at TEXT
                )
                """
            )

    def _create_question_db(self):
        with sqlite3.connect(self.question_db) as conn:
            conn.execute(
                """
                CREATE TABLE proficiency_levels (
                    level_id INTEGER PRIMARY KEY,
                    level_label TEXT NOT NULL,
                    difficulty_score REAL NOT NULL
                )
                """
            )
            conn.execute(
                "INSERT INTO proficiency_levels VALUES (1, 'Beginner', 1.0)"
            )
            conn.execute(
                """
                CREATE TABLE questions (
                    question_id TEXT PRIMARY KEY,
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
                    source_chapter TEXT NOT NULL,
                    question_type TEXT NOT NULL DEFAULT ''
                )
                """
            )

    def test_generates_novel_questions_and_saves_unique_targets(self):
        with sqlite3.connect(self.question_db) as conn:
            existing_questions = self.brain._existing_question_texts(conn)

        first = self.brain.generate_knowledge_question(
            "learner", self.question_db, level_id=1
        )
        second = self.brain.generate_knowledge_question(
            "learner", self.question_db, level_id=1
        )

        self.assertEqual(first["generated_by"], "Confucius offline")
        self.assertTrue(
            self.brain._question_text_is_novel(
                first["question"], existing_questions
            )
        )
        self.assertNotEqual(first["question"], second["question"])
        self.assertEqual(len(first["options"]), 4)
        self.assertEqual(len({option["text"] for option in first["options"]}), 4)

        with sqlite3.connect(self.question_db) as conn:
            saved = conn.execute(
                "SELECT question_id FROM questions WHERE question_type = ?",
                ("Confucius Generated",),
            ).fetchall()
            assigned_words = conn.execute(
                """
                SELECT word_id
                FROM confucius_generated_assignments
                WHERE user_id = ?
                """,
                ("learner",),
            ).fetchall()
        self.assertEqual(len(saved), 2)
        self.assertEqual(len({row[0] for row in assigned_words}), 2)


if __name__ == "__main__":
    unittest.main()

import sqlite3
import tempfile
import unittest
from pathlib import Path

import Web_Server


class VocabularyQuestionTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "vocabulary.db"
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE words (
                    words TEXT,
                    meaning TEXT,
                    pinyin TEXT,
                    chapter INTEGER,
                    book INTEGER
                )
                """
            )
            conn.executemany(
                "INSERT INTO words VALUES (?, ?, ?, ?, ?)",
                [
                    ("白如玉", "white like jade", "Bái Rúyù", 1, 1),
                    ("你好", "hello", "nǐ hǎo", 1, 1),
                    ("謝謝", "thank you", "xièxie", 1, 1),
                    ("學生", "student", "xuésheng", 1, 1),
                ],
            )
        self.config = Web_Server.default_config()
        self.config["paths"]["vocab_db"] = str(self.db_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_guess_pinyin_does_not_reveal_pinyin_hint(self):
        question = Web_Server.make_vocab_question(
            self.config, book=1, chapter=1, quiz_type="pinyin"
        )

        self.assertIsNone(question["pinyin"])
        self.assertIn(question["correct_answer"], question["options"])

    def test_guess_meaning_keeps_pinyin_hint(self):
        question = Web_Server.make_vocab_question(
            self.config, book=1, chapter=1, quiz_type="meaning"
        )

        self.assertTrue(question["pinyin"])
        self.assertIn(question["correct_answer"], question["options"])


if __name__ == "__main__":
    unittest.main()

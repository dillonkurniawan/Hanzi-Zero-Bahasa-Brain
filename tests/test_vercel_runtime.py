import sqlite3
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import Web_Server
from api.index import handler


class VercelRuntimeTests(unittest.TestCase):
    def test_csv_headers_are_nonempty_and_unique(self):
        headers = Web_Server._normalized_csv_headers(
            ["課", "文法", "notes", "", "", "notes"]
        )

        self.assertEqual(headers[:3], ["lesson", "grammar", "notes"])
        self.assertEqual(len(headers), len(set(headers)))
        self.assertTrue(all(headers))

    def test_rewrite_restores_public_api_path_and_query(self):
        request = handler.__new__(handler)
        request.path = (
            "/api/index?__path=%2Fapi%2Fvocab-question"
            "&book=1&type=pinyin"
        )

        request._restore_public_path()

        self.assertEqual(
            request.path,
            "/api/vocab-question?book=1&type=pinyin",
        )

    def test_blank_grammar_cells_are_forward_filled_without_int_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            vocab_db = root / "vocab.db"
            grammar_db = root / "grammar.db"
            with sqlite3.connect(vocab_db) as conn:
                conn.executescript(
                    """
                    CREATE TABLE words (
                        words TEXT, meaning TEXT, pinyin TEXT, zhuyin TEXT,
                        book INTEGER, chapter INTEGER
                    );
                    CREATE TABLE reading_materials (
                        reading_id INTEGER PRIMARY KEY,
                        book INTEGER, chapter INTEGER, source_word_id INTEGER,
                        reading_material TEXT, pinyin_version TEXT
                    );
                    INSERT INTO words VALUES ('你好', 'hello', 'ni hao', '', 2, 1);
                    INSERT INTO reading_materials
                    VALUES (1, 2, 1, 1, '你好', 'ni hao');
                    """
                )
            with sqlite3.connect(grammar_db) as conn:
                conn.executescript(
                    """
                    CREATE TABLE grammar_tenses (
                        book TEXT, lesson TEXT, grammar TEXT,
                        notes TEXT, extra_notes TEXT
                    );
                    INSERT INTO grammar_tenses VALUES ('2', '1', '了', 'note', '');
                    INSERT INTO grammar_tenses VALUES ('', '', '過', 'note', '');
                    CREATE TABLE user_logs (
                        user_id TEXT, is_correct INTEGER, response_time_sec REAL
                    );
                    """
                )
            config = Web_Server.default_config()
            config["paths"]["vocab_db"] = str(vocab_db)
            config["paths"]["grammar_db"] = str(grammar_db)

            materials = Web_Server.available_reading_materials(config)
            chapters = Web_Server.available_chapter_study(config)

        self.assertEqual([item["grammar"] for item in materials[0]["grammar"]], ["了", "過"])
        self.assertEqual([item["grammar"] for item in chapters[0]["grammar"]], ["了", "過"])

    def test_trainer_subprocess_receives_packaged_python_path(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = Path(directory) / "AI_Trainer.py"
            trainer.touch()
            config = Web_Server.default_config()
            config["paths"]["trainer_file"] = str(trainer)
            completed = subprocess.CompletedProcess([], 1, stdout="", stderr="failed")

            with patch("Web_Server.subprocess.run", return_value=completed) as run:
                result = Web_Server.run_trainer(
                    config,
                    {"user_id": "user001", "llm_report": False},
                )

        self.assertEqual(result["returncode"], 1)
        self.assertIn("env", run.call_args.kwargs)
        python_paths = run.call_args.kwargs["env"]["PYTHONPATH"].split(Web_Server.os.pathsep)
        self.assertTrue(any(path in python_paths for path in Web_Server.sys.path if path))


if __name__ == "__main__":
    unittest.main()

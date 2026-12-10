import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import Web_Server


class AuthenticationTests(unittest.TestCase):
    def tearDown(self):
        with Web_Server._SESSION_LOCK:
            Web_Server._SESSIONS.clear()

    def test_default_learner_and_admin_credentials(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LEARNER_PASSWORD", None)
            os.environ.pop("ADMIN_PASSWORD", None)
            for number in range(1, 11):
                username = f"user{number:03d}"
                os.environ.pop(f"USER{number:03d}_PASSWORD", None)
                self.assertEqual(
                    Web_Server.authenticate_account(username, username),
                    {"username": username, "role": "learner"},
                )
            self.assertEqual(
                Web_Server.authenticate_account("admin", "admin"),
                {"username": "admin", "role": "admin"},
            )
            self.assertIsNone(
                Web_Server.authenticate_account("user011", "user011")
            )
            self.assertIsNone(
                Web_Server.authenticate_account("admin", "wrong")
            )

    def test_passwords_can_be_replaced_by_environment(self):
        with patch.dict(
            os.environ,
            {"LEARNER_PASSWORD": "learner-secret", "ADMIN_PASSWORD": "admin-secret"},
        ):
            self.assertIsNone(
                Web_Server.authenticate_account("user001", "user001")
            )
            self.assertEqual(
                Web_Server.authenticate_account("admin", "admin-secret")["role"],
                "admin",
            )

    def test_one_learner_can_have_an_individual_password(self):
        with patch.dict(os.environ, {"USER005_PASSWORD": "five-secret"}):
            self.assertIsNone(
                Web_Server.authenticate_account("user005", "user005")
            )
            self.assertEqual(
                Web_Server.authenticate_account("user005", "five-secret"),
                {"username": "user005", "role": "learner"},
            )

    def test_session_creation_and_deletion(self):
        account = {"username": "user001", "role": "learner"}
        token = Web_Server.create_session(account)
        self.assertEqual(Web_Server.read_session(token), account)
        Web_Server.delete_session(token)
        self.assertIsNone(Web_Server.read_session(token))

    def test_vercel_session_is_signed_and_tamper_resistant(self):
        account = {"username": "user001", "role": "learner"}
        with patch.object(Web_Server, "IS_VERCEL", True), patch.dict(
            os.environ, {"SESSION_SECRET": "unit-test-session-secret"}
        ):
            token = Web_Server.create_session(account)
            self.assertEqual(Web_Server.read_session(token), account)
            altered = token[:-1] + ("0" if token[-1] != "0" else "1")
            self.assertIsNone(Web_Server.read_session(altered))

    def test_vercel_does_not_allow_development_password_defaults(self):
        with patch.object(Web_Server, "IS_VERCEL", True), patch.dict(
            os.environ, {}, clear=False
        ):
            os.environ.pop("ADMIN_PASSWORD", None)
            os.environ.pop("LEARNER_PASSWORD", None)
            os.environ.pop("USER001_PASSWORD", None)
            self.assertIsNone(Web_Server.authenticate_account("admin", "admin"))
            self.assertIsNone(
                Web_Server.authenticate_account("user001", "user001")
            )

    def test_admin_performance_roster_includes_all_ten_learners(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "learners.db"
            with sqlite3.connect(db_path) as conn:
                conn.execute(
                    """
                    CREATE TABLE user_logs (
                        user_id TEXT,
                        is_correct INTEGER,
                        response_time_sec REAL
                    )
                    """
                )
                conn.executemany(
                    "INSERT INTO user_logs VALUES (?, ?, ?)",
                    [("user002", 1, 2.0), ("user002", 0, 6.0)],
                )
            config = Web_Server.default_config()
            config["paths"]["vocab_db"] = str(db_path)
            users = Web_Server.users_payload(config)

        self.assertEqual([user["user_id"] for user in users], Web_Server.learner_usernames())
        self.assertEqual(len(users), 10)
        self.assertEqual(users[0]["attempts"], 0)
        self.assertEqual(users[1]["attempts"], 2)
        self.assertEqual(users[1]["accuracy"], 0.5)
        self.assertEqual(users[1]["average_response_time"], 4.0)


if __name__ == "__main__":
    unittest.main()

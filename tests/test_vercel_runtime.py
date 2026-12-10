import unittest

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


if __name__ == "__main__":
    unittest.main()

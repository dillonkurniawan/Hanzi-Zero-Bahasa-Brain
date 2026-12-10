"""Vercel Python Function entry point for Hanzi Zero Bahasa Brain."""

from pathlib import Path
import sys
from urllib.parse import parse_qs, urlencode, urlparse


PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from Web_Server import AppHandler, ensure_runtime_assets  # noqa: E402


ensure_runtime_assets()


class handler(AppHandler):
    """Restore the public URL after Vercel rewrites it to this function."""

    def _restore_public_path(self):
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query, keep_blank_values=True)
        public_path = query.pop("__path", [None])[0]
        if public_path is None:
            return
        remaining_query = urlencode(query, doseq=True)
        self.path = public_path + (f"?{remaining_query}" if remaining_query else "")

    def do_GET(self):
        self._restore_public_path()
        super().do_GET()

    def do_POST(self):
        self._restore_public_path()
        super().do_POST()

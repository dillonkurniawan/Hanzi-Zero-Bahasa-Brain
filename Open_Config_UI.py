"""Start the optional local web server and open its browser interface.

The terminal menu remains available independently with ``python3 Menu.py``.
"""

import json
import os
import socket
import urllib.error
import urllib.request

import Web_Server


def server_is_current(host: str, port: int) -> bool:
    url = f"http://{host}:{port}/api/status"
    try:
        with urllib.request.urlopen(url, timeout=2) as response:
            status = json.loads(response.read().decode("utf-8"))
        if not isinstance(status, dict):
            return False
        app = status.get("app")
        main = status.get("main", {})
        if (
            status.get("ok") is not True
            or not isinstance(app, dict)
            or app.get("name") != Web_Server.DEFAULT_CONFIG["app"]["name"]
            or not isinstance(main, dict)
            or main.get("path") != str(Web_Server.MAIN_FILE)
        ):
            return False

        for endpoint in (
            "/api/reading-materials?book=all&chapter=all",
            "/api/chapter-study?book=all&chapter=all",
        ):
            with urllib.request.urlopen(
                f"http://{host}:{port}{endpoint}", timeout=5
            ) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if not isinstance(payload, dict) or payload.get("ok") is not True:
                return False
    except (OSError, urllib.error.URLError, json.JSONDecodeError):
        return False
    return True


def open_existing_server(host: str, port: int) -> bool:
    candidates = [port]
    candidates.extend(range(port + 1, min(port + 11, 65536)))
    for candidate in candidates:
        if server_is_current(host, candidate):
            url = f"http://{host}:{candidate}"
            print(f"Learning app is already running: {url}")
            Web_Server.webbrowser.open(url)
            return True
    return False


def find_available_port(host: str, start_port: int) -> int:
    for candidate in range(start_port, min(start_port + 20, 65536)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            try:
                listener.bind((host, candidate))
            except OSError:
                continue
            return candidate

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind((host, 0))
        return int(listener.getsockname()[1])


if __name__ == "__main__":
    host = "127.0.0.1"
    port = int(os.getenv("CHINESE_APP_PORT", "8000"))
    if open_existing_server(host, port):
        raise SystemExit(0)

    launch_port = find_available_port(host, port)
    if launch_port != port:
        print(
            f"Port {port} is occupied by an older or incompatible server. "
            f"Starting the updated learning app on port {launch_port}."
        )
    os.environ["CHINESE_APP_PORT"] = str(launch_port)
    Web_Server.main()

"""Start one loopback application, or reopen it if already running."""

import os
import threading
import time
import urllib.request
import webbrowser

import uvicorn

from .media import HERE, MODEL, PROBE

PORT = 17334
URL = f"http://127.0.0.1:{PORT}/"


def live():
    try:
        with urllib.request.urlopen(URL, timeout=1) as r:
            return b"<title>AdFusion" in r.read(1024)
    except OSError:
        return False


def open_ui():
    if os.environ.get("ADFUSION_NO_OPEN") == "1":
        return
    for _ in range(40):
        if live():
            webbrowser.open(URL)
            return
        time.sleep(0.25)


if __name__ == "__main__":
    for file in [PROBE, MODEL, HERE / "dist/index.html"]:
        if not file.is_file():
            raise SystemExit(f"Missing {file}. See playground/README.md.")
    print("AdFusion Research Playground  " + URL, flush=True)
    if live():
        open_ui()
    else:
        threading.Thread(target=open_ui, daemon=True).start()
        uvicorn.run(
            "playground.server:app", host="127.0.0.1", port=PORT, access_log=False
        )

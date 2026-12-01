#!/usr/bin/env python3
"""Local demo. Replay is always labeled replay. It does not start a robot."""

from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
RESULT = ROOT / "evidence" / "r186" / "RESULT.json"
VIDEO = ROOT / "evidence" / "r186" / "chain.mp4"
WRIST = ROOT / "evidence" / "r186" / "frames" / "test_lift_wrist.png"
HOST = os.environ.get("SUCCESS1_WEB_HOST", "127.0.0.1")
PORT = int(os.environ.get("SUCCESS1_WEB_PORT", "8765"))


def status() -> dict:
    doc = json.loads(RESULT.read_text())
    return {
        "mode": "replay",
        "live_available": False,
        "live_reason": "this server only reads the frozen r186 record",
        "video": "/media/chain.mp4",
        "wrist": "/media/wrist.png",
        "conjunction": doc.get("final_conjunction_passed") is True,
        "physical_steps": (doc.get("physical_steps") or {}).get("total"),
        "stages": doc.get("stages") or [],
        "detail": {
            "run_id": doc.get("run_id"),
            "label": doc.get("label"),
            "joint_passed_original": doc.get("joint_passed_original"),
            "joint_anomaly": doc.get("joint_anomaly"),
            "roles": doc.get("roles"),
        },
    }


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/api/status":
            self._send(200, json.dumps(status()).encode(), "application/json")
            return
        if path in ("/", "/index.html"):
            self._send(200, (WEB / "index.html").read_bytes(), "text/html; charset=utf-8")
            return
        if path == "/app.js":
            self._send(200, (WEB / "app.js").read_bytes(), "text/javascript; charset=utf-8")
            return
        if path == "/media/chain.mp4" and VIDEO.is_file():
            self._send(200, VIDEO.read_bytes(), "video/mp4")
            return
        if path == "/media/wrist.png" and WRIST.is_file():
            self._send(200, WRIST.read_bytes(), "image/png")
            return
        self._send(404, b"not found", "text/plain")

    def log_message(self, fmt: str, *args) -> None:
        return


def main() -> None:
    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    print(json.dumps({"host": HOST, "port": PORT, "mode": "replay"}))
    httpd.serve_forever()


if __name__ == "__main__":
    main()

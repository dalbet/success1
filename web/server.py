#!/usr/bin/env python3
"""Local demo. Replay and live are separate. Live start is an explicit POST."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAB = Path(os.environ.get(
    "SUCCESS1_LAB",
    "/home/host/page-dmh/machenta_exp/handoff_arch_lab"))
LIVE = LAB / "runs_lilo/r188/live"
RUNS = LAB / "runs_lilo/r188/chains"
LEDGER = LAB / "runs_lilo/r188/budget_D.json"
PY = os.environ.get(
    "SUCCESS1_SIM_PYTHON",
    "/home/host/page-dmh/openwam_harness/envs/rpent/bin/python")
HOST = os.environ.get("SUCCESS1_WEB_HOST", "127.0.0.1")
PORT = int(os.environ.get("SUCCESS1_WEB_PORT", "8765"))
RESULT = ROOT / "evidence/r186/RESULT.json"
VIDEO = ROOT / "evidence/r186/chain.mp4"
WRIST = ROOT / "evidence/r186/frames/test_lift_wrist.png"

DEV_RUNS = {
    "1": {
        "run_id": os.environ.get("SUCCESS1_DEV_INIT1", "C_6to1to7_r188d_init1"),
        "plan": Path(os.environ.get(
            "SUCCESS1_DEV_INIT1_PLAN",
            str(LAB / "runs_lilo/r188/plans/C_6to1to7_r188d_init1.json"))),
    },
    "2": {
        "run_id": os.environ.get("SUCCESS1_DEV_INIT2", "C_6to1to7_r188d_init2"),
        "plan": Path(os.environ.get(
            "SUCCESS1_DEV_INIT2_PLAN",
            str(LAB / "runs_lilo/r188/plans/C_6to1to7_r188d_init2.json"))),
    },
}

LOCK = threading.Lock()
STATE = {
    "mode": None,
    "phase": "idle",
    "init": None,
    "run_id": None,
    "proc": None,
    "error": "",
    "started_at": None,
}


def _replay_status() -> dict:
    doc = json.loads(RESULT.read_text())
    return {
        "mode": "replay",
        "phase": "loaded",
        "live_available": False,
        "run_id": doc.get("run_id"),
        "video": "/media/chain.mp4",
        "wrist": "/media/wrist.png",
        "conjunction": doc.get("final_conjunction_passed") is True,
        "physical_steps": (doc.get("physical_steps") or {}).get("total"),
        "stages": doc.get("stages") or [],
        "owner": "回放记录",
        "detail": {
            "run_id": doc.get("run_id"),
            "label": doc.get("label"),
            "joint_passed_original": doc.get("joint_passed_original"),
            "joint_anomaly": doc.get("joint_anomaly"),
        },
    }


def _frame() -> dict:
    path = LIVE / "frame.json"
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return {}


def _verdict(run_id: str | None) -> dict | None:
    if not run_id:
        return None
    path = RUNS / run_id / "verdict.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return None


def _live_status() -> dict:
    with LOCK:
        phase = STATE["phase"]
        run_id = STATE["run_id"]
        proc = STATE["proc"]
        error = STATE["error"]
        init = STATE["init"]
        started = STATE["started_at"]
    alive = proc is not None and proc.poll() is None
    if phase == "running" and proc is not None and not alive:
        phase = "finished"
        with LOCK:
            if STATE["phase"] == "running":
                STATE["phase"] = "finished"
    frame = _frame() if run_id and frame_matches(run_id) else {}
    verdict = _verdict(run_id) if phase == "finished" else None
    reporting = (verdict or {}).get("reporting") or {}
    stages = []
    if verdict and verdict.get("stages"):
        for row in verdict["stages"]:
            goal = row.get("goal") or {}
            stages.append({
                "id": row.get("id"),
                "goal_passed": goal.get("passed"),
                "stopped_by": row.get("stopped_by"),
            })
    return {
        "mode": "live",
        "phase": phase,
        "live_available": phase == "loaded",
        "init": init,
        "run_id": run_id,
        "seq": frame.get("seq"),
        "stage": frame.get("stage"),
        "owner": frame.get("owner") or ("实时执行" if alive else "—"),
        "frame_t": frame.get("t"),
        "agent": "/media/live/agent.jpg" if (LIVE / "agent.jpg").is_file() and frame.get("run_id") == run_id else "",
        "wrist": "/media/live/wrist.jpg" if (LIVE / "wrist.jpg").is_file() and frame.get("run_id") == run_id else "",
        "conjunction": reporting.get("final_conjunction"),
        "stop_reason": None if verdict is None else verdict.get("stop_reason"),
        "stages": stages,
        "error": error,
        "started_at": started,
        "running": alive,
    }


def frame_matches(run_id: str) -> bool:
    meta = _frame()
    return meta.get("run_id") == run_id


def _start_live(init: str) -> tuple[int, dict]:
    spec = DEV_RUNS.get(str(init))
    if spec is None:
        return 400, {"error": "这个开发批次只允许 init 1 和 init 2"}
    if not spec["plan"].is_file() or not LEDGER.is_file():
        return 400, {"error": "计划或 D 账本不存在"}
    with LOCK:
        if STATE["phase"] == "running":
            return 409, {"error": "已有链在运行"}
        if STATE["phase"] != "loaded" or STATE["mode"] != "live" or STATE["init"] != str(init):
            return 409, {"error": "未加载该初态，不能开始"}
        run_id = spec["run_id"]
        if (RUNS / run_id / "verdict.json").is_file():
            return 409, {"error": "该 run_id 已有结果，不能覆盖"}
        LIVE.mkdir(parents=True, exist_ok=True)
        for name in ("agent.jpg", "wrist.jpg", "frame.json"):
            target = LIVE / name
            if target.exists():
                target.unlink()
        env = os.environ.copy()
        env.update({
            "CUDA_VISIBLE_DEVICES": "2",
            "MUJOCO_GL": "egl",
            "PYOPENGL_PLATFORM": "egl",
            "LIBERO_CONFIG_PATH": str(LAB / "lab/envdeps/b5/config"),
            "SUCCESS1_LIVE_DIR": str(LIVE),
            "PYTHONUNBUFFERED": "1",
        })
        cmd = [
            PY, "-u", str(ROOT / "scripts/run_lilo_bapl_chain.py"),
            "--profile", "C",
            "--run-id", run_id,
            "--stages", "cheese_to_bowl,bowl_to_stove,turn_on_stove",
            "--plan", str(spec["plan"]),
            "--execute",
            "--policy-url", "http://127.0.0.1:14565",
            "--ledger", str(LEDGER),
            "--transport", "gen_server",
            "--runs-root", str(RUNS),
        ]
        log_dir = LAB / "runs_lilo/r188/logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_handle = open(log_dir / f"{run_id}.log", "w")
        proc = subprocess.Popen(
            cmd, cwd=str(LAB), env=env,
            stdout=log_handle, stderr=subprocess.STDOUT,
            start_new_session=True)
        STATE.update({
            "phase": "running",
            "run_id": run_id,
            "proc": proc,
            "error": "",
            "started_at": time.time(),
        })
    return 200, {"ok": True, "run_id": run_id}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, payload: dict) -> None:
        self._send(code, json.dumps(payload).encode(), "application/json")

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/api/status":
            with LOCK:
                mode = STATE["mode"]
            if mode == "live":
                self._json(200, _live_status())
            elif mode == "replay":
                self._json(200, _replay_status())
            else:
                self._json(200, {"mode": None, "phase": "idle", "live_available": False})
            return
        if path in ("/", "/index.html"):
            self._send(200, (ROOT / "web/index.html").read_bytes(), "text/html; charset=utf-8")
            return
        if path == "/app.js":
            self._send(200, (ROOT / "web/app.js").read_bytes(), "text/javascript; charset=utf-8")
            return
        if path == "/media/chain.mp4" and VIDEO.is_file():
            self._send(200, VIDEO.read_bytes(), "video/mp4")
            return
        if path == "/media/wrist.png" and WRIST.is_file():
            self._send(200, WRIST.read_bytes(), "image/png")
            return
        if path == "/media/live/agent.jpg" and (LIVE / "agent.jpg").is_file():
            self._send(200, (LIVE / "agent.jpg").read_bytes(), "image/jpeg")
            return
        if path == "/media/live/wrist.jpg" and (LIVE / "wrist.jpg").is_file():
            self._send(200, (LIVE / "wrist.jpg").read_bytes(), "image/jpeg")
            return
        self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw.decode() or "{}")
        except json.JSONDecodeError:
            self._json(400, {"error": "bad json"})
            return
        if path == "/api/load":
            mode = body.get("mode")
            if mode == "replay":
                with LOCK:
                    if STATE["phase"] == "running":
                        self._json(409, {"error": "运行中不能换场景"})
                        return
                    STATE.update({"mode": "replay", "phase": "loaded", "init": None,
                                  "run_id": None, "error": ""})
                self._json(200, _replay_status())
                return
            if mode == "live":
                init = str(body.get("init"))
                if init not in DEV_RUNS:
                    self._json(400, {"error": "实时开发批次只允许 init 1 和 init 2"})
                    return
                with LOCK:
                    if STATE["phase"] == "running":
                        self._json(409, {"error": "运行中不能换场景"})
                        return
                    STATE.update({"mode": "live", "phase": "loaded", "init": init,
                                  "run_id": None, "proc": None, "error": ""})
                self._json(200, _live_status())
                return
            self._json(400, {"error": "mode 必须是 replay 或 live"})
            return
        if path == "/api/start":
            with LOCK:
                mode = STATE["mode"]
                init = STATE["init"]
                phase = STATE["phase"]
            if mode != "live":
                self._json(409, {"error": "回放不能启动机器人"})
                return
            if phase != "loaded":
                self._json(409, {"error": "未加载不能开始"})
                return
            code, payload = _start_live(init)
            self._json(code, payload)
            return
        if path == "/api/stop":
            with LOCK:
                proc = STATE["proc"]
                phase = STATE["phase"]
            if phase != "running" or proc is None or proc.poll() is not None:
                self._json(409, {"error": "当前没有在运行的链"})
                return
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            with LOCK:
                STATE["phase"] = "finished"
                STATE["error"] = "已停止。现场保留，链内没有 reset。"
            self._json(200, _live_status())
            return
        if path == "/api/reset":
            with LOCK:
                if STATE["phase"] == "running":
                    self._json(409, {"error": "运行中不能 reset"})
                    return
                STATE.update({"mode": None, "phase": "idle", "init": None,
                              "run_id": None, "proc": None, "error": ""})
            self._json(200, {"mode": None, "phase": "idle"})
            return
        self._json(404, {"error": "not found"})

    def log_message(self, fmt: str, *args) -> None:
        return


def main() -> None:
    if HOST not in ("127.0.0.1", "localhost"):
        raise SystemExit("refusing a non-local bind")
    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    print(json.dumps({"host": HOST, "port": PORT}))
    httpd.serve_forever()


if __name__ == "__main__":
    main()

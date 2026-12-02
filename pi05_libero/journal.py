"""Journals, evidence files and the verdict/record split.

Layout of one chain, with no two writers sharing a path:

    runs_pi05/<chain>/journal.jsonl      append-only event log
    runs_pi05/<chain>/verdict.json       the decision, written and fsynced first
    runs_pi05/<chain>/evidence/env.json      reset/step/native-goal reads
    runs_pi05/<chain>/evidence/policy.json   generations, chunk counters
    runs_pi05/<chain>/evidence/connector.json measured transit
    runs_pi05/<chain>/evidence/goals.json    stage goals + prior objective
    runs_pi05/<chain>/evidence/takeover.json candidate conditions
    runs_pi05/<chain>/report.json        human-readable summary, written LAST
    runs_pi05/<chain>/report_error.json  only if building the report raised

The verdict is durable before anything else is written, so a failure while
producing the report can never overwrite or erase a decision that already
landed on disk.  Every write goes through a temp file + ``os.replace``, so a
reader never sees a half-written JSON document.
"""

from __future__ import annotations

import json
import os
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs_pi05"


def _atomic_write(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    for attempt in (0, 1):
        try:
            with open(tmp, "w") as handle:
                json.dump(payload, handle, indent=1, default=str)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, path)
            return path
        except ValueError as exc:
            # A recording bug must not destroy the run: r196/init1c lost a
            # whole stage to "Circular reference detected" while writing the
            # carry evidence, after the carry itself had already been judged.
            # The second attempt keeps the readable repr instead of the tree.
            if attempt or "Circular reference" not in str(exc):
                raise
            payload = {"serialisation_error": f"{type(exc).__name__}: {exc}",
                       "note": "the evidence tree contained a cycle; this is its repr",
                       "repr": repr(payload)[:400000]}
    return path


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ChainJournal:
    def __init__(self, chain: str, *, root: str | Path | None = None, suffix: str = ""):
        base = Path(root) if root else RUNS
        self.dir = base / f"{chain}{suffix}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.evidence_dir = self.dir / "evidence"
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "journal.jsonl"
        self._closed = False
        self.write("chain_open", chain=chain)

    # ---- paths ---------------------------------------------------------
    def evidence(self, name: str) -> Path:
        return self.evidence_dir / f"{name}.json"

    @property
    def verdict_path(self) -> Path:
        return self.dir / "verdict.json"

    @property
    def report_path(self) -> Path:
        return self.dir / "report.json"

    def paths(self) -> dict:
        evidence = sorted((path.name for path in self.evidence_dir.glob("*.json")), key=str)
        return {
            "dir": str(self.dir),
            "journal": str(self.path),
            "verdict": str(self.verdict_path),
            "evidence_dir": str(self.evidence_dir),
            "evidence": [str(self.evidence_dir / name) for name in evidence],
            "report": str(self.report_path),
            "report_error": str(self.dir / "report_error.json"),
        }

    # ---- events --------------------------------------------------------
    def write(self, event: str, **fields) -> None:
        row = {"event": event, "at": _now(), **fields}
        with open(self.path, "a") as handle:
            handle.write(json.dumps(row, default=str) + "\n")
            handle.flush()

    def dump(self, name: str, payload: Any) -> Path:
        return _atomic_write(self.dir / name, payload)

    def dump_evidence(self, name: str, payload: Any) -> Path:
        return _atomic_write(self.evidence(name), payload)

    # ---- the ordered record -------------------------------------------
    def write_verdict(self, verdict: dict) -> Path:
        """Durable first.  A later report failure cannot undo this.

        The decision file is written **before** the journal event, and the
        journal event is best-effort: a full disk or a broken log handle must not
        cost a decision that already exists in memory.  A log failure is
        returned on the verdict as ``journal_write_error`` instead.
        """
        path = _atomic_write(self.verdict_path, verdict)
        try:
            self.write("verdict", **{k: v for k, v in verdict.items()
                                     if isinstance(v, (str, bool, int, float, type(None)))})
        except Exception as exc:  # noqa: BLE001 - the verdict already landed
            verdict["journal_write_error"] = f"{type(exc).__name__}: {exc}"
        return path

    def write_report(self, builder) -> Path | None:
        """Build the report last; a raise is recorded, never propagated."""
        started = time.perf_counter()
        try:
            payload = builder() if callable(builder) else builder
            payload = dict(payload)
            payload.setdefault("built_at", _now())
            payload["build_wall_s"] = round(time.perf_counter() - started, 4)
            path = _atomic_write(self.report_path, payload)
            self.write("report", path=str(path))
            return path
        except Exception as exc:  # noqa: BLE001 - the verdict already landed
            _atomic_write(self.dir / "report_error.json", {
                "error": f"{type(exc).__name__}: {exc}",
                "trace": traceback.format_exc()[-2000:],
                "at": _now(),
                "verdict_preserved": self.verdict_path.exists(),
            })
            self.write("report_error", error=f"{type(exc).__name__}: {exc}")
            return None

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.write("chain_close")


__all__ = ["RUNS", "ChainJournal"]

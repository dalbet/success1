#!/usr/bin/env python3
"""Freeze the initial state a B/C batch is allowed to start from.

Why this exists
---------------
Round 7 ran ``B_6to1_v6`` and ``C_6to1_v6b`` with the same ``seed=0`` and
``init_index=0`` and still started in two different physical worlds: the static
fixtures (``wooden_cabinet_1_main``, ``flat_stove_1_main``, ``wine_rack_1_main``)
differed by up to 12.54 mm.  In LIBERO those are *static* bodies -- their pose is
``model.body_pos`` / ``model.body_quat``, not qpos -- so

* ``set_init_state`` never restores them (it only writes qpos/qvel/time), and
* the placement samplers redraw them from the legacy global ``np.random``,
  which robosuite 1.5.2's ``self.seed`` attribute shadowing left unseeded.

So "same process" and "same seed" are both weaker than "same initial state".
This script produces the two things a stage needs before it may be charged:

1. a **frozen record** of one start state (init file + index + sha256, robot
   qpos/qvel, every joint qpos, gripper opening, controller state, RNG sources,
   and two clean digests: restored state vs static fixture layout);
2. a **cross-process reproduction check**: a second process builds an env with
   the frozen layout applied and must reproduce both digests exactly.

It never calls a policy, never calls the connector and never touches the ledger.

Usage
-----
    # run 1: sampled start, writes the freeze document
    python scripts/freeze_init_state.py --label p1 \
        --out runs_lilo/init_state_freeze/p1.json \
        --freeze runs_lilo/init_state_freeze/frozen.json

    # run 2 (a separate process): apply the frozen layout and verify
    python scripts/freeze_init_state.py --label p2 \
        --out runs_lilo/init_state_freeze/p2.json \
        --verify-against runs_lilo/init_state_freeze/frozen.json

    # optionally compare the frozen start with the historical baseline scene
    ... --baseline-snapshot runs_lilo/chains/A_baseline_6_v1/journal.jsonl
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lilo_bapl.env_inproc import InProcessLiberoEnv     # noqa: E402

DEFAULT_FIXTURE_ROOTS = ("wooden_cabinet_1_main", "flat_stove_1_main",
                         "wine_rack_1_main")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", required=True, help="name of this process' run")
    parser.add_argument("--out", required=True, help="where to write this run's record")
    parser.add_argument("--freeze", default="",
                        help="write the frozen document here (run 1 only)")
    parser.add_argument("--verify-against", default="",
                        help="frozen document to reproduce and verify against (run 2)")
    parser.add_argument("--baseline-snapshot", default="",
                        help="journal.jsonl of a historical run to diff the scene against")
    parser.add_argument("--suite", default="libero_goal")
    parser.add_argument("--task", type=int, default=6)
    parser.add_argument("--init-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--settle-steps", type=int, default=10)
    parser.add_argument("--fixture-root", action="append", default=[])
    return parser.parse_args()


def _stack_identity() -> dict:
    """Which interpreter and which LIBERO overlay produced this record.

    The first attempt at this freeze used a different venv (robosuite 1.4.0),
    which builds a differently named gripper (``gripper0_eef`` instead of
    ``gripper0_right_eef``) and therefore cannot produce comparable digests.
    Recording the stack makes that mistake visible instead of silent.
    """
    import os

    out: dict = {"PYTHONPATH": os.environ.get("PYTHONPATH"),
                 "LIBERO_CONFIG_PATH": os.environ.get("LIBERO_CONFIG_PATH"),
                 "MUJOCO_GL": os.environ.get("MUJOCO_GL")}
    try:
        import robosuite
        out["robosuite"] = getattr(robosuite, "__version__", None)
        out["robosuite_path"] = robosuite.__file__
    except Exception as exc:  # noqa: BLE001 - evidence only
        out["robosuite_error"] = f"{type(exc).__name__}: {exc}"
    try:
        import mujoco
        out["mujoco"] = getattr(mujoco, "__version__", None)
    except Exception as exc:  # noqa: BLE001
        out["mujoco_error"] = f"{type(exc).__name__}: {exc}"
    try:
        import libero
        out["libero_path"] = libero.__file__
    except Exception as exc:  # noqa: BLE001
        out["libero_error"] = f"{type(exc).__name__}: {exc}"
    return out


def _read_baseline_snapshot(path: str) -> dict | None:
    """The last ``reset`` event of a journal, or ``None``."""
    found = None
    try:
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("event") == "reset":
                found = event.get("scene") or {}
    except Exception:  # noqa: BLE001 - evidence only
        return None
    return found


def _scene_delta(live: dict, baseline: dict) -> dict:
    """Per-body world-position difference against a historical reset snapshot."""
    if not baseline:
        return {"available": False}
    old = baseline.get("bodies_full") or baseline.get("bodies") or {}
    new = live.get("bodies_full") or {}
    rows, worst = [], 0.0
    for name, pos in sorted(old.items()):
        now = new.get(name)
        if not now:
            rows.append({"body": name, "available": False})
            continue
        delta = [round(float(b) - float(a), 9) for a, b in zip(pos[:3], now[:3])]
        dist = float(sum(v * v for v in delta) ** 0.5)
        worst = max(worst, dist)
        rows.append({"body": name, "delta_m": delta, "distance_m": round(dist, 9)})
    return {"available": True, "source": "historical reset event",
            "max_distance_m": round(worst, 9),
            "n_bodies": len(rows),
            "rows": rows}


def main() -> int:
    args = parse_args()
    roots = tuple(args.fixture_root or DEFAULT_FIXTURE_ROOTS)
    expected = None
    layout = None
    if args.verify_against:
        doc = json.loads(Path(args.verify_against).read_text())
        expected = doc.get("expected_digests") or None
        layout = doc.get("frozen_fixture_layout") or None
        if not expected:
            print(json.dumps({"ok": False, "why": "the freeze document has no digests"},
                             indent=1))
            return 2
    env = InProcessLiberoEnv(suite=args.suite, task_id=args.task,
                             init_index=args.init_index, seed=args.seed,
                             settle_steps=args.settle_steps,
                             render=False, fixture_roots=roots,
                             frozen_fixture_layout=layout)
    try:
        env.reset()
        init_state = env.init_state or {}
        scene = env.scene_identity()
        tcp_pos, tcp_rot = env.tcp_pose()
        from lilo_bapl.env_inproc import mat2quat
        record = {
            "label": args.label,
            "ok": None,
            "python": sys.version.split()[0],
            "executable": sys.executable,
            "platform": platform.platform(),
            "stack": _stack_identity(),
            "suite": args.suite,
            "task_id": int(args.task),
            "init_index": int(args.init_index),
            "seed": int(args.seed),
            "settle_steps": int(args.settle_steps),
            "fixture_roots": list(roots),
            "init_file": init_state.get("init_file"),
            "model": init_state.get("model"),
            "settle": init_state.get("settle"),
            "robot": init_state.get("robot"),
            "joints": init_state.get("joints"),
            "controller": init_state.get("controller"),
            "rng": init_state.get("rng"),
            "fixtures": init_state.get("fixtures"),
            "digests": init_state.get("digests"),
            "digest_meaning": init_state.get("digest_meaning"),
            "reproducible": init_state.get("reproducible"),
            "tcp": {"pos": [round(float(v), 9) for v in tcp_pos],
                    "quat": mat2quat(tcp_rot)},
            "scene": scene,
        }
        if args.verify_against:
            verdict = env.verify_init_state(expected)
            record["verification"] = verdict
            record["ok"] = bool(verdict.get("ok"))
            record["verified_against"] = args.verify_against
        else:
            record["ok"] = True
            record["note"] = ("sampled start; feed this run's layout into the freeze "
                              "document and reproduce it in a second process")
        if args.baseline_snapshot:
            baseline = _read_baseline_snapshot(args.baseline_snapshot)
            record["baseline_scene_delta"] = _scene_delta(scene, baseline)
    finally:
        env.close()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1))

    if args.freeze:
        digests = record.get("digests") or {}
        frozen = {
            "schema": "handoff_arch_lab.init_state_freeze.v1",
            "declared_at": record.get("label"),
            "source_run": str(out),
            "suite": args.suite,
            "task_id": int(args.task),
            "init_index": int(args.init_index),
            "seed": int(args.seed),
            "settle_steps": int(args.settle_steps),
            "fixture_roots": list(roots),
            "init_file": record.get("init_file"),
            "expected_digests": {
                "init_state": digests.get("init_state"),
                "fixture_layout_local": digests.get("fixture_layout_local"),
            },
            "frozen_fixture_layout": {
                name: {"pos": value.get("pos"), "quat": value.get("quat")}
                for name, value in ((record.get("fixtures") or {}).get("layout") or {})
                                     .get("roots", {}).items()
                if value.get("pos") is not None
            },
            "expectation_meaning": {
                "init_state": "robot qpos/qvel + every joint qpos + gripper qpos at 1e-9",
                "fixture_layout_local": "model.body_pos/body_quat of the declared fixtures",
            },
            "excluded_from_digests": ["wall clock", "pid", "reset counters",
                                      "service uptime", "camera frames"],
            "procedure": [
                "seed the legacy global np.random with seed, immediately before reset()",
                "reset() once per chain (a second reset raises)",
                "set_init_state(init file entry init_index)",
                "apply the frozen fixture layout to model.body_pos/body_quat",
                "settle with settle_steps zero actions and an open gripper",
                "record digests; never compare across stages, a chain resets once",
            ],
            "reproduced_by": "scripts/freeze_init_state.py --verify-against <this file>",
        }
        path = Path(args.freeze)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(frozen, indent=1))

    print(json.dumps({
        "label": record["label"],
        "ok": record["ok"],
        "digests": record.get("digests"),
        "verification": record.get("verification"),
        "out": str(out),
        "baseline_max_delta_m": ((record.get("baseline_scene_delta") or {})
                                 .get("max_distance_m")),
    }, indent=1))
    return 0 if record.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())

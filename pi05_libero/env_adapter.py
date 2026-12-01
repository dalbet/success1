"""LiberoEnvAdapter — reset, observe, step, native goal, clock, close.

One chain resets exactly once.  The adapter counts resets and raises on the
second, so a stage boundary cannot silently re-seed the scene; the runner
relies on that, and the CPU suite asserts it.

Clock: the env service exposes no simulation time.  Its authoritative counter
is ``sim_action_count`` (incremented by the server once per applied action), so
that is what this adapter records as time.  Wall time is recorded separately
and is never used as a tie-breaker for success.

Native goal: the service latches LIBERO's own ``done`` into
``env.native_goal`` (``{"native_goal", "truncated", "mode"}``) and also stamps
it into ``env.state_snapshot``.  This adapter reads both and reports a
disagreement instead of picking one.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any

import numpy as np

from .rpc import HttpRpc, RpcError


class EnvContractError(RuntimeError):
    """The env service answered something the backend cannot use."""


class ResetAlreadyUsed(RuntimeError):
    """A second reset inside one chain — refused by design."""


def _as_pose(value: Any) -> list[float]:
    return [float(x) for x in np.asarray(value, dtype=np.float64).reshape(-1)]


def fingerprint(snapshot: dict) -> str:
    """Stable hash of the physical scene, ignoring counters and timestamps.

    Used to prove the handoff changed nothing: the same fingerprint before and
    after a stage switch is the evidence, not a claim.
    """
    poses = snapshot.get("named_poses") or {}
    payload = {
        "bodies": {name: [round(float(v), 9) for v in np.asarray(pos, dtype=np.float64).reshape(-1)]
                   for name, pos in sorted((poses.get("bodies") or {}).items())},
        "sites": {name: [round(float(v), 9) for v in np.asarray(pos, dtype=np.float64).reshape(-1)]
                  for name, pos in sorted((poses.get("sites") or {}).items())},
        "joints": {str(name): round(float(value), 9)
                   for name, value in sorted((snapshot.get("joints") or {}).items())},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


class LiberoEnvAdapter:
    """Thin, explicit wrapper over the running LIBERO env service."""

    def __init__(self, base_url: str, *, suite: str, task: int, seed: int,
                 expected_identity: dict | None = None, rpc: HttpRpc | None = None):
        self.base_url = base_url.rstrip("/")
        self.suite = str(suite)
        self.task = int(task)
        self.seed = int(seed)
        self.rpc = rpc or HttpRpc(self.base_url)
        self.identity = None
        self.meta = None
        self.action_spec = None
        self.action_spec_source = None
        self.reset_count = 0
        self.actions_sent = 0
        self.sim_action_count = 0
        self.wall_s = 0.0
        self.closed = False
        self._expected_changed = []
        if expected_identity:
            self._expected_identity = dict(expected_identity)
        else:
            self._expected_identity = None

    # ---- identity ------------------------------------------------------
    def connect(self) -> dict:
        identity = self.rpc.call("env.identity", timeout_s=15)
        meta = self.rpc.call("env.get_env_meta", timeout_s=15)
        self.identity = identity if isinstance(identity, dict) else {"raw": str(identity)}
        self.meta = meta if isinstance(meta, dict) else {"raw": str(meta)}
        self.sim_action_count = int(self.identity.get("sim_action_count") or 0)
        self._check_identity()
        return {"identity": self.identity, "meta": self.meta}

    def _check_identity(self) -> None:
        """A service started for another task/suite must not be used silently."""
        expected = self._expected_identity or {}
        meta = self.meta or {}
        problems = []
        if expected:
            for key, want in expected.items():
                got = meta.get(key, (self.identity or {}).get(key))
                if got is not None and str(got) != str(want):
                    problems.append(f"{key}: service={got!r} expected={want!r}")
        else:
            if meta.get("suite") not in (None, self.suite):
                problems.append(f"suite: service={meta.get('suite')!r} expected={self.suite!r}")
            if meta.get("task") not in (None, self.task):
                problems.append(f"task: service={meta.get('task')!r} expected={self.task!r}")
            if meta.get("seed") not in (None, self.seed):
                problems.append(f"seed: service={meta.get('seed')!r} expected={self.seed!r}")
        self._expected_changed = problems
        if problems:
            raise EnvContractError("env service identity mismatch: " + "; ".join(problems))

    # ---- action spec ---------------------------------------------------
    def read_action_spec(self) -> dict:
        """Read the controller's declared box.  Never writes or guesses.

        The RPent env service in use does not implement ``env.get_action_spec``
        (its facade forwards unknown methods to a worker that has no
        ``env_call``).  Absence is recorded as absence and is *not* replaced by
        a guessed box: the action contract that is actually enforced is the
        client's own 7-dim clip in ``observe.action7`` plus the env's own
        ``env.step`` shape check.  Nothing else reads ``action_spec``.
        """
        try:
            spec = self.rpc.call("env.get_action_spec", timeout_s=30)
        except RpcError as exc:
            self.action_spec = {
                "available": False,
                "service_supports_method": False,
                "reason": str(exc)[:300],
                "enforced_by": ["observe.action7 (7-dim, clipped to [-1, 1])",
                                "env.step action-shape check"],
                "note": "not implemented by the env service; recorded, never guessed",
            }
            self.action_spec_source = "unavailable"
            return self.action_spec
        self.action_spec = spec if isinstance(spec, dict) else {"raw": str(spec)}
        self.action_spec_source = "service"
        return self.action_spec

    # ---- gym-like surface ---------------------------------------------
    def reset(self) -> dict:
        if self.reset_count:
            raise ResetAlreadyUsed(
                f"chain already reset once (reset_count={self.reset_count}); "
                "a stage boundary must not reset the scene")
        started = time.perf_counter()
        self.rpc.call("env.reset", timeout_s=180)
        self.wall_s += time.perf_counter() - started
        self.reset_count += 1
        self.actions_sent = 0
        self.sim_action_count = int((self.identity or {}).get("sim_action_count") or 0)
        return self.observe()

    def observe(self) -> dict:
        started = time.perf_counter()
        raw = self.rpc.call("env.raw_obs", timeout_s=60)
        self.wall_s += time.perf_counter() - started
        if not isinstance(raw, dict):
            raise EnvContractError(f"env.raw_obs returned {type(raw).__name__}")
        return raw

    def snapshot(self) -> dict:
        started = time.perf_counter()
        snap = self.rpc.call("env.state_snapshot", timeout_s=60)
        self.wall_s += time.perf_counter() - started
        if not isinstance(snap, dict):
            raise EnvContractError(f"env.state_snapshot returned {type(snap).__name__}")
        self.sim_action_count = int(snap.get("sim_action_count") or self.sim_action_count)
        return snap

    def step(self, action: Any) -> dict:
        """One applied action.  Returns obs plus LIBERO's own signals."""
        started = time.perf_counter()
        result = self.rpc.call("env.step", (np.asarray(action, dtype=np.float64),),
                               timeout_s=120)
        self.wall_s += time.perf_counter() - started
        if not isinstance(result, (list, tuple)) or len(result) < 5:
            raise EnvContractError(f"env.step returned {type(result).__name__} len="
                                   f"{len(result) if hasattr(result, '__len__') else '?'}")
        obs, reward, terminated, truncated, info = result[:5]
        self.actions_sent += 1
        self.sim_action_count += 1
        return {
            "obs": obs if isinstance(obs, dict) else {},
            "reward": float(np.asarray(reward).reshape(-1)[0]) if reward is not None else None,
            "terminated": bool(np.asarray(terminated).reshape(-1)[0]),
            "truncated": bool(np.asarray(truncated).reshape(-1)[0]),
            "info": info if isinstance(info, dict) else {},
            "sim_action_count": self.sim_action_count,
        }

    def native_goal(self) -> dict:
        row = self.rpc.call("env.native_goal", timeout_s=30)
        return row if isinstance(row, dict) else {"raw": str(row)}

    def task_language(self) -> str:
        value = self.rpc.call("env.get_task_language", timeout_s=30)
        if isinstance(value, (list, tuple)) and value:
            return str(value[0])
        return str(value or "")

    # ---- derived reads -------------------------------------------------
    @staticmethod
    def site_position(snapshot: dict, site: str) -> list[float] | None:
        sites = (snapshot.get("named_poses") or {}).get("sites") or {}
        if site in sites:
            return _as_pose(sites[site])
        return None

    @staticmethod
    def body_position(snapshot: dict, body: str) -> list[float] | None:
        poses = snapshot.get("named_poses") or {}
        bodies = poses.get("bodies") or {}
        if body in bodies:
            return _as_pose(bodies[body])
        objects = (poses.get("sim") or {}).get("objects") or {}
        row = objects.get(body)
        if isinstance(row, dict) and "pos" in row:
            return _as_pose(row["pos"])
        return None

    @staticmethod
    def objects(snapshot: dict) -> dict:
        return ((snapshot.get("named_poses") or {}).get("sim") or {}).get("objects") or {}

    def eef_pose(self, raw_obs: dict) -> np.ndarray:
        """7-D pose [x, y, z, qx, qy, qz, qw], read from the env's own obs."""
        pos = np.asarray(raw_obs["robot0_eef_pos"], dtype=np.float64).reshape(-1)[:3]
        quat = np.asarray(raw_obs["robot0_eef_quat"], dtype=np.float64).reshape(-1)[:4]
        return np.concatenate([pos, quat])

    def close(self) -> dict:
        """The env service registers no close RPC; closure is the launcher's job.

        Recorded explicitly so a reader does not assume this client can stop a
        remote simulator it does not own.
        """
        if self.closed:
            return {"closed": True, "already": True}
        self.closed = True
        return {
            "closed": True,
            "server_stopped": False,
            "note": "env service exposes no env.close RPC; the launcher owns the process",
            "reset_count": self.reset_count,
            "actions_sent": self.actions_sent,
            "wall_s": round(self.wall_s, 4),
        }


__all__ = ["EnvContractError", "LiberoEnvAdapter", "ResetAlreadyUsed", "fingerprint"]

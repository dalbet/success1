"""MotionConnector — a real, executed transit; never a state write.

The connector exists so the policy can start stage 2 near the target instead of
crawling there from wherever stage 1 ended.  It is a **closed-loop proportional
position controller** that emits the same 7-D OSC commands the policy emits, one
action at a time, through ``env.step``.  Every step advances physics and the
service's ``sim_action_count``; nothing here writes a pose, a joint, an object
or a controller reference.

What it is not
--------------
* It is **not** LiLo.  LiLo learns a reaching policy; this is a hand-written
  geometric transit with declared gains.  B is therefore "LiLo-inspired".
* It has **no collision planning**.  LIBERO's OSC controller will push through
  what it can and the arm can collide; the connector records the measured path
  and the takeover gate (mode C) can refuse to hand over if it did not converge.
* It needs an **oracle target**: the object's pose comes from the simulator's
  own state read, so a run that uses it is an oracle diagnostic
  (``oracle_geometry: true``), not autonomous perception.

Production guard: with no planner configured the connector raises
``ConnectorBlocked`` and the runner stops with ``connector_blocked_no_planner``.
It never returns a synthetic success.
"""

from __future__ import annotations

import numpy as np

from . import observe


class ConnectorBlocked(RuntimeError):
    """No usable planner / target.  A stop reason, not a failure to retry."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


class CartesianTransitPlanner:
    """Declared, deterministic proportional controller.  Pure function of poses."""

    name = "cartesian_transit_v1"

    def __init__(self, *, gain: float = 1.0, assumed_m_per_command: float = 0.05,
                 max_step_command: float = 1.0):
        self.gain = float(gain)
        self.assumed_m_per_command = float(assumed_m_per_command)
        self.max_step_command = float(max_step_command)

    def declare(self) -> dict:
        return {"planner": self.name, "gain": self.gain,
                "assumed_m_per_command": self.assumed_m_per_command,
                "max_step_command": self.max_step_command,
                "closed_loop": True,
                "collision_planning": False,
                "orientation_control": "none (delta rotation commanded as zero)"}

    def command(self, current_pos: np.ndarray, target_pos: np.ndarray) -> tuple[np.ndarray, float]:
        delta = np.asarray(target_pos, dtype=np.float64)[:3] - np.asarray(current_pos, dtype=np.float64)[:3]
        distance = float(np.linalg.norm(delta))
        if distance < 1e-9:
            return np.zeros(observe.ACTION_DIM, dtype=np.float64), 0.0
        unit = delta / distance
        magnitude = min(distance / self.assumed_m_per_command * self.gain, self.max_step_command)
        action = np.zeros(observe.ACTION_DIM, dtype=np.float64)
        action[:3] = unit * magnitude
        # slot 6 stays 0: "keep the current gripper command" once the fingers are
        # open, so the transit neither grasps nor releases by accident.
        return action, distance


class MotionConnector:
    """Executes one transit and returns the measured evidence."""

    def __init__(self, planner, *, max_steps: int = 40, tolerance_m: float = 0.015,
                 gripper_open_steps: int = 6, stall_window: int = 8,
                 stall_eps_m: float = 0.002, oracle: bool = True):
        self.planner = planner
        self.max_steps = int(max_steps)
        self.tolerance_m = float(tolerance_m)
        self.gripper_open_steps = int(gripper_open_steps)
        self.stall_window = int(stall_window)
        self.stall_eps_m = float(stall_eps_m)
        self.oracle = bool(oracle)

    # ---- target --------------------------------------------------------
    def resolve_target(self, env, *, object_name: str, offset_m) -> dict:
        """Oracle pre-grasp target: object body position + a declared offset."""
        snapshot = env.snapshot()
        position = env.body_position(snapshot, object_name)
        if position is None:
            available = sorted((env.objects(snapshot) or {}).keys())
            raise ConnectorBlocked(
                "connector_target_unavailable",
                f"object {object_name!r} not in env.state_snapshot; visible objects: {available[:20]}")
        target = np.asarray(position, dtype=np.float64)[:3] + np.asarray(offset_m, dtype=np.float64)[:3]
        return {"object": object_name, "object_position_m": [float(x) for x in position[:3]],
                "offset_m": [float(x) for x in np.asarray(offset_m)[:3]],
                "target_m": [float(x) for x in target],
                "source": "env.state_snapshot (oracle)",
                "snapshot_sim_action_count": snapshot.get("sim_action_count")}

    # ---- execution -----------------------------------------------------
    def execute(self, env, *, target: dict, prior_objective_baseline: dict | None = None) -> dict:
        if self.planner is None:
            raise ConnectorBlocked("connector_blocked_no_planner",
                                   "production mode requires an explicit planner")
        goal = np.asarray(target["target_m"], dtype=np.float64)[:3]
        raw = env.observe()
        start_pose = env.eef_pose(raw)
        out = {
            "attempted": True,
            "oracle_geometry": self.oracle,
            "planner": self.planner.declare(),
            "target": target,
            "start_eef_m": [float(x) for x in start_pose[:3]],
            "steps": 0,
            "sim_actions": 0,
            "trace": [],
            "ok": False,
            "reason": None,
            "final_distance_m": None,
            "max_step_translation_m": 0.0,
            "converged": False,
        }
        # 1. open the fingers so stage 2 starts graspable
        open_action = np.zeros(observe.ACTION_DIM, dtype=np.float64)
        open_action[6] = -1.0
        for _ in range(self.gripper_open_steps):
            step = env.step(open_action)
            out["steps"] += 1
            out["sim_actions"] += 1
            if step["terminated"] or step["truncated"]:
                out.update({"reason": "connector_env_terminal",
                            "detail": "environment ended during the open-gripper phase"})
                return out
        out["gripper_open_actions"] = self.gripper_open_steps

        # 2. closed-loop transit
        previous = np.asarray(start_pose[:3], dtype=np.float64)
        history = [float(np.linalg.norm(start_pose[:3] - goal))]
        raw = env.observe()
        current_pose = env.eef_pose(raw)
        distance = float(np.linalg.norm(current_pose[:3] - goal))
        while distance > self.tolerance_m and out["steps"] < self.max_steps:
            action, commanded_distance = self.planner.command(current_pose[:3], goal)
            step = env.step(action)
            out["steps"] += 1
            out["sim_actions"] += 1
            raw = step["obs"] if step["obs"] else env.observe()
            current_pose = env.eef_pose(raw)
            moved = float(np.linalg.norm(current_pose[:3] - previous))
            out["max_step_translation_m"] = max(out["max_step_translation_m"], moved)
            previous = np.asarray(current_pose[:3], dtype=np.float64)
            distance = float(np.linalg.norm(current_pose[:3] - goal))
            history.append(distance)
            out["trace"].append({
                "step": out["steps"],
                "sim_action_count": step["sim_action_count"],
                "command_m": [float(x) for x in action[:3]],
                "eef_m": [float(x) for x in current_pose[:3]],
                "distance_m": round(distance, 6),
                "gripper_cmd": float(action[6]),
            })
            if step["terminated"] or step["truncated"]:
                out.update({"reason": "connector_env_terminal",
                            "detail": "environment ended during the transit",
                            "final_distance_m": round(distance, 6)})
                return out
            if len(history) > self.stall_window:
                recent = history[-self.stall_window:]
                if (recent[0] - recent[-1]) < self.stall_eps_m and distance > self.tolerance_m:
                    out.update({"reason": "connector_stalled",
                                "detail": f"{self.stall_window} steps moved "
                                          f"{recent[0] - recent[-1]:.4f} m",
                                "final_distance_m": round(distance, 6)})
                    return out
        out.update({
            "ok": bool(distance <= self.tolerance_m),
            "converged": bool(distance <= self.tolerance_m),
            "final_distance_m": round(distance, 6),
            "final_eef_m": [float(x) for x in current_pose[:3]],
            "reason": None if distance <= self.tolerance_m else "connector_not_converged",
            "tolerance_m": self.tolerance_m,
            "max_steps": self.max_steps,
        })
        return out


__all__ = ["CartesianTransitPlanner", "ConnectorBlocked", "MotionConnector"]

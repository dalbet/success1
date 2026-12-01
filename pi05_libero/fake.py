"""CPU test doubles for the Pi0.5 + LIBERO backend.

These exist so the orchestration can be exercised without a simulator, a GPU or
a model.  They implement exactly the same surface the runner uses and nothing
more, which is what makes the CPU run evidence about the *runner* and not about
a robot.

Rules that the doubles are built around (and which the suite asserts):

* ``FakeEnv.reset`` refuses a second reset, like ``LiberoEnvAdapter``;
* every action the runner sends is recorded with its ``sim_action_count``, so a
  test can prove which skill produced an action;
* ``FakePolicy`` tags each action with a prompt code in an unused rotation slot,
  so "no stage-1 action was executed after the handoff" is a measurement, not
  an opinion;
* a fake run can never pass itself off as a real one: the runner marks the
  verdict ``simulated`` and the ledger is opened read-only.
"""

from __future__ import annotations

import numpy as np

from . import observe
from .env_adapter import LiberoEnvAdapter, ResetAlreadyUsed

DRAWER_SITE = "wooden_cabinet_1_top_region"
TARGET_OBJECT = "akita_black_bowl_1"
PROMPT_CODES = {"drawer": 1.0, "bowl": 2.0}


def prompt_code(prompt: str) -> float:
    low = str(prompt).lower()
    if "bowl" in low:
        return PROMPT_CODES["bowl"]
    if "drawer" in low:
        return PROMPT_CODES["drawer"]
    return 9.0


class FakeEnv:
    """Deterministic stand-in with the LIBERO adapter's surface.

    ``stage1_moves=False``  the drawer never opens  -> stage-1 goal fails
    ``lose_prior=True``     the drawer closes again -> prior objective lost
    ``native_never=True``   stage 2 never succeeds
    """

    identity = {"service_instance_id": "fake", "scene_generation": 1, "sim_action_count": 0,
                "mode": "fake", "capabilities": ["env.raw_obs", "env.state_snapshot"]}
    meta = {"suite": "libero_goal", "task": 3, "seed": 0, "max_episode_steps": 10000}

    def __init__(self, *, stage1_moves: bool = True, lose_prior: bool = False,
                 native_never: bool = False, include_site: bool = True,
                 force_closed: bool = False, hide_target: bool = False):
        self.stage1_moves = bool(stage1_moves)
        self.lose_prior = bool(lose_prior)
        self.native_never = bool(native_never)
        self.include_site = bool(include_site)
        self.force_closed = bool(force_closed)
        self.hide_target = bool(hide_target)
        self.reset_count = 0
        self.actions_sent = 0
        self.sim_action_count = 0
        self.wall_s = 0.0
        self.closed = False
        self.actions: list[dict] = []
        self.drawer_displacement = 0.0
        self.native = False
        self.connector_phase = False
        self._grasp_steps = 0
        self._reset_state()

    def _reset_state(self) -> None:
        self.eef = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self.quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        self.grip_qpos = np.array([0.04, 0.04], dtype=np.float64)
        self.bowl = np.array([0.30, 0.0, 0.90], dtype=np.float64)
        self.site = np.array([-0.30, 0.0, 0.90], dtype=np.float64)
        self.drawer_displacement = 0.0
        self.native = False
        self.connector_phase = False
        self._grasp_steps = 0
        self.sim_action_count = 0

    # ---- gym-like ------------------------------------------------------
    def reset(self) -> dict:
        if self.reset_count:
            raise ResetAlreadyUsed(
                f"chain already reset once (reset_count={self.reset_count})")
        self._reset_state()
        self.reset_count += 1
        self.actions_sent = 0
        return self.observe()

    def observe(self) -> dict:
        image = np.zeros((256, 256, 3), dtype=np.uint8)
        return {
            "agentview_image": image,
            "robot0_eye_in_hand_image": image.copy(),
            "robot0_eef_pos": self.eef.astype(np.float64).copy(),
            "robot0_eef_quat": self.quat.astype(np.float64).copy(),
            "robot0_gripper_qpos": self.grip_qpos.astype(np.float64).copy(),
            f"{TARGET_OBJECT}_pos": self.bowl.astype(np.float64).copy(),
            "wooden_cabinet_1_pos": np.array([-0.30, 0.0, 0.80], dtype=np.float64),
        }

    def snapshot(self) -> dict:
        sites = {DRAWER_SITE: self.site.copy()} if self.include_site else {}
        objects = {"wooden_cabinet_1": {"pos": [-0.30, 0.0, 0.80], "identified": True}}
        bodies = {"wooden_cabinet_1": np.array([-0.30, 0.0, 0.80])}
        if not self.hide_target:
            objects[TARGET_OBJECT] = {"pos": self.bowl.tolist(), "identified": True}
            bodies[TARGET_OBJECT] = self.bowl.copy()
        return {
            "named_poses": {
                "sites": sites,
                "bodies": bodies,
                "sim": {"objects": objects, "eef_pos": self.eef.tolist(),
                        "eef_quat": self.quat.tolist(),
                        "gripper_opening_m": float(self.grip_qpos.sum())},
            },
            "joints": {"wooden_cabinet_1_top_joint0": -self.drawer_displacement},
            "sim_action_count": self.sim_action_count,
            "native_goal": bool(self.native),
            "truncated": False,
        }

    def step(self, action) -> dict:
        value = np.asarray(action, dtype=np.float64).reshape(-1)
        if value.shape[0] != observe.ACTION_DIM:
            raise AssertionError(f"fake env received a {value.shape} action")
        self.eef = self.eef + value[:3] * 0.05
        closing = float(value[6]) > 0.0
        if self.force_closed:
            self.grip_qpos = np.array([0.005, 0.005])
        elif closing:
            self.grip_qpos = np.array([0.005, 0.005])
        elif float(value[6]) < 0.0:
            self.grip_qpos = np.array([0.04, 0.04])
        self.sim_action_count += 1
        self.actions_sent += 1

        if np.linalg.norm(self.eef - self.site) < 0.06 and closing and self.stage1_moves:
            self.drawer_displacement = min(0.10, self.drawer_displacement + 0.01)
            self.site = np.array([-0.30 + self.drawer_displacement, 0.0, 0.90])
        if np.linalg.norm(self.eef - self.bowl) < 0.06 and closing:
            self._grasp_steps += 1
            if self._grasp_steps >= 3 and not self.native_never:
                self.native = True
                self.bowl = self.bowl + np.array([0.0, 0.0, 0.02])
        if self.lose_prior and self.drawer_displacement > 0 and np.linalg.norm(self.eef - self.site) > 0.15:
            # the drawer slides shut while the hand is away: prior objective lost
            self.drawer_displacement = 0.0
            self.site = np.array([-0.30, 0.0, 0.90])
        self.actions.append({"sim_action_count": self.sim_action_count,
                             "action": [float(x) for x in value],
                             "prompt_code": float(value[3]) * 1000.0})
        return {"obs": self.observe(), "reward": 1.0 if self.native else 0.0,
                "terminated": bool(self.native), "truncated": False,
                "info": {}, "sim_action_count": self.sim_action_count}

    def native_goal(self) -> dict:
        return {"native_goal": bool(self.native), "truncated": False, "mode": "fake"}

    def eef_pose(self, raw_obs: dict) -> np.ndarray:
        return np.concatenate([np.asarray(raw_obs["robot0_eef_pos"], dtype=np.float64)[:3],
                               np.asarray(raw_obs["robot0_eef_quat"], dtype=np.float64)[:4]])

    site_position = staticmethod(LiberoEnvAdapter.site_position)
    body_position = staticmethod(LiberoEnvAdapter.body_position)
    objects = staticmethod(LiberoEnvAdapter.objects)

    def close(self) -> dict:
        self.closed = True
        return {"closed": True, "server_stopped": False}


class FakePolicy:
    """Deterministic 5-action chunks that steer toward the prompt's waypoint."""

    def __init__(self, env: FakeEnv, *, execute_horizon: int = 5,
                 generate_horizon: int = observe.GENERATE_HORIZON,
                 raise_on_prompt: str | None = None, raise_at_call: int | None = None):
        self.env = env
        self.execute_horizon = int(execute_horizon)
        self.generate_horizon = int(generate_horizon)
        self.raise_on_prompt = raise_on_prompt
        self.raise_at_call = raise_at_call
        self.calls = 0
        self.counters = {"generations": 0, "generated_actions": 0, "executed_actions": 0,
                         "discarded_prompt_switch": 0, "discarded_at_reset": 0,
                         "contract_failures": 0}
        self.generation_rows: list[dict] = []
        self.cache_events: list[dict] = []
        self.executed: list[dict] = []
        self.generated: list[dict] = []
        self._queue: list[np.ndarray] = []
        self._prompt: str | None = None

    # ---- lifecycle -----------------------------------------------------
    def start(self) -> dict:
        return {"transport": "fake", "base_url": "memory", "own_token": False,
                "identity": {"status": "ok", "mode": "fake"}}

    def health(self) -> dict:
        return {"status": "ok", "mode": "fake", "reachable": True}

    def reset_cache(self, reason: str) -> dict:
        dropped = len(self._queue)
        self.counters["discarded_at_reset"] += dropped
        self._queue.clear()
        previous, self._prompt = self._prompt, None
        event = {"reason": reason, "dropped_actions": dropped, "previous_prompt": previous,
                 "at_generation": self.counters["generations"]}
        self.cache_events.append(event)
        return event

    def _waypoint(self, prompt: str) -> np.ndarray:
        low = str(prompt).lower()
        if "bowl" in low:
            return self.env.bowl.copy()
        return self.env.site.copy()

    def act(self, raw_obs: dict, prompt: str, *, sim_action_count=None, step_ref=None) -> dict:
        self.calls += 1
        if self.raise_at_call is not None and self.calls == self.raise_at_call:
            raise RuntimeError("fake policy failure requested by the test")
        if self.raise_on_prompt and self.raise_on_prompt in str(prompt):
            from .policy_client import PolicyUnavailable

            raise PolicyUnavailable(f"fake policy refuses prompt {prompt!r}")
        if self._queue and self._prompt != prompt:
            dropped = len(self._queue)
            self.counters["discarded_prompt_switch"] += dropped
            self._queue.clear()
            self.cache_events.append({"reason": "prompt_changed", "dropped_actions": dropped,
                                      "previous_prompt": self._prompt, "prompt": prompt,
                                      "at_generation": self.counters["generations"]})
        if not self._queue:
            chunk = self._generate(prompt)
            self._queue.extend(chunk[1:])
            action = chunk[0]
            self._prompt = prompt
            source = "fresh"
            chunk_row = self.generation_rows[-1]
        else:
            action = self._queue.pop(0)
            source = "chunk_buffer"
            chunk_row = self.generation_rows[-1]
        self.counters["executed_actions"] += 1
        self.executed.append({"action": action.tolist(), "prompt": prompt, "source": source,
                              "sim_action_count": self.env.sim_action_count})
        return {"action": action, "source": source, "chunk": chunk_row}

    def _generate(self, prompt: str) -> list[np.ndarray]:
        target = self._waypoint(prompt)
        eef = self.env.eef.copy()
        code = prompt_code(prompt)
        rows = []
        for _ in range(self.execute_horizon):
            action = np.zeros(observe.ACTION_DIM, dtype=np.float64)
            delta = target - eef
            distance = float(np.linalg.norm(delta))
            if distance > 1e-6:
                action[:3] = np.clip(delta / 0.05, -1.0, 1.0)
            action[3] = code / 1000.0
            action[6] = 1.0 if distance < 0.03 else -1.0
            rows.append(action)
            eef = eef + action[:3] * 0.05
        self.counters["generations"] += 1
        self.counters["generated_actions"] += len(rows)
        self.generated.append({"prompt": prompt, "generation": self.counters["generations"],
                               "actions": [row.tolist() for row in rows]})
        self.generation_rows.append({
            "generation": self.counters["generations"], "prompt": prompt,
            "generated_actions": len(rows), "executed_window": len(rows),
            "at_sim_action_count": self.env.sim_action_count, "transport": "fake",
            "noise_source": "none", "noise_seed": None, "obs_shapes": None,
            "server_latency_ms": None, "mode": "fake", "precision": None,
            "action_space": "libero7d", "wall_s": 0.0})
        return rows

    def pending(self) -> int:
        return len(self._queue)

    def summary(self) -> dict:
        return {"transport": "fake", "base_url": "memory", "own_token": False,
                "policy_seed": None, "execute_horizon": self.execute_horizon,
                "generate_horizon": self.generate_horizon,
                "counters": dict(self.counters), "pending_at_end": len(self._queue),
                "cache_events": list(self.cache_events),
                "generations": list(self.generation_rows)}


class FakePlanner:
    """The declared planner of the CPU suite: same interface, no oracle read."""

    name = "fake_transit"

    def declare(self) -> dict:
        return {"planner": self.name, "closed_loop": True, "collision_planning": False}

    def command(self, current_pos, target_pos):
        delta = np.asarray(target_pos, dtype=np.float64)[:3] - np.asarray(current_pos,
                                                                         dtype=np.float64)[:3]
        distance = float(np.linalg.norm(delta))
        action = np.zeros(observe.ACTION_DIM, dtype=np.float64)
        if distance > 1e-9:
            action[:3] = np.clip(delta / 0.05, -1.0, 1.0)
        return action, distance


class FailingPlanner(FakePlanner):
    """Never converges; used to prove the connector stops and reports."""

    name = "fake_stalled"

    def command(self, current_pos, target_pos):
        action = np.zeros(observe.ACTION_DIM, dtype=np.float64)
        return action, 1.0


__all__ = ["FailingPlanner", "FakeEnv", "FakePlanner", "FakePolicy", "PROMPT_CODES",
           "prompt_code"]

"""In-process LIBERO environment for the LiLo/BAPL round.

Why this exists (and why it is not the RPC env service)
-------------------------------------------------------
The round-7 mechanism needs something the verified RPC facade cannot give:
the MuJoCo model itself.  A collision-aware planner has to check finger/palm/
link clearance against the table, the stove, the cabinet and the drawers along
a whole joint path, and a joint-space control bridge has to read the arm joint
angles back.  ``episode_service.py`` exposes poses, joints and contacts but no
model and no geometry query, so over that transport a "planner" could only be a
straight-line interpolation wearing a planner's name.

The environment itself is the same one the service builds:

* ``libero.libero.envs.OffScreenRenderEnv`` (same class the deployment's worker
  loads),
* ``camera_heights=camera_widths=256``, ``camera_depths=True``,
  ``horizon=10000`` (copied from ``robots/libero/env_server.py::build_env_cfg``),
* the same ``.pruned_init`` initial state, applied with
  ``set_init_state`` exactly as ``rlinf/envs/sim/libero/libero_env.py`` does,
* the same 15 settle steps of zeros with ``gripper = -1`` and
  ``reset_gripper_open=True``, after which ``sim_action_count`` starts at 0,
* the same 7-D OSC action contract: ``env.step`` still receives
  ``[dx, dy, dz, dax, day, daz, gripper]`` and nothing else.

What differs is only the transport (same process instead of a socket) and the
extra *read-only* access to ``sim.model`` / ``sim.data`` used for planning.
All planning reads are labelled ``oracle: true``: they are ground truth from
the simulator, not perception.

Invariants enforced here
------------------------
* one reset per instance; a second ``reset`` raises ``ResetAlreadyUsed``;
* no ``set_qpos`` write ever reaches the live sim: collision checking runs on a
  private ``MjData`` copy, and execution only moves the arm through
  ``env.step``;
* ``sim_action_count`` counts actions the instance actually applied, and the
  settle steps are excluded from it exactly like the facade excludes them.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

# The deployment's own numbers, copied rather than invented.
CAMERA_SIZE = 256
HORIZON = 10000
SETTLE_STEPS = 15
SETTLE_GRIPPER = -1.0

#: Static fixtures in the ``put_the_cream_cheese_in_the_bowl`` scene.  LIBERO
#: builds them with ``joints=None``, so they have no qpos: the placement sampler
#: writes their pose into ``model.body_pos`` / ``model.body_quat`` and
#: ``set_init_state`` can never restore it.  That is the only part of the initial
#: layout this module has to freeze explicitly.
DEFAULT_FIXTURE_ROOTS = ("wooden_cabinet_1_main", "flat_stove_1_main",
                         "wine_rack_1_main")

#: Rounding used for every *identity* digest.  ``1e-9`` is finer than any
#: physical difference that matters and coarse enough to survive a float64
#: round-trip through JSON.
DIGEST_DECIMALS = 9


class ResetAlreadyUsed(RuntimeError):
    """A chain owns exactly one reset."""


class InProcessError(RuntimeError):
    """The in-process environment could not do what was asked."""


class InitStateMismatch(InProcessError):
    """The live initial state is not the frozen one this batch declared."""


def _digest(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def _rounded(values: Any) -> list[float]:
    return [round(float(v), DIGEST_DECIMALS) for v in np.asarray(values).reshape(-1)]


def _rng_state_digest() -> str:
    """A digest of numpy's *legacy global* RNG state (the one LIBERO samples with)."""
    state = np.random.get_state()
    return _digest({"kind": str(state[0]),
                    "keys": np.asarray(state[1], dtype=np.int64).tolist(),
                    "pos": int(state[2]),
                    "has_gauss": int(state[3]),
                    "cached_gaussian": float(state[4])})


def _file_sha256(path: str | Path) -> str | None:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except Exception:  # noqa: BLE001 - a missing file is recorded, never fatal here
        return None


def _libero():
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    return benchmark, get_libero_path, OffScreenRenderEnv


def task_language(suite: str, task_id: int) -> str:
    benchmark, _, _ = _libero()
    return benchmark.get_benchmark_dict()[suite]().get_task(task_id).language


def task_bddl(suite: str, task_id: int) -> str:
    benchmark, get_libero_path, _ = _libero()
    doc = benchmark.get_benchmark_dict()[suite]()
    task = doc.get_task(task_id)
    return str(Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file)


def load_init_states(suite: str, task_id: int) -> list:
    benchmark, _, _ = _libero()
    return list(benchmark.get_benchmark_dict()[suite]().get_task_init_states(task_id))


def resolve_horizon(env: Any) -> int | None:
    """LIBERO's ``horizon`` lives on the wrapped robosuite env, not the wrapper.

    ``ControlEnv`` forwards the kwarg but never stores it, so reading
    ``env.horizon`` on the LIBERO wrapper raises.  Walk the wrap chain instead;
    a missing horizon is *no* truncation signal, never a crash in the middle of a
    charged stage.
    """
    node = env
    for _ in range(6):
        if node is None:
            break
        value = getattr(node, "horizon", None)
        try:
            if value is not None:
                return int(value)
        except (TypeError, ValueError):
            pass
        node = getattr(node, "env", None)
    return None


def _as_float(value: Any, size: int | None = None) -> list[float] | None:
    try:
        out = [float(x) for x in np.asarray(value, dtype=np.float64).reshape(-1)]
    except Exception:  # noqa: BLE001 - evidence only
        return None
    if size is not None:
        out = out[:size]
    return out


def quat2mat(quat) -> np.ndarray:
    """(x, y, z, w) -> 3x3 rotation matrix, the inverse of :func:`mat2quat`."""
    q = np.asarray(quat, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.eye(3)
    x, y, z, w = q / norm
    return np.asarray([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def mat2quat(rot: np.ndarray) -> list[float]:
    """3x3 rotation matrix -> (x, y, z, w), the order robosuite uses."""
    m = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    quat = np.asarray([x, y, z, w], dtype=np.float64)
    norm = float(np.linalg.norm(quat))
    if norm < 1e-12:
        return [0.0, 0.0, 0.0, 1.0]
    return [float(v / norm) for v in quat]


class InProcessLiberoEnv:
    """One LIBERO episode, in this process, with the deployment's semantics."""

    def __init__(self, *, suite: str, task_id: int, init_index: int = 0,
                 seed: int = 0, settle_steps: int = SETTLE_STEPS,
                 camera_size: int = CAMERA_SIZE, horizon: int = HORIZON,
                 bddl_suite: str | None = None, bddl_task_id: int | None = None,
                 render: bool = True, fixture_roots=None,
                 frozen_fixture_layout: dict | None = None):
        _, _, OffScreenRenderEnv = _libero()
        self.suite = str(suite)
        self.task_id = int(task_id)
        self.init_index = int(init_index)
        self.seed = int(seed)
        self.settle_steps = int(settle_steps)
        self.camera_size = int(camera_size)
        self.fixture_roots = tuple(fixture_roots or DEFAULT_FIXTURE_ROOTS)
        #: Frozen ``{root: {"pos": [..], "quat": [..]}}`` from a verified reset.
        #: ``None`` means "record what the sampler produced", never "hope it matches".
        self.frozen_fixture_layout = (dict(frozen_fixture_layout)
                                     if frozen_fixture_layout else None)
        self.init_state: dict | None = None
        self.rng_declaration: dict | None = None
        # The BDDL decides the scene *and* the env's own success predicate.  The
        # chain runs three tasks in one scene, so the env is built from the
        # first stage's BDDL and the later stages are evaluated by explicit
        # predicates that copy LIBERO's code (see ``goal_atoms.py``).
        self.bddl_suite = str(bddl_suite or suite)
        self.bddl_task_id = int(task_id if bddl_task_id is None else bddl_task_id)
        self.bddl_path = task_bddl(self.bddl_suite, self.bddl_task_id)
        self.language = task_language(self.bddl_suite, self.bddl_task_id)
        self.render = bool(render)
        kwargs: dict[str, Any] = {"bddl_file_name": self.bddl_path,
                                 "camera_heights": self.camera_size,
                                 "camera_widths": self.camera_size,
                                 "camera_depths": True,
                                 "horizon": horizon}
        self.env = OffScreenRenderEnv(**kwargs)
        self.env.seed(self.seed)
        self.reset_count = 0
        self.actions_sent = 0
        self.sim_action_count = 0
        self.wall_s = 0.0
        self.closed = False
        self.settle_actions_applied = 0
        self.native_latch = False
        self.truncated = False
        self.identity = {
            "service_instance_id": "inproc",
            "scene_generation": 0,
            "sim_action_count": 0,
            "mode": "inproc",
            "capabilities": ["env.raw_obs", "env.state_snapshot", "env.oracle_model"],
            "construction": {"class": "libero.libero.envs.OffScreenRenderEnv",
                             "camera_size": self.camera_size,
                             "camera_depths": True,
                             "horizon": int(horizon),
                             "settle_steps": self.settle_steps,
                             "settle_gripper": SETTLE_GRIPPER,
                             "bddl": self.bddl_path},
        }
        self.meta = {"suite": self.suite, "task": self.task_id, "seed": self.seed,
                     "init_index": self.init_index,
                     "max_episode_steps": int(horizon),
                     "transport": "inproc"}

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    @property
    def sim(self):
        return self.env.sim

    @property
    def model(self):
        return self.env.sim.model

    @property
    def data(self):
        return self.env.sim.data

    def _seed_for_reset(self) -> dict:
        """Seed the RNG that LIBERO's placement samplers *actually* draw from.

        Why this is not redundant with ``self.env.seed(...)`` in ``__init__``:

        * the samplers in ``libero.libero.envs.regions`` call the **legacy global**
          ``np.random`` (``np.random.uniform`` / ``np.random.randint``);
        * ``BDDLBaseDomain.seed`` is the function that used to call
          ``np.random.seed``, but under robosuite 1.5.2 ``MujocoEnv.__init__``
          assigns ``self.seed = seed`` and ``self.rng = default_rng(seed)`` as
          *instance attributes*, which shadow that method;
        * LIBERO's compatibility shim therefore takes its ``else`` branch:
          ``if callable(getattr(self.env, "seed", None))`` is False, so it only
          writes ``self.env.seed`` / ``self.env.rng`` and never seeds ``np.random``.

        The consequence was measured, not guessed: four independent runs with
        ``seed=0, init_index=0`` produced four different fixture layouts (max
        spread 12.54 mm), while the robot and the movable objects were
        bit-identical, because ``set_init_state`` restores their qpos and nothing
        restores a static fixture's ``body_pos``.

        Seeding immediately before ``reset()`` (not at construction) is what makes
        the draw sequence deterministic: any RNG use between construction and this
        call can no longer shift the stream.
        """
        before = _rng_state_digest()
        np.random.seed(int(self.seed))
        seeded = _rng_state_digest()
        return {
            "legacy_global_numpy_seeded_at": "reset()",
            "seed": int(self.seed),
            "state_digest_before_seed": before,
            "state_digest_after_seed": seeded,
            "seeded": before != seeded or self.seed is not None,
            "samplers_use": ["np.random.uniform", "np.random.randint"],
            "why_not_the_env_seed": (
                "robosuite 1.5.2 sets self.seed/self.rng as attributes, shadowing "
                "BDDLBaseDomain.seed (which is the only code that called "
                "np.random.seed); ControlEnv.seed then takes its non-callable "
                "branch and only writes env.rng, which the placement samplers "
                "never read"),
            "source": "libero/libero/envs/env_wrapper.py::ControlEnv.seed + "
                      "robosuite/environments/base.py (self.seed/self.rng) + "
                      "libero/libero/envs/regions/base_region_sampler.py",
        }

    def reset(self) -> dict:
        if self.reset_count:
            raise ResetAlreadyUsed(f"chain already reset once (reset_count={self.reset_count})")
        started = time.perf_counter()
        self.rng_declaration = self._seed_for_reset()
        self.env.reset()
        states = load_init_states(self.suite, self.task_id)
        if not states:
            raise InProcessError(f"no init states for {self.suite} task {self.task_id}")
        if not 0 <= self.init_index < len(states):
            raise InProcessError(f"init index {self.init_index} outside [0, {len(states)})")
        init_state = np.asarray(states[self.init_index], dtype=np.float64)
        self.env.set_init_state(init_state)
        # Fixtures are static bodies: their pose is model.body_pos/body_quat, not
        # qpos, so a frozen layout has to be written here or the scene is only
        # reproducible by luck.  Applied before the settle steps so the recorded
        # post-settle state is the one the batch declared.
        layout_application = self._apply_or_capture_fixture_layout()
        # The deployment settles with zero actions and an open gripper, then
        # zeroes its own action counter: those steps are part of reset.
        for _ in range(self.settle_steps):
            action = np.zeros(7, dtype=np.float64)
            action[6] = SETTLE_GRIPPER
            self.env.step(action.tolist())
            self.settle_actions_applied += 1
        self.sim_action_count = 0
        self.actions_sent = 0
        self.reset_count += 1
        self.native_latch = False
        self.truncated = False
        self.identity["scene_generation"] += 1
        self._reset_wall = time.perf_counter() - started
        self.init_state = self._record_init_state(init_state, layout_application)
        return self.observe()

    # ------------------------------------------------------------------
    # initial state: what is restored, what is sampled, what is frozen
    # ------------------------------------------------------------------
    def fixture_layout(self, *, world: bool = False) -> dict:
        """The static fixtures' placement, read back from the model.

        ``world=False`` returns ``model.body_pos`` / ``model.body_quat`` -- the
        exact arrays the placement sampler writes (local transform under the
        world body), which is what a frozen layout has to reproduce.
        ``world=True`` returns the derived world positions, which is what the
        historical journal recorded.
        """
        model, data = self.model, self.data
        roots: dict[str, dict] = {}
        for name in self.fixture_roots:
            try:
                body_id = int(model.body_name2id(name))
            except Exception:  # noqa: BLE001 - a missing fixture is recorded as such
                roots[name] = {"pos": None, "quat": None, "available": False}
                continue
            if body_id < 0:
                roots[name] = {"pos": None, "quat": None, "available": False}
                continue
            pos = (_rounded(data.body_xpos[body_id]) if world
                   else _rounded(model.body_pos[body_id]))
            quat = (_rounded(data.body_xquat[body_id]) if world
                    else _rounded(model.body_quat[body_id]))
            roots[name] = {"pos": pos, "quat": quat, "available": True}
        return {"roots": roots,
                "frame": "world" if world else "model_local",
                "digest": _digest(roots),
                "digest_decimals": DIGEST_DECIMALS}

    def _apply_or_capture_fixture_layout(self) -> dict:
        """Write the frozen layout, or record the sampled one.  Never both silently."""
        model = self.model
        if self.frozen_fixture_layout:
            applied: dict[str, dict] = {}
            for name, pose in self.frozen_fixture_layout.items():
                try:
                    body_id = int(model.body_name2id(name))
                except Exception:  # noqa: BLE001
                    body_id = -1
                if body_id < 0 or pose.get("pos") is None:
                    applied[name] = {"ok": False, "why": "fixture not in the model"}
                    continue
                model.body_pos[body_id] = np.asarray(pose["pos"], dtype=np.float64)
                model.body_quat[body_id] = np.asarray(pose["quat"], dtype=np.float64)
                applied[name] = {"ok": True}
            self.env.sim.forward()
            live = self.fixture_layout()
            expected = {name: {"pos": _rounded(pose["pos"]), "quat": _rounded(pose["quat"])}
                        for name, pose in self.frozen_fixture_layout.items()
                        if pose.get("pos") is not None}
            live_roots = {name: {"pos": live["roots"][name]["pos"],
                                 "quat": live["roots"][name]["quat"]}
                          for name in expected}
            return {
                "mode": "frozen_layout_applied",
                "applied": applied,
                "expected_digest": _digest(expected),
                "applied_digest": _digest(live_roots),
                "matches_frozen": bool(live_roots == expected),
                "mismatch": [name for name in expected if live_roots.get(name) != expected[name]],
            }
        live = self.fixture_layout()
        return {"mode": "sampled_recorded_only",
                "applied": {},
                "applied_digest": live["digest"],
                "matches_frozen": None,
                "note": ("no frozen layout was declared: the fixture pose came from "
                         "the placement sampler and is recorded, not reproduced")}

    def _joint_qpos_map(self) -> dict[str, list[float]]:
        model, data = self.model, self.data
        addrs = np.asarray(model.jnt_qposadr)
        out: dict[str, list[float]] = {}
        for index in range(int(model.njnt)):
            name = model.joint_id2name(index)
            if not name:
                continue
            jtype = int(model.jnt_type[index])
            width = 7 if jtype == 0 else (4 if jtype == 2 else 1)
            base = int(addrs[index])
            out[str(name)] = _rounded(data.qpos[base:base + width])
        return out

    def init_state_digest(self) -> str:
        """Digest of everything ``set_init_state`` + settle decide.

        Deliberately excludes fixture bodies (they are not qpos), the wall clock,
        the pid and any counter: two runs may only compare equal when their
        robot, objects and articulations are equal.
        """
        return _digest({
            "robot_qpos": self.robot_state()["qpos"],
            "robot_qvel": self.robot_state()["qvel"],
            "joints": self._joint_qpos_map(),
            "gripper_qpos": _rounded(self.gripper_qpos()),
        })

    def _record_init_state(self, init_array: np.ndarray, application: dict) -> dict:
        robot = self.robot_state()
        return {
            "init_file": {
                "path": self._init_states_path(),
                "sha256": _file_sha256(self._init_states_path()),
                "index": int(self.init_index),
                "n_states": len(load_init_states(self.suite, self.task_id)),
                "width": int(np.asarray(init_array).size),
                "digest": _digest(_rounded(init_array)),
            },
            "model": {"nq": int(self.model.nq), "nv": int(self.model.nv),
                      "nbody": int(self.model.nbody), "ngeom": int(self.model.ngeom),
                      "bddl": self.bddl_path,
                      "bddl_sha256": _file_sha256(self.bddl_path)},
            "settle": {"steps": int(self.settle_steps),
                       "gripper_command": float(SETTLE_GRIPPER),
                       "actions_applied": int(self.settle_actions_applied)},
            "robot": {"qpos": robot["qpos"], "qvel": robot["qvel"],
                      "tcp_pos": robot["tcp_pos"], "tcp_quat": robot["tcp_quat"],
                      "gripper_qpos": robot["gripper_qpos"]},
            "joints": self._joint_qpos_map(),
            "controller": self._controller_state(),
            "fixtures": {"layout": self.fixture_layout(),
                         "application": application},
            "rng": self.rng_declaration,
            "digests": {
                "init_state": self.init_state_digest(),
                "fixture_layout_local": self.fixture_layout()["digest"],
                "fixture_layout_world": self.fixture_layout(world=True)["digest"],
                "rng_state_after_reset": _rng_state_digest(),
            },
            "digest_meaning": {
                "init_state": "robot qpos/qvel + every joint qpos + gripper qpos, 1e-9",
                "fixture_layout_local": "model.body_pos/body_quat of the declared static "
                                        "fixture roots (what the sampler writes)",
                "fixture_layout_world": "sim.data.body_xpos/xquat of the same roots",
                "excluded": ["wall clock", "pid", "reset counters", "service uptime"],
            },
            "reproducible": {
                "init_state": "declared: restored from the init file, verified below",
                "fixtures": ("declared: restored from the frozen layout" if
                             application.get("mode") == "frozen_layout_applied"
                             else "NOT reproduced in this run"),
            },
        }

    def _controller_state(self) -> dict:
        """State the OSC keeps that a later stage inherits (read-only evidence)."""
        out: dict[str, Any] = {"sim_action_count_at_handoff": 0}
        try:
            part = self.osc_part()
            out.update({
                "input_ref_frame": str(getattr(part, "input_ref_frame", "")),
                "input_type": str(getattr(part, "input_type", "")),
                "output_max": _rounded(getattr(part, "output_max", [])),
                "goal_pos": _rounded(getattr(part, "goal_pos", [])),
                "origin_pos": _rounded(getattr(part, "origin_pos", [])),
            })
        except Exception as exc:  # noqa: BLE001 - recorded, never fatal
            out["error"] = f"{type(exc).__name__}: {exc}"
        return out

    def _init_states_path(self) -> str:
        from libero.libero import benchmark, get_libero_path

        doc = benchmark.get_benchmark_dict()[self.suite]()
        task = doc.get_task(self.task_id)
        return str(Path(get_libero_path("init_states")) / task.problem_folder
                   / task.init_states_file)

    def verify_init_state(self, expected: dict | None) -> dict:
        """Compare the live digests to a frozen expectation.  No tolerance games."""
        if not expected:
            return {"checked": False, "ok": None,
                    "why": "no frozen init state was declared for this batch"}
        live = {
            "init_state": self.init_state_digest() if self.init_state else None,
            "fixture_layout_local": self.fixture_layout()["digest"],
        }
        rows = []
        for key, value in expected.items():
            if key not in live:
                rows.append({"field": key, "expected": value, "observed": None,
                             "ok": None, "why": "not measured by this backend"})
                continue
            rows.append({"field": key, "expected": value, "observed": live[key],
                         "ok": bool(live[key] == value)})
        bad = [row for row in rows if row["ok"] is not True]
        return {"checked": True, "ok": not bad, "rows": rows,
                "failed": [row["field"] for row in bad]}

    def close(self) -> dict:
        self.closed = True
        try:
            self.env.close()
        except Exception as exc:  # noqa: BLE001 - closing must not raise
            return {"closed": True, "error": f"{type(exc).__name__}: {exc}"}
        return {"closed": True, "server_stopped": True}

    # ------------------------------------------------------------------
    # observation / step
    # ------------------------------------------------------------------
    def observe(self, *, flip_images: bool = True) -> dict:
        """Raw LIBERO observation.

        ``flip_images=True`` is for human-facing evidence only (PNG dumps).  The
        policy path must pass ``flip_images=False``: ``pi05_libero.observe.build_obs``
        already applies the one and only ``rotate_180`` that matches
        ``openpi/examples/libero/main.py``.  Flipping here too cancels it out and
        the model sees the upside-down frame, which is exactly what B_6to1_v3/v4/v5
        did before this fix.
        """
        obs = self.env.env._get_observations(force_update=True)
        out = {}
        for key, value in obs.items():
            if key in ("agentview_image", "robot0_eye_in_hand_image"):
                arr = np.asarray(value)
                out[key] = (np.ascontiguousarray(arr[::-1, ::-1]) if flip_images
                            else np.ascontiguousarray(arr))
            else:
                out[key] = np.asarray(value, dtype=np.float64)
        return out

    def step(self, action) -> dict:
        started = time.perf_counter()
        value = np.asarray(action, dtype=np.float64).reshape(-1)
        if value.shape != (7,):
            raise InProcessError(f"OSC action must be 7-D, got {value.shape}")
        obs, reward, done, info = self.env.step(value.tolist())
        self.wall_s += time.perf_counter() - started
        self.sim_action_count += 1
        self.actions_sent += 1
        ctx = getattr(self, "step_context", None)
        if not isinstance(ctx, dict):
            ctx = {"run_id": None, "stage": None, "controller_owner": None, "phase": None}
            self.step_context = ctx
        ledger = getattr(self, "step_ledger", None)
        if ledger is None:
            ledger = []
            self.step_ledger = ledger
        ledger.append({
            "run_id": ctx.get("run_id"),
            "stage": ctx.get("stage"),
            "controller_owner": ctx.get("controller_owner"),
            "phase": ctx.get("phase"),
            "sim_action_count": int(self.sim_action_count),
        })
        success = bool(self._check_success())
        self.native_latch = bool(self.native_latch or success)
        horizon = resolve_horizon(self.env)
        truncated = bool(horizon is not None and self.sim_action_count >= horizon)
        self.truncated = self.truncated or truncated
        return {"obs": obs, "reward": float(reward) if reward is not None else None,
                "terminated": success, "truncated": truncated,
                "info": info, "sim_action_count": self.sim_action_count}

    def _check_success(self) -> bool:
        try:
            return bool(self.env._check_success())
        except Exception:  # noqa: BLE001 - a missing predicate is not a success
            return False

    def native_goal(self) -> dict:
        return {"native_goal": bool(self.native_latch), "truncated": bool(self.truncated),
                "mode": "inproc", "bddl": self.bddl_path}

    # ------------------------------------------------------------------
    # snapshot: the same shape the RPC adapter produced
    # ------------------------------------------------------------------
    def _body_pos(self, name: str) -> np.ndarray | None:
        model = self.model
        body_id = None
        try:
            body_id = int(model.body_name2id(name))
        except Exception:  # noqa: BLE001
            body_id = None
        if body_id is None or body_id < 0:
            return None
        return np.asarray(self.data.body_xpos[body_id], dtype=np.float64).copy()

    def robot_joint_positions(self) -> dict:
        """Arm and gripper joint angles, straight from MuJoCo (oracle)."""
        model, data = self.model, self.data
        out = {}
        addresses = np.asarray(model.jnt_qposadr)
        for index in range(int(model.njnt)):
            name = model.joint_id2name(index)
            if not name:
                continue
            out[str(name)] = float(data.qpos[int(addresses[index])])
        return out

    def snapshot(self) -> dict:
        model, data = self.model, self.data
        sites: dict[str, list[float]] = {}
        site_geom: dict[str, dict] = {}
        for site_id in range(int(model.nsite)):
            name = model.site_id2name(site_id)
            if not name:
                continue
            pos = np.asarray(data.site_xpos[site_id], dtype=np.float64).reshape(-1)[:3]
            sites[name] = [float(v) for v in pos]
            rot = np.asarray(data.site_xmat[site_id], dtype=np.float64).reshape(3, 3)
            size = [float(v) for v in np.asarray(model.site_size[site_id], dtype=np.float64).reshape(-1)]
            site_geom[name] = {"xyz": [float(v) for v in pos],
                               "mat": [float(v) for v in rot.reshape(-1)],
                               "size": size}
        bodies: dict[str, list[float]] = {}
        for body_id in range(int(model.nbody)):
            name = model.body_id2name(body_id)
            if not name:
                continue
            bodies[name] = [float(v) for v in np.asarray(data.body_xpos[body_id],
                                                         dtype=np.float64).reshape(-1)[:3]]
        objects = {}
        for name, pos in bodies.items():
            if name.startswith("robot") or "world" in name:
                continue
            objects[name] = {"pos": pos, "identified": True}
        eef_pos = None
        eef_quat = None
        gripper_opening = None
        site_id = self.eef_site_id()
        eef_pos = _as_float(self.data.site_xpos[site_id], 3)
        eef_quat = mat2quat(np.asarray(self.data.site_xmat[site_id],
                                       dtype=np.float64).reshape(3, 3))
        try:
            robot = self.env.env.robots[0]
            grip = robot.gripper.current_action
            gripper_opening = float(np.abs(np.asarray(grip, dtype=np.float64)).sum())
        except Exception:  # noqa: BLE001
            gripper_opening = None
        return {
            "named_poses": {
                "bodies": bodies,
                "sites": sites,
                "site_geometry": site_geom,
                "sim": {"objects": objects, "eef_pos": eef_pos, "eef_quat": eef_quat,
                        "gripper_opening_m": gripper_opening,
                        "evidence_source": "inproc_model"},
            },
            "joints": self.robot_joint_positions(),
            "sim_action_count": self.sim_action_count,
            "native_goal": bool(self.native_latch),
            "truncated": bool(self.truncated),
            "scene_generation": self.identity["scene_generation"],
        }

    def eef_site_id(self) -> int:
        for name in ("gripper0_right_grip_site", "gripper0_grip_site", "grip_site"):
            try:
                site_id = int(self.model.site_name2id(name))
            except Exception:  # noqa: BLE001
                continue
            if site_id >= 0:
                return site_id
        raise InProcessError("no grip site in the model")

    def arm_joint_ids(self) -> list[int]:
        """MuJoCo joint indices of the 7 arm joints, in kinematic order."""
        out = []
        for index in range(int(self.model.njnt)):
            name = self.model.joint_id2name(index) or ""
            if name.startswith("robot0_joint"):
                out.append(index)
        if len(out) != 7:
            raise InProcessError(f"expected 7 arm joints, found {len(out)}")
        return out

    def arm_dof_ids(self) -> list[int]:
        """MuJoCo velocity (dof) indices matching :meth:`arm_joint_ids`."""
        addrs = np.asarray(self.model.jnt_dofadr)
        return [int(addrs[index]) for index in self.arm_joint_ids()]

    def arm_qpos(self) -> np.ndarray:
        addrs = np.asarray(self.model.jnt_qposadr)
        return np.asarray([self.data.qpos[int(addrs[j])] for j in self.arm_joint_ids()],
                          dtype=np.float64)

    def arm_qvel(self) -> np.ndarray:
        """Arm joint velocities, read-only.

        Recorded next to ``q`` so a step that commands motion and does not move
        can be read off the run: without it the difference between "blocked"
        and "the controller did not integrate" is not decidable afterwards
        (C_6to1to7_r196_init2 stalled with no joint state in the trace).
        """
        dadrs = np.asarray(self.model.jnt_dofadr)
        return np.asarray([self.data.qvel[int(dadrs[j])] for j in self.arm_joint_ids()],
                          dtype=np.float64)

    def gripper_qpos(self) -> np.ndarray:
        out = []
        addrs = np.asarray(self.model.jnt_qposadr)
        for index in range(int(self.model.njnt)):
            name = self.model.joint_id2name(index) or ""
            if "gripper" in name:
                out.append(float(self.data.qpos[int(addrs[index])]))
        return np.asarray(out, dtype=np.float64)

    def tcp_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """TCP position and 3x3 orientation at the OSC reference site (oracle)."""
        site_id = self.eef_site_id()
        pos = np.asarray(self.data.site_xpos[site_id], dtype=np.float64).reshape(3).copy()
        rot = np.asarray(self.data.site_xmat[site_id], dtype=np.float64).reshape(3, 3).copy()
        return pos, rot

    def base_rotation(self) -> np.ndarray:
        """Rotation from the robot base frame to world (OSC input frame is base)."""
        try:
            robot = self.env.env.robots[0]
            return np.asarray(robot.base_ori, dtype=np.float64).reshape(3, 3).copy()
        except Exception:  # noqa: BLE001 - fall back to the model body
            body_id = int(self.model.body_name2id("robot0_base"))
            return np.asarray(self.data.body_xmat[body_id],
                              dtype=np.float64).reshape(3, 3).copy()

    def osc_scales(self) -> tuple[float, float]:
        """The live controller's ``output_max`` for position and rotation."""
        try:
            part = self.env.env.robots[0].composite_controller.part_controllers["right"]
            out = np.asarray(part.output_max, dtype=np.float64).reshape(-1)
            return float(abs(out[0])), float(abs(out[3]))
        except Exception:  # noqa: BLE001 - declared defaults, and the bridge says so
            return 0.05, 0.50

    def control_timestep(self) -> float | None:
        """The env's control period.  Missing is unavailable, never a guessed 20 Hz."""
        node = self.env
        for _ in range(6):
            if node is None:
                return None
            value = getattr(node, "control_timestep", None)
            if value is not None and not callable(value):
                try:
                    return float(value)
                except (TypeError, ValueError):
                    return None
            node = getattr(node, "env", None)
        return None

    def osc_goal(self) -> dict:
        part = self.osc_part()
        if part is None:
            return {"available": False, "reason": "osc_part_unavailable"}
        try:
            pos = np.asarray(part.goal_pos, dtype=np.float64).reshape(-1)
            return {"available": True, "goal_pos": [float(v) for v in pos]}
        except Exception as exc:  # noqa: BLE001
            return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}

    def osc_part(self):
        """The right-arm OSC controller (for recording its configuration)."""
        try:
            return self.env.env.robots[0].composite_controller.part_controllers["right"]
        except Exception:  # noqa: BLE001
            return None

    def joint_position(self, name: str) -> float | None:
        model = self.model
        for index in range(int(model.njnt)):
            if (model.joint_id2name(index) or "") == name:
                return float(self.data.qpos[int(np.asarray(model.jnt_qposadr)[index])])
        return None

    # ------------------------------------------------------------------
    # shadow kinematics (planning reads only; the live sim is never written)
    # ------------------------------------------------------------------
    def shadow(self):
        """A private :class:`ShadowModel` synchronised to the live state."""
        from .motion import ShadowModel

        shadow = getattr(self, "_shadow", None)
        if shadow is None:
            shadow = ShadowModel(self.model, eef_site="gripper0_right_grip_site")
            self._shadow = shadow
        shadow.sync(self.data)
        shadow.forward()
        return shadow

    def shadow_jacobian(self) -> np.ndarray:
        return self.shadow().jacobian()

    def collision_model(self, *, grasp_body: str | None = None,
                        clearance: float | None = None,
                        extra_moving_bodies: tuple[str, ...] = (),
                        attached_bodies: tuple[str, ...] = ()):
        from .motion import CLEARANCE_M, CollisionModel

        cache = getattr(self, "_collision_cache", None)
        if cache is None:
            cache = {}
            self._collision_cache = cache
        margin = CLEARANCE_M if clearance is None else float(clearance)
        moving = tuple(extra_moving_bodies or ())
        attached = tuple(attached_bodies or ())
        key = (grasp_body or "", round(margin, 6), moving, attached)
        model = cache.get(key)
        if model is None:
            model = CollisionModel.build(
                self.shadow(), grasp_body=grasp_body,
                extra_moving_bodies=moving, attached_bodies=attached)
            model.clearance = margin
            cache[key] = model
        model.shadow.sync(self.data)
        model.shadow.forward()
        return model

    # ------------------------------------------------------------------
    # the adapter surface the runner already uses
    # ------------------------------------------------------------------
    def body_position(self, snapshot: dict, name: str) -> np.ndarray | None:
        bodies = (snapshot.get("named_poses") or {}).get("bodies") or {}
        value = bodies.get(name)
        if value is None:
            return None
        return np.asarray(value, dtype=np.float64)[:3]

    def site_position(self, snapshot: dict, name: str) -> np.ndarray | None:
        sites = (snapshot.get("named_poses") or {}).get("sites") or {}
        value = sites.get(name)
        if value is None:
            return None
        return np.asarray(value, dtype=np.float64)[:3]

    def objects(self, snapshot: dict) -> dict:
        return ((snapshot.get("named_poses") or {}).get("sim") or {}).get("objects") or {}

    def eef_pose(self, raw_obs: dict) -> np.ndarray:
        return np.concatenate([np.asarray(raw_obs["robot0_eef_pos"], dtype=np.float64)[:3],
                               np.asarray(raw_obs["robot0_eef_quat"], dtype=np.float64)[:4]])

    # ------------------------------------------------------------------
    # oracle reads used by planning only
    # ------------------------------------------------------------------
    def robot_state(self) -> dict:
        """Arm qpos/qvel, TCP pose and gripper state (ground truth)."""
        addrs = np.asarray(self.model.jnt_qposadr)
        dofs = np.asarray(self.model.jnt_dofadr)
        joint_ids = self.arm_joint_ids()
        qpos = np.asarray([self.data.qpos[int(addrs[j])] for j in joint_ids], dtype=np.float64)
        qvel = np.asarray([self.data.qvel[int(dofs[j])] for j in joint_ids], dtype=np.float64)
        pos, rot = self.tcp_pose()
        return {
            "oracle": True,
            "source": "mujoco qpos/site_xpos",
            "joint_names": [str(self.model.joint_id2name(j)) for j in joint_ids],
            "qpos": [float(v) for v in qpos],
            "qvel": [float(v) for v in qvel],
            "n_arm": 7,
            "tcp_pos": [float(v) for v in pos],
            "tcp_quat": mat2quat(rot),
            "gripper_qpos": [float(v) for v in self.gripper_qpos()],
        }

    def scene_identity(self) -> dict:
        """A fingerprint of the initial layout, split into comparable parts.

        The legacy ``digest`` (bodies only, 5 decimals) mixed the movable objects
        -- which ``set_init_state`` restores exactly -- with the static fixtures,
        which the placement sampler re-draws.  Two runs with the same seed could
        therefore never be compared with it.  The parts are separated here:

        * ``digests.init_state``: what the init file + settle decide (comparable);
        * ``digests.fixtures``: what the layout freeze decides (comparable only
          when a frozen layout was applied);
        * ``digests.scene``: the union, useful as an audit id, never as a claim.
        """
        snap = self.snapshot()
        bodies = (snap["named_poses"] or {}).get("bodies") or {}
        keep = {name: [round(float(v), 5) for v in pos[:3]]
                for name, pos in bodies.items()
                if not name.startswith("robot") and "world" not in name}
        lite = {name: [round(float(v), 5) for v in pos[:3]]
                for name, pos in bodies.items()}
        fixtures = self.fixture_layout()
        init_digest = self.init_state_digest() if self.reset_count else None
        return {"bodies": keep, "bodies_full": lite,
                "digest": _digest(keep),
                "digests": {
                    "init_state": init_digest,
                    "fixtures": fixtures["digest"],
                    "scene": _digest({"bodies": lite,
                                      "init_state": init_digest,
                                      "fixtures": fixtures["digest"]}),
                },
                "fixtures": fixtures,
                "init_index": self.init_index,
                "suite": self.suite, "task": self.task_id,
                "bddl": self.bddl_path, "seed": self.seed,
                "digest_note": ("legacy 'digest' is the bodies-only hash; use "
                                "'digests.init_state' to compare restored state and "
                                "'digests.fixtures' to compare the frozen layout")}


__all__ = ["DEFAULT_FIXTURE_ROOTS", "DIGEST_DECIMALS", "InProcessError",
           "InProcessLiberoEnv", "InitStateMismatch", "ResetAlreadyUsed",
           "load_init_states", "task_bddl", "task_language", "resolve_horizon",
           "CAMERA_SIZE", "HORIZON", "SETTLE_STEPS"]

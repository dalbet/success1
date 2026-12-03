"""Planner-owned loaded transport.  Hybrid / oracle-assisted, not a LiLo reproduction.

The collision model may kinematically place the bowl and cheese at the grasp-time
relative pose.  The live MuJoCo model is never welded, never reset, and never
written except through ``env.step``.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Callable

import numpy as np

from . import goals
from . import motion as motion_mod
from .grasp_confirm import support_for_release
from .boundary import contact_policy

#: Frozen before execution.  Not tuned mid-run.
CARRY_LIMITS = {
    "status": "candidate_not_verified",
    "label": "hybrid/oracle-assisted",
    "not_claimed": ["pi05_autonomous_transport", "full_lilo_bapl_reproduction"],
    "max_bowl_tilt_rad": 0.40,
    "max_tcp_speed_m_s": 0.45,
    "max_tcp_accel_m_s2": 12.0,
    "max_bowl_speed_m_s": 0.45,
    "max_bowl_angvel_rad_s": 3.0,
    "hover_above_site_m": 0.080,
    "upright_lift_m": 0.040,
    "descend_clearance_m": 0.003,
    "execute_max_steps": 400,
    "release_hold_steps": 8,
    "close_gripper": 1.0,
    "open_gripper": -1.0,
    "tilt_check_every_step": True,
    "planner_time_limit_s": 12.0,
    "planner_max_nodes": 2600,
    "corridor_clearance_m": 0.010,
    "tcp_tol_m": 0.012,
    "rot_tol_rad": 0.12,
    "terminal_zone_m": 0.05,
    # Bounded settle onto the support before releasing: the descend path stops a
    # declared clearance above the burner and the native support reading needs
    # contact, so the last millimetres are closed in guarded increments.
    "press_step_m": 0.0015,
    "press_rounds": 12,
    "press_step_steps": 3,
    "press_pos_tol_m": 0.0008,
    "press_bowl_xy_tol_m": 0.003,
    "press_min_descent_m": 0.0003,
    "note": ("candidate limits for this hybrid round only; they are not a "
             "verified loaded-transport envelope"),
}

#: Extra lift heights tried for the ``upright`` waypoint, in metres from the
#: declared ``upright_lift_m``, in this order.  The upright pose is the one pose
#: in the carry that is not on the path to the stove: it exists only to clear
#: the table before translating.  On init1 it put the wrist inside the wooden
#: cabinet's top board (MuJoCo contact dist -0.0064 m on the hand, -0.00056 m on
#: link7) while the same pose on init0 is clear, because the bowl - and with it
#: the whole wrist - sits at a different place.  The way to read that is "this
#: lift is not feasible from this grasp", not "the grasp failed": the ladder
#: tries slightly lower lifts and takes the first pose the *same* terminal
#: contact policy and the *same* corridor check accept.  It never lifts higher
#: than declared and never goes below ``upright_min_lift_m`` above the captured
#: bowl, so the bowl is still carried clear of the table.
CARRY_LIFT_FALLBACK_M = (0.0, -0.005, -0.010, -0.015, -0.020)
CARRY_MIN_UPRIGHT_CLEARANCE_M = 0.015

#: A round bowl can be carried at any heading.  The heading is a *goal* choice,
#: not a threshold: the same clearance check and the same terminal contact
#: policy judge every candidate, and the declared heading (0 deg) is tried
#: first so an unchanged scene keeps the recorded behaviour.
CARRY_YAW_VARIANTS_DEG = (0.0, 90.0, 180.0, 270.0)
#: Planning is CPU-only, but the stage still has a wall clock.  The first
#: candidate gets the declared planner budget; the alternatives get this much,
#: and only reach it when the straight line is refused (the joint-space search
#: is the slow fallback).
CARRY_VARIANT_TIME_LIMIT_S = 2.5
#: deterministic random IK seeds per candidate (see _segment_seeds)
CARRY_RANDOM_SEEDS = 64

#: Fractions of the straight TCP line from the live grasp to above the stove,
#: used by the waypoint ladder.  A single long hop leaves a 7-D RRT with the
#: whole move to solve at once; r196/init1e's ``direct_transfer`` attempts all
#: ended in ``node_or_time_limit`` for exactly that reason.
CARRY_LADDER_FRACS = (0.5, 1.0)

#: Planner budget for one ladder rung.  A rung is a short move, so it needs
#: less than the whole-segment budget; the goal, the corridor clearance and the
#: terminal policy are the same ones every other candidate is judged by.
CARRY_LADDER_TIME_LIMIT_S = 6.0

#: One increment of the wrist turn that levels the bowl above the stove.  A
#: single hop has to solve the whole turn inside one RRT budget and was refused
#: on every heading (r196 offline ``ladder_level_fix2``); the turn is at most a
#: few tenths of a radian from the recorded grasp, so stepping it is cheap.
CARRY_LEVEL_STEP_RAD = 0.10


def _interp_rot(rot_a, rot_b, t: float) -> np.ndarray:
    """Rotation part-way from ``rot_a`` to ``rot_b`` (world-frame axis-angle)."""
    a = np.asarray(rot_a, dtype=np.float64).reshape(3, 3)
    b = np.asarray(rot_b, dtype=np.float64).reshape(3, 3)
    rv = np.asarray(motion_mod._rotvec(a, b), dtype=np.float64).reshape(3)
    ang = float(np.linalg.norm(rv))
    if ang < 1e-9:
        return b.copy()
    k = rv / ang
    th = ang * float(t)
    kx = np.array([[0.0, -k[2], k[1]],
                   [k[2], 0.0, -k[0]],
                   [-k[1], k[0], 0.0]], dtype=np.float64)
    return (np.eye(3) + math.sin(th) * kx + (1.0 - math.cos(th)) * (kx @ kx)) @ a


def _yaw_variant(rot, deg: float) -> np.ndarray:
    """Rotate a pose about the world z axis, keeping the object level."""
    a = math.radians(float(deg))
    c, s = math.cos(a), math.sin(a)
    rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ np.asarray(rot, dtype=np.float64).reshape(3, 3)


def _variant_time(cfg: dict, extra: float, yaw_deg: float) -> float:
    """The declared planner budget for the first candidate, less for the rest."""
    if abs(float(extra)) < 1e-9 and abs(float(yaw_deg)) < 1e-9:
        return float(cfg["planner_time_limit_s"])
    return min(float(cfg["planner_time_limit_s"]), float(CARRY_VARIANT_TIME_LIMIT_S))


def _segment_row(planned: dict) -> dict:
    """One planning attempt, small enough to keep in the stage record."""
    row = {"segment": planned.get("segment"), "ok": bool(planned.get("ok")),
           "reason": planned.get("reason"), "planner": planned.get("planner"),
           "ik_seeds_tried": planned.get("ik_seeds_tried")}
    search = planned.get("search") or {}
    if search.get("reason"):
        row["search_reason"] = search.get("reason")
    start = (search.get("collision") or planned.get("path_check") or {})
    if isinstance(start, dict) and start.get("start_clearance_m") is not None:
        row["start_clearance_m"] = start.get("start_clearance_m")
    if isinstance(start, dict) and start.get("start_clearance_waived"):
        row["start_clearance_waived"] = start.get("start_clearance_waived")
    return row


def _quat_to_mat(quat) -> np.ndarray:
    w, x, y, z = (float(v) for v in np.asarray(quat, dtype=np.float64).reshape(4))
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _pose_matrix(pos, rot) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    t[:3, 3] = np.asarray(pos, dtype=np.float64).reshape(3)
    return t


def _split_pose(mat) -> tuple[np.ndarray, np.ndarray]:
    m = np.asarray(mat, dtype=np.float64).reshape(4, 4)
    return m[:3, 3].copy(), m[:3, :3].copy()


def _free_qpos_adr(model, body_name: str) -> int | None:
    try:
        body_id = int(model.body_name2id(body_name))
    except Exception:  # noqa: BLE001
        return None
    if body_id < 0:
        return None
    for index in range(int(model.njnt)):
        if int(model.jnt_bodyid[index]) == body_id and int(model.jnt_type[index]) == 0:
            return int(model.jnt_qposadr[index])
    return None


def _mat_to_wxyz(rot: np.ndarray) -> np.ndarray:
    r = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    t = float(np.trace(r))
    if t > 0:
        s = 0.5 / np.sqrt(t + 1.0)
        w = 0.25 / s
        x = (r[2, 1] - r[1, 2]) * s
        y = (r[0, 2] - r[2, 0]) * s
        z = (r[1, 0] - r[0, 1]) * s
    else:
        i = int(np.argmax(np.diag(r)))
        nxt = (1, 2, 0)
        j, k = nxt[i], nxt[nxt[i]]
        s = 2.0 * np.sqrt(max(1e-12, 1.0 + r[i, i] - r[j, j] - r[k, k]))
        quat = np.zeros(4)
        quat[i + 1] = 0.25 * s
        quat[0] = (r[k, j] - r[j, k]) / s
        quat[j + 1] = (r[j, i] + r[i, j]) / s
        quat[k + 1] = (r[k, i] + r[i, k]) / s
        w, x, y, z = (float(v) for v in quat)
    q = np.array([w, x, y, z], dtype=np.float64)
    n = float(np.linalg.norm(q))
    return q / max(n, 1e-12)


class KinematicPayload:
    """Weld in the *planning* shadow only.  ``live_data`` must stay untouched."""

    def __init__(self, *, live_data, tcp_pos, tcp_rot, bowl_pos, bowl_rot,
                 cheese_pos, cheese_rot, bowl_adr: int | None, cheese_adr: int | None):
        self.live_data_id = id(live_data)
        self.T_bowl_from_tcp = np.linalg.inv(_pose_matrix(tcp_pos, tcp_rot)) @ _pose_matrix(
            bowl_pos, bowl_rot)
        self.T_cheese_from_bowl = np.linalg.inv(_pose_matrix(bowl_pos, bowl_rot)) @ _pose_matrix(
            cheese_pos, cheese_rot)
        self.bowl_adr = bowl_adr
        self.cheese_adr = cheese_adr
        self.apply_count = 0

    def apply(self, shadow) -> None:
        data = getattr(shadow, "data", None)
        if data is None:
            raise motion_mod.MotionError("shadow has no data")
        if id(data) == self.live_data_id:
            raise motion_mod.MotionError(
                "refusing to write a kinematic weld into live MuJoCo data")
        tcp_pos, tcp_rot = shadow.site_pose()
        t_tcp = _pose_matrix(tcp_pos, tcp_rot)
        bowl_pos, bowl_rot = _split_pose(t_tcp @ self.T_bowl_from_tcp)
        cheese_pos, cheese_rot = _split_pose(_pose_matrix(bowl_pos, bowl_rot)
                                             @ self.T_cheese_from_bowl)
        if self.bowl_adr is not None:
            data.qpos[self.bowl_adr:self.bowl_adr + 3] = bowl_pos
            data.qpos[self.bowl_adr + 3:self.bowl_adr + 7] = _mat_to_wxyz(bowl_rot)
        if self.cheese_adr is not None:
            data.qpos[self.cheese_adr:self.cheese_adr + 3] = cheese_pos
            data.qpos[self.cheese_adr + 3:self.cheese_adr + 7] = _mat_to_wxyz(cheese_rot)
        self.apply_count += 1
        if hasattr(shadow, "forward"):
            shadow.forward()


def capture_payload(env) -> KinematicPayload:
    tcp_pos, tcp_rot = env.tcp_pose()
    bowl = env.shadow().body_pose("akita_black_bowl_1_main")
    cheese = env.shadow().body_pose("cream_cheese_1_main")
    if bowl is None or cheese is None:
        raise motion_mod.MotionError("cannot capture payload pose")
    model = env.model
    return KinematicPayload(
        live_data=env.data, tcp_pos=tcp_pos, tcp_rot=tcp_rot,
        bowl_pos=bowl[0], bowl_rot=bowl[1], cheese_pos=cheese[0], cheese_rot=cheese[1],
        bowl_adr=_free_qpos_adr(model, "akita_black_bowl_1_main"),
        cheese_adr=_free_qpos_adr(model, "cream_cheese_1_main"))


def bowl_up_rotation() -> np.ndarray:
    return np.eye(3)


def leveled_bowl_rotation(bowl_rot) -> np.ndarray:
    """Keep the measured heading and make the bowl z axis world-up.

    Snapping yaw to identity twists the pinch by the bowl's current heading.
    The stove predicate does not require a particular yaw.
    """
    rot = np.asarray(bowl_rot, dtype=np.float64).reshape(3, 3)
    heading = rot[:, 0].copy()
    heading[2] = 0.0
    if float(np.linalg.norm(heading)) < 1e-6:
        heading = rot[:, 1].copy()
        heading[2] = 0.0
    if float(np.linalg.norm(heading)) < 1e-6:
        heading = np.array([1.0, 0.0, 0.0])
    heading = heading / float(np.linalg.norm(heading))
    up = np.array([0.0, 0.0, 1.0])
    side = np.cross(up, heading)
    side = side / float(np.linalg.norm(side))
    heading = np.cross(side, up)
    return np.column_stack([heading, side, up])


def _box_corners(center, rot, size) -> np.ndarray:
    c = np.asarray(center, dtype=np.float64).reshape(3)
    r = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    sx, sy, sz = (float(v) for v in np.asarray(size, dtype=np.float64).reshape(-1)[:3])
    corners = []
    for x in (-sx, sx):
        for y in (-sy, sy):
            for z in (-sz, sz):
                corners.append(c + r @ np.array([x, y, z], dtype=np.float64))
    return np.stack(corners)


def bowl_bottom_offset_m(model, body: str = "akita_black_bowl_1_main") -> float:
    """Lowest collision corner in the bowl body frame, when the body is upright."""
    body_id = int(model.body(body).id)
    lowest = 0.0
    found = False
    for gid in range(int(model.ngeom)):
        if int(model.geom_bodyid[gid]) != body_id:
            continue
        if int(model.geom_contype[gid]) == 0 and int(model.geom_conaffinity[gid]) == 0:
            continue
        pos = np.asarray(model.geom_pos[gid], dtype=np.float64)
        quat = np.asarray(model.geom_quat[gid], dtype=np.float64)
        rot = _quat_to_mat(quat)
        size = np.asarray(model.geom_size[gid], dtype=np.float64)
        gtype = int(model.geom_type[gid])
        if gtype == 6:  # box
            zs = _box_corners(pos, rot, size)[:, 2]
        else:
            zs = np.array([float(pos[2] - np.linalg.norm(size))])
        lowest = min(lowest, float(np.min(zs))) if found else float(np.min(zs))
        found = True
    return lowest


def burner_support_top_z(env, site_name: str = "flat_stove_1_cook_region") -> dict:
    """World z of the burner collision top, not the cook-site centre."""
    model, data = env.model, env.data
    site = goals.site_geometry(env, site_name)
    if site is None:
        return {"available": False, "reason": "site_missing"}
    best = None
    for gid in range(int(model.ngeom)):
        name = str(model.geom(gid).name)
        if "collision_burner" not in name:
            continue
        center = np.asarray(data.geom_xpos[gid], dtype=np.float64)
        mat = np.asarray(data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
        size = np.asarray(model.geom_size[gid], dtype=np.float64)
        top = float(np.max(_box_corners(center, mat, size)[:, 2]))
        if best is None or top > best["top_z"]:
            best = {"top_z": top, "geom": name, "center_z": float(center[2])}
    if best is None:
        return {"available": False, "reason": "collision_burner_missing",
                "site_z": float(site["pos"][2])}
    best.update({"available": True, "site_z": float(site["pos"][2]),
                 "site_pos": [float(v) for v in site["pos"]]})
    return best


def resting_bowl_position(env, site_name: str = "flat_stove_1_cook_region") -> dict:
    """Bowl-body position whose lowest collision corner sits on the burner top."""
    support = burner_support_top_z(env, site_name)
    if not support.get("available"):
        return support
    offset = bowl_bottom_offset_m(env.model)
    pos = np.asarray(support["site_pos"], dtype=np.float64).copy()
    pos[2] = float(support["top_z"]) - float(offset)
    return {"available": True, "pos": pos, "bottom_offset_m": offset,
            "support_top_z": support["top_z"], "support_geom": support["geom"],
            "site_z": support["site_z"]}


def tcp_for_bowl_pose(payload: KinematicPayload, bowl_pos, bowl_rot) -> tuple[np.ndarray, np.ndarray]:
    t_bowl = _pose_matrix(bowl_pos, bowl_rot)
    t_tcp = t_bowl @ np.linalg.inv(payload.T_bowl_from_tcp)
    return _split_pose(t_tcp)


def _tilt_rad(quat_wxyz) -> float | None:
    return goals.bowl_tilt_rad_from_wxyz(quat_wxyz)


def _carry_collision(env, payload: KinematicPayload, *, clearance: float):
    collision = env.collision_model(
        grasp_body="akita_black_bowl_1_main",
        clearance=clearance,
        extra_moving_bodies=("akita_black_bowl_1_main", "cream_cheese_1_main"),
        attached_bodies=("akita_black_bowl_1_main", "cream_cheese_1_main"))
    collision.payload_fn = payload.apply
    return collision


class CarryMonitor:
    """Per-step abort checks.  Limits are frozen before the first carry step."""

    def __init__(self, *, prior_atom: dict | None, limits: dict, dt_s: float = 0.05):
        self.prior_atom = prior_atom
        self.limits = dict(limits)
        self.dt_s = float(dt_s) if dt_s else 0.05
        self.prev_tcp_speed: float | None = None

    def __call__(self, _row=None) -> str | None:
        return _monitor(self.env, prior_atom=self.prior_atom, limits=self.limits,
                        prev_tcp_speed=self.prev_tcp_speed, dt_s=self.dt_s,
                        record=self)

    def bind(self, env):
        self.env = env
        return self


def _monitor(env, *, prior_atom: dict | None, limits: dict,
             prev_tcp_speed: float | None = None, dt_s: float = 0.05,
             record: CarryMonitor | None = None) -> str | None:
    state = goals.payload_state(env)
    if not state.get("available"):
        return "carry_payload_unreadable"
    xy = state.get("xy_offset_m")
    if xy is None or float(xy) > float(goals.ON_XY_TOL_M):
        return "payload_out_of_bounds"
    if state.get("contact") is not True:
        return "cheese_bowl_contact_lost"
    tilt = _tilt_rad(state.get("bowl_quat"))
    if tilt is None:
        return "bowl_tilt_unreadable"
    if float(tilt) > float(limits["max_bowl_tilt_rad"]):
        return "bowl_tilt_limit"
    bowl_speed = state.get("speed_m_s")
    if bowl_speed is not None and float(bowl_speed) > float(limits["max_bowl_speed_m_s"]):
        return "bowl_speed_limit"
    bowl_vel = None
    try:
        bowl_vel = goals.free_joint_velocity(env, "akita_black_bowl_1")
    except Exception:  # noqa: BLE001
        bowl_vel = None
    if bowl_vel is not None and len(bowl_vel) >= 6:
        ang = float(np.linalg.norm(np.asarray(bowl_vel[3:6], dtype=np.float64)))
        if ang > float(limits["max_bowl_angvel_rad_s"]):
            return "bowl_angvel_limit"
    from .boundary import tcp_speed
    speed = tcp_speed(env)
    if speed is not None:
        if float(speed) > float(limits["max_tcp_speed_m_s"]):
            return "tcp_speed_limit"
        if prev_tcp_speed is not None and dt_s:
            accel = abs(float(speed) - float(prev_tcp_speed)) / float(dt_s)
            if accel > float(limits["max_tcp_accel_m_s2"]):
                return "tcp_accel_limit"
        if record is not None:
            record.prev_tcp_speed = float(speed)
    if prior_atom is not None:
        reading = goals.evaluate_atom(env, prior_atom)
        if reading.get("available") and reading.get("passed") is False:
            return "prior_atom_lost_during_carry"
    from .grasp_confirm import bowl_contact_pairs
    pairs = bowl_contact_pairs(env)
    if pairs.get("available") and not pairs.get("finger_bowl_from_pairs"):
        return "grasp_lost_during_carry"
    return None


def release_allowed(env) -> dict:
    support = support_for_release(env)
    return {"allowed": bool(support["passed"]), "support": support}


def _segment_seeds(q_seed, joint_low=None, joint_high=None,
                   rng: np.random.Generator | None = None,
                   n_random: int = 0) -> list[np.ndarray]:
    """IK seeds for one carry segment: the live arm, then its reconfigurations.

    A carry segment is judged by the same terminal contact policy and the same
    corridor check as before; the seeds only decide which local IK branch is
    offered to that judgement.  Passing one seed (the previous behaviour) makes a
    refused branch look like a refused waypoint, and that is exactly what
    ``C_6to1to7_r196_init1b`` recorded: every seed it tried converged to the same
    family, and that family puts ``robot0_link7`` inside the wooden cabinet's top
    board (10.4 mm) while a different wrist roll of the same target is clear by
    centimetres (measured offline, ``offline/carry_plan_init1_r196.json``).
    The order is frozen: the live arm first, then the wrist quarter/half turns,
    then the elbow-mirrored variants of those.
    """
    base = np.asarray(q_seed, dtype=np.float64).reshape(7).copy()
    flip = np.pi if base[6] < 0 else -np.pi
    seeds = [base]
    for roll in (flip, np.pi / 2.0, -np.pi / 2.0):
        wrist = base.copy()
        wrist[6] = base[6] + roll
        seeds.append(wrist)
    elbow = base.copy()
    elbow[3] = -base[3] - np.pi
    seeds.append(elbow)
    for roll in (flip, np.pi / 2.0, -np.pi / 2.0):
        wrist = elbow.copy()
        wrist[6] = base[6] + roll
        seeds.append(wrist)
    # clip to the *declared per-joint box* and drop duplicates, so the row that
    # is tried is the row that is recorded.  A single symmetric clip is wrong
    # here: joint2 is [-1.7628, 1.7628] and joint6 is [-0.0175, 3.7525].
    low = (np.asarray(joint_low, dtype=np.float64).reshape(7) if joint_low is not None
           else np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973]))
    high = (np.asarray(joint_high, dtype=np.float64).reshape(7) if joint_high is not None
            else np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973]))
    rows, seen = [], set()

    def _push(candidate) -> None:
        clipped = np.clip(np.asarray(candidate, dtype=np.float64).reshape(7), low, high)
        key = tuple(np.round(clipped, 6))
        if key in seen:
            return
        seen.add(key)
        rows.append(clipped)

    for seed in seeds:
        _push(seed)
    if n_random > 0:
        # The live posture is one point of a seven-dimensional space, and a
        # local Jacobian IK can fail to leave its basin: r196/init1c recorded
        # pos_error 0.203 m with every joint pushed onto a limit from all eight
        # structured seeds.  Deterministic samples of the declared joint box are
        # neutral (they encode nothing about the scene or the initial state) and
        # give the same terminal policy a chance to accept some branch.
        gen = rng or np.random.default_rng(0)
        for _ in range(int(n_random)):
            _push(low + (high - low) * gen.random(7))
    return rows


def execute_loaded_carry(env, *, reaching, prior_atom: dict | None,
                         limits: dict | None = None,
                         log: Callable[[dict], None] | None = None,
                         abort_extra: Callable[[], str | None] | None = None) -> dict:
    """Plan from the live grasp, drive OSC, release only after support."""
    if getattr(env, "stub_carry_result", None) is not None:
        row = dict(env.stub_carry_result)
        row.setdefault("hybrid", True)
        row.setdefault("physical_attachment_in_mujoco", False)
        if log is not None:
            for i in range(int(row.get("steps") or 0)):
                log({"i": i, "action": [0.0] * 6 + [1.0], "controller": "planner_carry"})
        return row
    cfg = dict(CARRY_LIMITS)
    if limits:
        cfg.update({k: v for k, v in limits.items() if k in CARRY_LIMITS or k in (
            "max_bowl_tilt_rad", "max_tcp_speed_m_s", "max_tcp_accel_m_s2",
            "max_bowl_speed_m_s", "max_bowl_angvel_rad_s",
            "hover_above_site_m", "upright_lift_m",
            "descend_clearance_m", "execute_max_steps", "release_hold_steps",
            "press_step_m", "press_rounds", "press_step_steps",
            "press_pos_tol_m", "press_bowl_xy_tol_m", "press_min_descent_m",
            "close_gripper", "open_gripper", "planner_time_limit_s",
            "planner_max_nodes", "corridor_clearance_m", "tcp_tol_m",
            "rot_tol_rad", "terminal_zone_m")})
    out: dict[str, Any] = {
        "ok": False,
        "hybrid": True,
        "oracle_assisted": True,
        "controller": "planner",
        "gripper_source": "planner_hold_closed_then_release",
        "not_model_gripper": True,
        "physical_attachment_in_mujoco": False,
        "steps": 0,
        "released": False,
        "reason": None,
        "limits": cfg,
    }
    try:
        payload = capture_payload(env)
    except Exception as exc:  # noqa: BLE001
        out["reason"] = f"payload_capture_failed:{type(exc).__name__}"
        return out
    live_qpos_before = np.asarray(env.data.qpos, dtype=np.float64).copy()
    out["payload_rel_captured"] = True
    bowl_now = goals.body_pos(env, "akita_black_bowl_1")
    site = goals.site_geometry(env, "flat_stove_1_cook_region")
    if bowl_now is None or site is None:
        out["reason"] = "site_or_bowl_missing"
        return out
    hover_z = float(site["pos"][2]) + float(cfg["hover_above_site_m"])
    upright_pos = np.asarray(bowl_now, dtype=np.float64).copy()
    upright_pos[2] = max(float(upright_pos[2]) + float(cfg["upright_lift_m"]), hover_z - 0.02)
    place_pos = np.asarray(site["pos"], dtype=np.float64).copy()
    place_pos[2] = hover_z
    rest = resting_bowl_position(env)
    if not rest.get("available"):
        out["reason"] = f"place_geometry:{rest.get('reason')}"
        return out
    down_pos = np.asarray(rest["pos"], dtype=np.float64).copy()
    out["place_geometry"] = {k: (v.tolist() if hasattr(v, "tolist") else v)
                             for k, v in rest.items()}
    _, bowl_rot_now = env.shadow().body_pose("akita_black_bowl_1_main")
    up_rot = leveled_bowl_rotation(bowl_rot_now)
    out["place_geometry"]["yaw_preserved"] = True
    collision = _carry_collision(env, payload, clearance=float(cfg["corridor_clearance_m"]))
    policy = contact_policy("bowl_to_stove")
    shadow = env.shadow()
    q_now = shadow.get_arm()
    joint_low = np.asarray(shadow.joint_low, dtype=np.float64).reshape(7)
    joint_high = np.asarray(shadow.joint_high, dtype=np.float64).reshape(7)
    out["start_q"] = [round(float(v), 6) for v in q_now]
    out["start_tcp"] = [round(float(v), 6) for v in np.asarray(env.tcp_pose()[0]).reshape(3)]
    tcp_rot_now = np.asarray(env.tcp_pose()[1], dtype=np.float64).reshape(3, 3)

    def plan_segment(label, tcp_pos, tcp_rot, seed, *, time_limit_s=None, waiver=False,
                     n_random=None, start_q=None):
        # plan_to_pose starts from shadow.get_arm(), and it leaves the shadow at
        # whatever IK solution it last checked.  Without this restore every
        # attempt after the first planned from a leftover solution instead of
        # from the live arm: r196/init1d's later attempts reported
        # start_in_collision and IK pushed onto the joint limits because of it.
        #
        # ``start_q`` is the node the previous rung of a ladder ends on.  Every
        # rung is planned *before* any of them is executed, so a rung planned
        # from the live arm would be executed from the previous rung's end and
        # the edge between the two would never be checked (r196 offline
        # ``ladder_level_fix2`` measured exactly that: rung 2 refused with
        # start_in_collision because its planned start was the live posture,
        # not the node the arm will actually be holding).
        q_start = q_now if start_q is None else np.asarray(start_q, dtype=np.float64).reshape(7)
        shadow.set_arm(q_start)
        shadow.forward()
        planned = motion_mod.plan_to_pose(
            collision, tcp_pos, tcp_rot,
            seeds=_segment_seeds(seed, joint_low=joint_low, joint_high=joint_high,
                                 rng=np.random.default_rng(0),
                                 n_random=(CARRY_RANDOM_SEEDS if n_random is None
                                           else int(n_random))),
            rng=np.random.default_rng(0),
            time_limit_s=float(time_limit_s or cfg["planner_time_limit_s"]),
            max_nodes=int(cfg["planner_max_nodes"]),
            terminal_policy=policy,
            terminal_zone_m=float(cfg["terminal_zone_m"]),
            start_clearance_waiver=bool(waiver))
        planned["segment"] = label
        planned["ik_seeds_tried"] = [row.get("seed") for row in (planned.get("ik") or [])]
        if start_q is not None:
            planned["planned_from"] = "previous_rung_end"
        shadow.set_arm(q_now)
        shadow.forward()
        return planned

    # The bowl is round, so a carry may hold it at any heading.  The heading the
    # learning stage happens to leave behind decides which way the wrist has to
    # turn to bring the bowl level again, and that decides whether the wrist can
    # pass the fixed scenery at all.  Trying the declared heading first and the
    # three quarter turns after it is a *goal* choice for this geometric
    # skill, not a threshold change: every candidate is judged by the same
    # clearance and the same terminal policy, and the one used is recorded.
    lift_floor = float(bowl_now[2]) + float(CARRY_MIN_UPRIGHT_CLEARANCE_M) - float(upright_pos[2])
    carry_attempts: list[dict] = []
    chosen = None
    for extra in CARRY_LIFT_FALLBACK_M:
        if extra < lift_floor:
            carry_attempts.append({"lift_extra_m": round(float(extra), 6),
                                   "skipped": "below_min_clearance"})
            continue
        up_pos_i = np.asarray(upright_pos, dtype=np.float64).copy()
        up_pos_i[2] += float(extra)
        for yaw_deg in CARRY_YAW_VARIANTS_DEG:
            rot_i = _yaw_variant(up_rot, yaw_deg)
            row = {"lift_extra_m": round(float(extra), 6), "yaw_deg": float(yaw_deg),
                   "bowl_z": round(float(up_pos_i[2]), 6), "ok": False, "segments": []}
            carry_attempts.append(row)
            tcp_up, _ = tcp_for_bowl_pose(payload, up_pos_i, rot_i)
            first = plan_segment("upright", tcp_up, rot_i, q_now,
                                 time_limit_s=_variant_time(cfg, extra, yaw_deg),
                                 waiver=True)
            row["segments"].append(_segment_row(first))
            if not first.get("ok"):
                row["reason"] = first.get("reason")
                row["failed_plan"] = {k: v for k, v in first.items() if k != "path"}
                continue
            segs = [first]
            seed = np.asarray(first["path"][-1], dtype=np.float64)
            failed = None
            for label, pos_i in (("hover", place_pos), ("descend", down_pos)):
                tcp_i, _ = tcp_for_bowl_pose(payload, pos_i, rot_i)
                planned = plan_segment(label, tcp_i, rot_i, seed,
                                       time_limit_s=_variant_time(cfg, extra, yaw_deg))
                row["segments"].append(_segment_row(planned))
                if not planned.get("ok"):
                    failed = (label, planned)
                    break
                segs.append(planned)
                seed = np.asarray(planned["path"][-1], dtype=np.float64)
            if failed is not None:
                row["reason"] = f"plan_failed:{failed[0]}:{failed[1].get('reason')}"
                row["failed_plan"] = {k: v for k, v in failed[1].items() if k != "path"}
                continue
            row["ok"] = True
            chosen = {"yaw_deg": float(yaw_deg), "lift_extra_m": float(extra),
                      "paths": segs, "rot": rot_i, "bowl_z": float(up_pos_i[2])}
            break
        if chosen is not None:
            break
    out["carry_attempts"] = carry_attempts
    out["carry_variant_order"] = {"lift_extra_m": list(CARRY_LIFT_FALLBACK_M),
                                  "yaw_deg": list(CARRY_YAW_VARIANTS_DEG),
                                  "why": "declared heading first, then quarter turns; "
                                         "the first plan that is clear and reachable wins"}
    if chosen is None:
        # The upright lift is one goal among several.  r196/init1e measured why
        # it can be unreachable from a live grasp: of 400 neutral IK seeds for
        # that one pose, 200 converge and *none* can stand there without a
        # forbidden contact (the wrist sits on the wine rack / wine bottle), so
        # no seed count fixes it.  What is reachable is the transfer itself --
        # recorded offline at 27 of 61 clean seeds for the pose above the stove
        # in the grasped tilt.  So try that transfer as a ladder of short hops in
        # TCP space, with the same corridor clearance and the same terminal
        # policy per rung: horizontally toward the stove in the grasped tilt,
        # then turn the bowl level at that height, then descend.  This is a goal
        # choice for this geometric skill, not a threshold change.
        ladder_rows = []
        tcp_start = np.asarray(out["start_tcp"], dtype=np.float64).reshape(3)
        for yaw_deg in CARRY_YAW_VARIANTS_DEG:
            rot_lvl = _yaw_variant(up_rot, yaw_deg)
            tcp_hover, tcp_hover_rot = tcp_for_bowl_pose(payload, place_pos, rot_lvl)
            tcp_down, tcp_down_rot = tcp_for_bowl_pose(payload, down_pos, rot_lvl)
            # The turn that levels the bowl is a rotation of the *tool*, not of
            # the bowl matrix: mixing the two measured 3.13 rad on a bowl that
            # is 0.264 rad off level (r196 offline ``ladder_level_fix``).  Step
            # it in declared increments so no single rung has to solve the whole
            # turn, and keep the rung count from a fixed increment rather than
            # from whatever the wrist happens to allow.
            turn_rv = np.asarray(motion_mod._rotvec(tcp_rot_now, tcp_hover_rot),
                                 dtype=np.float64).reshape(3)
            turn_ang = float(np.linalg.norm(turn_rv))
            turn_steps = max(1, int(math.ceil(turn_ang / CARRY_LEVEL_STEP_RAD)))
            for stepped in (False, True):
                rungs = [(f"ladder_{int(round(float(frac) * 100)):03d}",
                          tcp_start + (tcp_hover - tcp_start) * float(frac), tcp_rot_now)
                         for frac in CARRY_LADDER_FRACS]
                if stepped:
                    for k in range(1, turn_steps + 1):
                        rungs.append((f"level_{k:02d}of{turn_steps:02d}", tcp_hover,
                                      _interp_rot(tcp_rot_now, tcp_hover_rot,
                                                  k / float(turn_steps))))
                else:
                    rungs.append(("ladder_level", tcp_hover, tcp_hover_rot))
                rungs.append(("descend", tcp_down, tcp_down_rot))
                row = {"yaw_deg": float(yaw_deg), "ok": False, "segments": [],
                       "level_stepped": bool(stepped),
                       "level_turn_rad": round(turn_ang, 4), "level_steps": turn_steps}
                ladder_rows.append(row)
                segs = []
                seed = q_now
                failed = None
                for label, pos_i, rot_i in rungs:
                    # every rung is planned from the node the previous rung ends
                    # on: planning them all from the live arm would leave the
                    # joins between rungs unchecked (r196 offline fix2)
                    planned = plan_segment(label, pos_i, rot_i, seed,
                                           time_limit_s=CARRY_LADDER_TIME_LIMIT_S,
                                           waiver=(not segs),
                                           start_q=(None if not segs else seed))
                    row["segments"].append(_segment_row(planned))
                    if not planned.get("ok"):
                        failed = (label, planned)
                        break
                    segs.append(planned)
                    seed = np.asarray(planned["path"][-1], dtype=np.float64)
                if failed is not None:
                    row["reason"] = f"plan_failed:{failed[0]}:{failed[1].get('reason')}"
                    row["failed_plan"] = {k: v for k, v in failed[1].items() if k != "path"}
                    continue
                row["ok"] = True
                chosen = {"yaw_deg": float(yaw_deg), "lift_extra_m": None,
                          "paths": segs, "rot": rot_lvl, "bowl_z": float(bowl_now[2]),
                          "ladder": True, "ladder_level_stepped": bool(stepped)}
                break
            if chosen is not None:
                break
        out["ladder_attempts"] = ladder_rows
    if chosen is None:
        # A lift the whole arm cannot make is not the only way to the stove: the
        # grasp already raised the bowl clear of the table, so try the transfer
        # straight to above the stove, judged by the same clearance and the same
        # terminal policy.  Recorded either way.
        direct_rows = []
        for yaw_deg in CARRY_YAW_VARIANTS_DEG:
            rot_i = _yaw_variant(up_rot, yaw_deg)
            tcp_i, _ = tcp_for_bowl_pose(payload, place_pos, rot_i)
            direct = plan_segment("hover", tcp_i, rot_i, q_now,
                                  time_limit_s=_variant_time(cfg, 0.0, yaw_deg),
                                  waiver=True)
            direct_rows.append({"yaw_deg": float(yaw_deg), **_segment_row(direct)})
            if direct.get("ok"):
                chosen = {"yaw_deg": float(yaw_deg), "lift_extra_m": 0.0,
                          "paths": [direct], "rot": rot_i, "bowl_z": float(bowl_now[2]),
                          "direct_transfer": True}
                break
        out["direct_transfer_attempts"] = direct_rows
    if chosen is None:
        last = next((r for r in reversed(carry_attempts) if r.get("reason")), {})
        out["reason"] = f"plan_failed:carry:{last.get('reason')}"
        # copy, never alias: ``attempts`` below contains the row whose own
        # ``failed_plan`` is this dict, and aliasing it made the evidence
        # writer raise "Circular reference detected" (r196/init1c stage 2)
        out["failed_plan"] = copy.deepcopy(last.get("failed_plan") or {})
        out["failed_plan"].update({"segment": "upright",
                                   "attempts": copy.deepcopy(carry_attempts[-6:]),
                                   "yaw_deg": last.get("yaw_deg")})
        return out
    out["transport_yaw_deg"] = chosen["yaw_deg"]
    if chosen.get("ladder"):
        out["upright_lift_extra_m"] = None
        out["upright_lift_skipped"] = "waypoint_ladder"
    elif chosen.get("direct_transfer"):
        out["upright_lift_extra_m"] = None
        out["upright_lift_skipped"] = "direct_transfer"
    else:
        out["upright_lift_extra_m"] = round(float(chosen["lift_extra_m"]), 6)
        out["upright_lift_skipped"] = None
    paths = chosen["paths"]
    out["segments"] = [p.get("planner") for p in paths]
    if not np.allclose(np.asarray(env.data.qpos, dtype=np.float64), live_qpos_before):
        out["reason"] = "planning_wrote_live_qpos"
        return out

    dt_s = 0.05
    try:
        live_dt = env.control_timestep() if hasattr(env, "control_timestep") else None
        if live_dt:
            dt_s = float(live_dt)
    except Exception:  # noqa: BLE001
        dt_s = 0.05
    monitor = CarryMonitor(prior_atom=prior_atom, limits=cfg, dt_s=dt_s).bind(env)

    def abort(_row=None):
        extra = abort_extra() if abort_extra else None
        if extra:
            return extra
        return monitor()

    remaining = int(cfg["execute_max_steps"])
    for planned in paths:
        if remaining <= 0:
            out["reason"] = "carry_step_budget"
            return out
        run = motion_mod.execute_joint_path(
            env, planned["path"],
            gripper=float(cfg["close_gripper"]),
            max_steps=remaining,
            tcp_tol_m=float(cfg["tcp_tol_m"]),
            rot_tol_rad=float(cfg["rot_tol_rad"]),
            log=log, abort_fn=abort)
        out["steps"] += int(run.get("steps") or 0)
        remaining = int(cfg["execute_max_steps"]) - int(out["steps"])
        if run.get("aborted"):
            out["reason"] = run.get("reason") or "carry_aborted"
            out["aborted"] = True
            return out
        if not run.get("ok"):
            out["reason"] = f"execute_failed:{planned.get('segment')}:{run.get('reason')}"
            out["execute"] = {k: v for k, v in run.items()
                              if k not in ("trajectory", "actions", "tcp_trace")}
            return out

    support = release_allowed(env)

    def _native_flags(reading: dict) -> dict:
        """The native support flags, whether wrapped by grasp_confirm or raw."""
        detail = reading.get("support") or reading
        return detail.get("native_on") or detail

    if not support["allowed"]:
        native = _native_flags(support)
        # The descend path stops a *declared clearance* above the burner, while
        # the native support reading needs the bowl to be touching it.  Those two
        # rules deadlock: r196/init1f placed the bowl within 1.8 mm in xy with
        # height_ok/xy_ok/under all true and was refused only because
        # parent_contact was false.  The way out is the declared small-step
        # entry used for the grasp: close the last millimetres in guarded
        # increments and stop at the first reading that says the bowl is
        # supported.  Contact can only be detected after it happens; it is never
        # claimed beforehand and qpos is never written to undo it.
        ready = (bool(native.get("height_ok")) and bool(native.get("xy_ok"))
                 and bool(native.get("under"))
                 and native.get("parent_contact") is False)
        if not ready:
            out["press_onto_support"] = {
                "enabled": False, "why": "not_cleanly_above_the_burner",
                "height_ok": native.get("height_ok"), "xy_ok": native.get("xy_ok"),
                "under": native.get("under"),
                "parent_contact": native.get("parent_contact")}
        else:
            press = {"enabled": True,
                     "why": "descend stops above the burner; the support reading "
                            "needs contact",
                     "step_m": float(cfg["press_step_m"]),
                     "rounds_allowed": int(cfg["press_rounds"]), "rounds": []}
            bowl_start = goals.body_pos(env, "akita_black_bowl_1")
            while (out["steps"] < int(cfg["execute_max_steps"])
                   and len(press["rounds"]) < int(cfg["press_rounds"])):
                pos, rot = env.tcp_pose()
                pos = np.asarray(pos, dtype=np.float64).reshape(3)
                target = pos - np.array([0.0, 0.0, float(cfg["press_step_m"])])
                run = motion_mod.servo_toward(
                    env, target, rot, gripper=float(cfg["close_gripper"]),
                    max_steps=int(cfg["press_step_steps"]),
                    pos_tol_m=float(cfg["press_pos_tol_m"]),
                    rot_tol_rad=float(cfg["rot_tol_rad"]),
                    log=log, abort_fn=abort)
                taken = int(run.get("steps") or 0)
                out["steps"] += taken
                support = release_allowed(env)
                native = _native_flags(support)
                bowl_now = goals.body_pos(env, "akita_black_bowl_1")
                moved = (None if bowl_start is None or bowl_now is None else
                         float(np.linalg.norm(np.asarray(bowl_now[:2])
                                              - np.asarray(bowl_start[:2]))))
                press["rounds"].append({
                    "steps": taken, "servo_ok": bool(run.get("ok")),
                    "servo_reason": run.get("reason"),
                    "tcp_z": round(float(pos[2]), 5),
                    "parent_contact": native.get("parent_contact"),
                    "passed": bool(support.get("allowed")),
                    "bowl_xy_moved_m": None if moved is None else round(moved, 5)})
                if support.get("allowed"):
                    break
                if run.get("aborted"):
                    press["aborted"] = run.get("reason")
                    break
                if moved is not None and moved > float(cfg["press_bowl_xy_tol_m"]):
                    press["aborted"] = "press_pushed_bowl"
                    break
                if taken == 0:
                    press["aborted"] = "press_no_motion"
                    break
                # If the arm stops descending while the support reading still
                # says "no contact", something is blocking it: stop pressing
                # instead of pushing the bowl into the burner.
                after_z = float(np.asarray(env.tcp_pose()[0]).reshape(3)[2])
                if (float(pos[2]) - after_z) < float(cfg["press_min_descent_m"]):
                    press["aborted"] = "press_no_descent"
                    press["descent_m"] = round(float(pos[2]) - after_z, 6)
                    break
            out["press_onto_support"] = press
    out["support_at_place"] = {k: support[k] for k in support if k != "support"}
    out["support_detail"] = support.get("support")
    if not support["allowed"]:
        out["reason"] = "release_refused_no_support"
        return out
    hold = int(cfg["release_hold_steps"])
    for index in range(hold):
        action = np.zeros(7, dtype=np.float64)
        action[6] = float(cfg["open_gripper"])
        env.step(action)
        out["steps"] += 1
        if log is not None:
            log({"i": out["steps"] - 1, "action": [float(v) for v in action],
                 "controller": "planner_release"})
        halt = abort()
        if halt and halt not in ("grasp_lost_during_carry",):
            out["reason"] = halt
            out["released"] = True
            return out
    out["released"] = True
    tcp_pos, tcp_rot = env.tcp_pose()
    bowl_before = goals.body_pos(env, "akita_black_bowl_1")
    lift_target = np.asarray(tcp_pos, dtype=np.float64).reshape(3) + np.array([0.0, 0.0, 0.05])

    def retreat_abort(_row=None):
        bowl = goals.body_pos(env, "akita_black_bowl_1")
        if bowl_before is None or bowl is None:
            return "retreat_bowl_unreadable"
        if float(np.linalg.norm(np.asarray(bowl[:2]) - np.asarray(bowl_before[:2]))) > 0.003:
            return "retreat_pushed_bowl"
        if prior_atom is not None:
            reading = goals.evaluate_atom(env, prior_atom)
            if reading.get("available") and reading.get("passed") is False:
                return "prior_atom_lost_during_retreat"
        return None

    retreat = motion_mod.servo_toward(
        env, lift_target, tcp_rot, gripper=float(cfg["open_gripper"]),
        max_steps=24, log=log, abort_fn=retreat_abort)
    out["steps"] += int(retreat.get("steps") or 0)
    out["retreat"] = {k: retreat.get(k) for k in ("ok", "reason", "steps")}
    if retreat_abort() is not None:
        out["reason"] = retreat_abort()
        return out
    clear = env.collision_model(clearance=0.0).check(env.shadow().get_arm())
    out["retreat"]["clear_after"] = bool(clear.get("ok"))
    out["retreat"]["violations"] = (clear.get("violations") or [])[:3]
    if not clear.get("ok"):
        out["reason"] = "retreat_still_in_collision"
        return out
    out["ok"] = True
    out["reason"] = "placed_and_released"
    return out

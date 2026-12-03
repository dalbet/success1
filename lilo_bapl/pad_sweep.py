"""Pinch one measured rim box between the real finger pads.

Geometry was read at the empty-bowl init (runs_lilo/r181/geometry_read.json),
with no grasp command:

* pad geoms ``gripper0_right_finger1_pad_collision`` and ``finger2`` sit on
  bodies ``gripper0_right_finger_joint1_tip`` and ``joint2_tip``;
* their centers are at grip-site ``x = ±0.042 m``, ``z = -0.0036 m``;
* the box half-extents in the site frame are 4 mm along the jaw (site X),
  8 mm tangential (site Y) and 8 mm vertical (site Z);
* both finger joints slide on site X;
* each top-ring bowl geom is a box about 1.28 x 9.34 x 18.75 mm, and the
  1.28 mm axis is the wall thickness.

The old gate closed whenever the TCP was within 12 mm of a guessed point.
This module closes only when the selected wall lies in the open-finger
sweep and the three axis errors are inside the tolerances below.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from . import goals
from . import grasp_confirm as grasp_mod
from .boundary import gripper_opening
from .gripper_hold import (
    APERTURE_BAND_M,
    HOLD_CYCLES,
    PAD_HALF_JOINT_OFFSET_M,
    PLANNED_PAD_HALF_GAP_M,
    SETTLE_MAX_STEPS,
    STALL_SPAN_M,
    aperture_room,
    gripper_state,
    install_absolute_pad_half_gap,
    in_nominal_band,
)
from .motion import servo_toward

SCHEME = "pad_sweep_pinch_v1"
PAD_NAMES = (
    "gripper0_right_finger1_pad_collision",
    "gripper0_right_finger2_pad_collision",
)
# Frozen from the geometry read before this calibration moves.
# Jaw half-thickness of a pad is 4 mm; tangential and vertical halves are 8 mm.
# The gate is half of that, so a 4 mm miss still leaves pad/wall overlap,
# and a larger miss is not treated as arrival.
TOL_JAW_M = 0.004
TOL_TANGENT_M = 0.004
TOL_VERTICAL_M = 0.004
THIN_COS_MIN = 0.94
# The arrival test has always meant "the jaw line lies along the wall's thin
# axis".  Expressed as an angle so a half-turn-equivalent pose is accepted:
# acos(0.94) = 0.3479 rad.
THIN_ROT_MAX_RAD = float(np.arccos(THIN_COS_MIN))
BOWL_PUSH_MAX_M = 0.003
ALIGN_STEPS = 40
# r181 loaded descent closed 110 mm of a 126 mm gap in 50 steps.
# The frozen 8-step / 1.5 mm stall test never fired, and the base-frame
# goal stayed a pure translation of the world goal. The only change is
# this step cap. Tolerances, pose, and the control law stay as they were.
DESCEND_STEPS = 150
# A parallel jaw is symmetric under a half turn about its own approach axis:
# the jaw line is the same and the two pads swap.  The approach frame is
# therefore only defined up to ``JAW_HALF_TURN``; the plan picks the member of
# that pair that is closer to the pose the arm already holds, and the same
# convention is used by the arrival test and by the pad-sweep test.
JAW_HALF_TURN = np.diag([-1.0, -1.0, 1.0])
# Rotation the OSC can deliver in one control step at its frozen output_max.
# Used only to size the alignment step budget; it is a measured contract, not
# a success threshold.
ALIGN_MARGIN_STEPS = 10
ALIGN_MAX_STEPS = 120
# The alignment tolerance the geometric skill has always used for the wrist.
ALIGN_ROT_TOL_RAD = 0.08
# Measured realised yaw rate as a fraction of the nominal `output_max * dt`
# authority (see plan_pinch: 0.0134 / 0.025 on C_6to1to7_r190_init2).  Used only
# to size the alignment step budget; the tolerance itself is unchanged.
OSC_ROT_TRACK_FRACTION = 0.5
# A yaw or tilt moves a rim point of radius r by r * angle, so the rotation
# that moves the rim by the existing 3 mm push bound is BOWL_PUSH_MAX_M / r.
# Reported as a classification, never used to widen the push bound itself.
CLOSE_STEPS = 24
LIFT_M = 0.040
STALL_WINDOW = 8
STALL_EPS_M = 0.0015
# Shadow check runs_lilo/r183/hand_clearance.json: the fully open radial
# pose puts a finger 24 mm into the cheese. Half-gap 14 mm and a 12 mm
# higher TCP cleared that earlier cheese pose. The r183 post-cheese pose
# still left finger1 0.59 mm inside the cheese at that height
# (runs_lilo/r183/pose_check.json). One measured lift, capped so the pad
# stays on the wall, is applied before the target is frozen.
LOADED_HALF_GAP_M = 0.014
LOADED_Z_UP_M = 0.012
CHEESE_LIFT_MARGIN_M = 0.002
CHEESE_LIFT_MAX_M = 0.008
# The descend servo stops the first time the TCP enters the frozen 4 mm band, so
# it keeps a systematic vertical lag of up to one band width instead of reaching
# the pose the plan verified as clear.  On r189b/init2 that lag put the pads on
# the rim's top edge (closed at z 0.948) instead of on the wall, and the bowl
# then hung 0.41 rad off level on a line contact.  The same scheme in r186 closed
# z 0.942-0.949 on the wall and the bowl stayed level, so the lag is the
# difference.  One extra settle pass removes it; the band stays the arrival test
# and the settle can only tighten, never widen, what counts as arrived.
DESCEND_SETTLE_M = 0.001
# The frozen success (C_6to1to7_r186_frozen_repro_init0) descends with **no**
# finger-bowl contact at all: its first official pair appears in the close
# phase.  So contact during an open-pad descent is not "arriving on the wall",
# it is the pad brushing a rim plate while the jaws are still open.  On
# r193/init1 that brush reached only 0.05-0.16 mm deep but the light bowl had
# already tipped 3.92 deg by the time the 3 mm push guard fired, i.e. the guard
# was watching the consequence.  Two things change here, and neither moves a
# success threshold:
#
# * the entry is split -- one coarse goal 6 mm above the frozen target, then
#   <= 1 mm goals, so a contact is met with at most one micro step of travel;
# * the first finger-bowl contact stops the descent on the step it appears
#   (``descend_finger_bowl_contact``), and the close is refused.
DESCEND_COARSE_GAP_M = 0.006
DESCEND_MICRO_STEP_M = 0.001
DESCEND_MICRO_STEPS = 8
DESCEND_MICRO_TOL_M = 0.0005
# The joint-ladder fallback leaves this much of the final approach to the
# per-step contact probe (same order as the carry's terminal zone).  A tail
# longer than this is a corridor reaching into the object, not a grasp zone.
# Ten millimetres is the zone the pinch plan itself treats as the grasp: the
# pads straddle the rim there, and the linear entry this fallback replaces has
# no corridor check at all - it is guarded by the same contact probe.
# Declared trigger and legs of the stall detour.  The trigger is "the straight
# entry descended less than this and stopped without contact"; the legs are
# lift, shift away from the nearest body, descend beside the column, return
# under the rim plane, final millimetres.  Caps are per leg and total.
DETOUR_TRIGGER_DESCENT_M = 0.002
DETOUR_LIFT_M = 0.020
DETOUR_SHIFT_M = 0.025
DETOUR_APPROACH_GAP_M = 0.008
# r193/init1 steps 34-39 measured the *lateral* brush that tipped the bowl: the
# pad's inner face pressed into g30/g31 by 0.05-0.16 mm, and every contact point
# stayed 1-4 mm BELOW the plate top (0.9495 -> 0.9468 against a 0.950531 top),
# i.e. the pad slid down the plate's side instead of landing on its face.  The
# nominal 14 mm half-gap is what the cheese entry needs; the mechanism's own
# authorised band is 14 +/- 1 mm, so entering 0.4 mm wider than nominal stays
# inside that band while clearing a measured 0.16 mm brush with margin.  The
# pinch itself is unchanged: it is defined by contact while closing (13.2/6.6 mm
# half-gap on that pose), not by where the descent starts.
DESCEND_ENTRY_HALF_GAP_M = 0.0144


def _r(values) -> list[float]:
    return [round(float(v), 6) for v in np.asarray(values).reshape(-1)]


def _site(env):
    model, data = env.model, env.data
    site = int(model.site_name2id("gripper0_right_grip_site"))
    pos = np.asarray(data.site_xpos[site], dtype=np.float64).reshape(3)
    rot = np.asarray(data.site_xmat[site], dtype=np.float64).reshape(3, 3)
    return pos, rot


def _box(env, gid: int) -> dict:
    model, data = env.model, env.data
    pos = np.asarray(data.geom_xpos[gid], dtype=np.float64).reshape(3)
    mat = np.asarray(data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
    size = np.asarray(model.geom_size[gid], dtype=np.float64).reshape(3)
    corners = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                corners.append(pos + mat @ (np.array([sx, sy, sz]) * size))
    thin = int(np.argmin(size))
    return {
        "gid": int(gid),
        "name": model.geom_id2name(gid),
        "body": model.body_id2name(int(model.geom_bodyid[gid])),
        "pos": pos,
        "mat": mat,
        "size": size,
        "corners": corners,
        "thin_axis": mat[:, thin].copy(),
        "thin_half_m": float(size[thin]),
    }


def _pads(env) -> list[dict]:
    model = env.model
    _, rot = _site(env)
    out = []
    for name in PAD_NAMES:
        gid = int(model.geom_name2id(name))
        box = _box(env, gid)
        center_site = rot.T @ (box["pos"] - _site(env)[0])
        halves = []
        for axis in range(3):
            extent = 0.0
            direction = rot[:, axis]
            for i in range(3):
                extent += abs(float(np.dot(direction, box["mat"][:, i]))) * float(box["size"][i])
            halves.append(extent)
        box["center_site"] = center_site
        box["half_site_m"] = halves
        out.append(box)
    out.sort(key=lambda row: float(row["center_site"][0]))
    return out


def _bowl_box_rows(env) -> list[dict]:
    """Every box geom of the bowl body, independent of the top-ring z window."""
    model = env.model
    body = int(model.body_name2id("akita_black_bowl_1_main"))
    rows = []
    for gid in range(int(model.ngeom)):
        if int(model.geom_bodyid[gid]) != body:
            continue
        if int(model.geom_type[gid]) != 6:
            continue
        rows.append(_box(env, gid))
    return rows


def _top_ring(env) -> list[dict]:
    model, data = env.model, env.data
    body = int(model.body_name2id("akita_black_bowl_1_main"))
    rows = []
    for gid in range(int(model.ngeom)):
        if int(model.geom_bodyid[gid]) != body:
            continue
        if int(model.geom_type[gid]) != 6:
            continue
        rows.append(_box(env, gid))
    if not rows:
        return []
    top = max(float(row["pos"][2]) for row in rows)
    return [row for row in rows if float(row["pos"][2]) >= top - 0.004]


def _controller_goal(env) -> dict:
    part = env.osc_part() if hasattr(env, "osc_part") else None
    goal = env.osc_goal() if hasattr(env, "osc_goal") else {"available": False}
    world = None
    if part is not None and goal.get("available"):
        origin = np.asarray(part.origin_pos, dtype=np.float64).reshape(3)
        ori = np.asarray(part.origin_ori, dtype=np.float64).reshape(3, 3)
        local = np.asarray(goal["goal_pos"], dtype=np.float64).reshape(-1)[:3]
        world = origin + ori @ local
    return {
        "base_frame": goal.get("goal_pos"),
        "world": None if world is None else _r(world),
        "available": bool(goal.get("available")),
    }


def _finger_qpos(env) -> list[float] | None:
    try:
        return _r(env.gripper_qpos())
    except Exception:  # noqa: BLE001
        return None


def _body_pose(env, name: str) -> dict:
    pos = goals.body_pos(env, name)
    quat = goals.body_quat(env, name)
    return {
        "pos": None if pos is None else _r(pos),
        "quat_wxyz": None if quat is None else _r(quat),
    }


def _geom_pos(env, name: str) -> np.ndarray | None:
    try:
        gid = int(env.model.geom_name2id(name))
    except Exception:  # noqa: BLE001
        return None
    return np.asarray(env.data.geom_xpos[gid], dtype=np.float64).reshape(3).copy()


def _joint_limits(env) -> list[dict]:
    """Joints sitting on a position limit.  Reads qpos; does not step."""
    try:
        model, data = env.model, env.data
    except Exception:  # noqa: BLE001
        return []
    rows = []
    for jid in range(int(model.njnt)):
        if not int(model.jnt_limited[jid]):
            continue
        adr = int(model.jnt_qposadr[jid])
        q = float(data.qpos[adr])
        lo, hi = (float(model.jnt_range[jid][0]), float(model.jnt_range[jid][1]))
        if q <= lo + 1e-4 or q >= hi - 1e-4:
            rows.append({
                "joint": model.joint_id2name(jid),
                "qpos": round(q, 6),
                "range": [round(lo, 6), round(hi, 6)],
            })
    return rows


def _pair_contacts(env) -> list[dict]:
    """Every live contact that touches the bowl.  Geom names and body names."""
    model, data = env.model, env.data
    rows = []
    for index in range(int(data.ncon)):
        contact = data.contact[index]
        g1, g2 = int(contact.geom1), int(contact.geom2)
        b1 = model.body_id2name(int(model.geom_bodyid[g1])) or ""
        b2 = model.body_id2name(int(model.geom_bodyid[g2])) or ""
        if "akita_black_bowl" not in b1 and "akita_black_bowl" not in b2:
            continue
        n1 = model.geom_id2name(g1) or ""
        n2 = model.geom_id2name(g2) or ""
        other_body = b2 if "akita_black_bowl" in b1 else b1
        other_geom = n2 if "akita_black_bowl" in b1 else n1
        counted = other_body.startswith("gripper0_") and (
            "finger" in other_body or other_body.endswith("_tip") or "pad" in other_body)
        pad = "pad_collision" in other_geom
        rows.append({
            "geoms": [n1, n2],
            "bodies": [b1, b2],
            "other_body": other_body,
            "other_geom": other_geom,
            "dist_m": round(float(contact.dist), 6),
            "pos": _r(contact.pos),
            "official_finger_body": bool(counted),
            "pad_geom": bool(pad),
            "contact_force_n": "unknown",
        })
    return rows


def _robot_contacts(env) -> list[dict]:
    """Robot contacts with the bowl, cheese, table and stove. Force is unknown
    unless MuJoCo exposes ``mj_contactForce`` for this contact."""
    import mujoco
    model, data = env.model, env.data
    raw = getattr(model, "_model", model)
    rows = []
    for index in range(int(data.ncon)):
        contact = data.contact[index]
        g1, g2 = int(contact.geom1), int(contact.geom2)
        b1 = model.body_id2name(int(model.geom_bodyid[g1])) or ""
        b2 = model.body_id2name(int(model.geom_bodyid[g2])) or ""
        n1 = model.geom_id2name(g1) or ""
        n2 = model.geom_id2name(g2) or ""
        robot = None
        if b1.startswith(("gripper0_", "robot0_")):
            robot, other_b, other_g = (b1, n1), b2, n2
        elif b2.startswith(("gripper0_", "robot0_")):
            robot, other_b, other_g = (b2, n2), b1, n1
        else:
            continue
        if not any(tok in other_b or tok in other_g for tok in (
                "akita_black_bowl", "cream_cheese", "table", "flat_stove",
                # The plate and the bottle stand next to the bowl and the pads
                # hang below the TCP; leaving them out made "no contacts" also
                # mean "nothing next to this gripper", which is not the same
                # claim (C_6to1to7_r196_init2 stalled with this field empty and
                # the plate 78 mm away in x).
                "plate_1", "wine_bottle")):
            continue
        force = "unknown"
        try:
            buf = np.zeros(6, dtype=np.float64)
            mujoco.mj_contactForce(raw, data._data if hasattr(data, "_data") else data, index, buf)
            force = [round(float(v), 4) for v in buf[:3]]
        except Exception:  # noqa: BLE001
            force = "unknown"
        rows.append({
            "geoms": [n1, n2],
            "bodies": [b1, b2],
            "robot_body": robot[0],
            "robot_geom": robot[1],
            "other_body": other_b,
            "other_geom": other_g,
            "dist_m": round(float(contact.dist), 6),
            "pos": _r(contact.pos),
            "official_finger_body": bool(robot[0].startswith("gripper0_") and (
                "finger" in robot[0] or robot[0].endswith("_tip") or "pad" in robot[0])),
            "pad_geom": "pad_collision" in robot[1],
            "contact_force_n": force,
        })
    return rows


def _finger_bowl_contact(env) -> dict | None:
    """First gripper-finger contact with the bowl, if any.

    Used only while the pads are still open and descending: in the frozen
    success that window is contact-free, so any hit is an anomaly about the
    entry pose, not evidence of a grasp.
    """
    for row in _robot_contacts(env):
        blob = f"{row.get('other_body')} {row.get('other_geom')}"
        if row.get("official_finger_body") and "akita_black_bowl" in blob:
            return {
                "robot_body": row.get("robot_body"),
                "robot_geom": row.get("robot_geom"),
                "other_body": row.get("other_body"),
                "other_geom": row.get("other_geom"),
                "dist_m": row.get("dist_m"),
                "pos": row.get("pos"),
            }
    return None


def _project(points, origin, axis) -> tuple[float, float]:
    vals = [float(np.dot(np.asarray(p) - origin, axis)) for p in points]
    return min(vals), max(vals)


def sweep_report(env, chosen_name: str) -> dict:
    """Whether this rim box sits in the gap the open pads will close through."""
    pads = _pads(env)
    if len(pads) != 2:
        return {"ok": False, "reason": "pads_missing"}
    chosen = None
    from_top_ring = True
    for row in _top_ring(env):
        if row["name"] == chosen_name:
            chosen = row
            break
    if chosen is None:
        # The top ring is a 4 mm z window.  A bowl that has been tilted moves
        # its own rim geoms out of that window; the geom is still there and the
        # question ("does this wall sit in the pad sweep?") is still answerable.
        # Look it up by name and say which lookup was used.
        from_top_ring = False
        for row in _bowl_box_rows(env):
            if row["name"] == chosen_name:
                chosen = row
                break
    if chosen is None:
        return {"ok": False, "reason": "chosen_rim_absent_from_bowl_body", "name": chosen_name}
    tcp, rot = _site(env)
    jaw = rot[:, 0].copy()
    tangent = rot[:, 1].copy()
    vertical = rot[:, 2].copy()
    jaw_xy = np.array([jaw[0], jaw[1], 0.0])
    jaw_norm = float(np.linalg.norm(jaw_xy))
    thin = chosen["thin_axis"]
    thin_xy = np.array([thin[0], thin[1], 0.0])
    thin_norm = float(np.linalg.norm(thin_xy))
    cosine = None
    if jaw_norm > 1e-6 and thin_norm > 1e-6:
        cosine = abs(float(np.dot(jaw_xy / jaw_norm, thin_xy / thin_norm)))
    # Interval between the inner pad faces along the jaw.
    c0 = float(pads[0]["center_site"][0])
    c1 = float(pads[1]["center_site"][0])
    h0 = float(pads[0]["half_site_m"][0])
    h1 = float(pads[1]["half_site_m"][0])
    inner0 = c0 + h0
    inner1 = c1 - h1
    box_jaw = _project(chosen["corners"], tcp, jaw)
    box_tan = _project(chosen["corners"], tcp, tangent)
    box_vert = _project(chosen["corners"], tcp, vertical)
    between = box_jaw[1] < inner1 and box_jaw[0] > inner0
    # Cross-section: the box must meet the pad face, not merely the jaw line.
    tan_half = float(min(pads[0]["half_site_m"][1], pads[1]["half_site_m"][1]))
    vert_half = float(min(pads[0]["half_site_m"][2], pads[1]["half_site_m"][2]))
    pad_z = float(np.mean([pads[0]["center_site"][2], pads[1]["center_site"][2]]))
    tan_overlap = not (box_tan[1] < -tan_half or box_tan[0] > tan_half)
    vert_overlap = not (box_vert[1] < pad_z - vert_half or box_vert[0] > pad_z + vert_half)
    return {
        "ok": bool(between and tan_overlap and vert_overlap and cosine is not None
                   and cosine >= THIN_COS_MIN),
        "between_inner_faces": bool(between),
        "tangent_overlap": bool(tan_overlap),
        "vertical_overlap": bool(vert_overlap),
        "thin_cosine": None if cosine is None else round(float(cosine), 6),
        "inner_faces_m": [round(inner0, 6), round(inner1, 6)],
        "box_on_jaw_m": [round(box_jaw[0], 6), round(box_jaw[1], 6)],
        "box_on_tangent_m": [round(box_tan[0], 6), round(box_tan[1], 6)],
        "box_on_vertical_m": [round(box_vert[0], 6), round(box_vert[1], 6)],
        "pad_center_site": [_r(pads[0]["center_site"]), _r(pads[1]["center_site"])],
        "pad_half_site_m": [pads[0]["half_site_m"], pads[1]["half_site_m"]],
        "rim": chosen["name"],
        "rim_lookup": "top_ring" if from_top_ring else "named_geom_fallback",
        "rim_pos": _r(chosen["pos"]),
        "thin_half_m": round(float(chosen["thin_half_m"]), 6),
    }


def _cheese_near_bowl(env) -> bool:
    cheese = goals.body_pos(env, "cream_cheese_1")
    bowl = goals.body_pos(env, "akita_black_bowl_1")
    if cheese is None or bowl is None:
        return False
    return float(np.linalg.norm(np.asarray(cheese)[:2] - np.asarray(bowl)[:2])) <= 0.05


def _two_rim_candidates(ring, bowl_pos, cheese_pos) -> list[dict]:
    """The rim farthest from the cheese, and the rim on the opposite side."""
    bowl_xy = np.asarray(bowl_pos)[:2]
    cheese_xy = np.asarray(cheese_pos)[:2]

    def away(row) -> float:
        return float(np.linalg.norm(np.asarray(row["pos"])[:2] - cheese_xy))

    first = max(ring, key=away)
    first_rad = np.asarray(first["pos"])[:2] - bowl_xy
    second = min(ring, key=lambda row: float(np.dot(
        np.asarray(row["pos"])[:2] - bowl_xy, first_rad)))
    out = [first]
    if second["name"] != first["name"]:
        out.append(second)
    return out


def _frame_options(row, bowl_pos) -> list[tuple[str, np.ndarray]]:
    """The two parallel-jaw frames on one rim: as framed, and its half turn."""
    framed = _jaw_frame(row, bowl_pos)
    if framed is None:
        return []
    rot = np.asarray(framed[1], dtype=np.float64)
    return [("as_framed", rot), ("half_turn", rot @ JAW_HALF_TURN)]


def _ring_order(ring, bowl_pos, cheese_pos) -> list[dict]:
    """The distance-ordered pair first, then the rest of the ring, far to near.

    ``_two_rim_candidates`` decides *where* to stand when every rim has to be
    lifted over the cheese.  When some rim does not, the lift order is the wrong
    order: it picks the rim farthest from the cheese, which is exactly the rim
    whose inner finger makes the hand lean over the cheese.  This order is only
    a deterministic scan order; the choice is made by feasibility.
    """
    head = _two_rim_candidates(ring, bowl_pos, cheese_pos)
    seen = {row["name"] for row in head}
    cheese_xy = np.asarray(cheese_pos)[:2]
    rest = [row for row in ring if row["name"] not in seen]
    rest.sort(key=lambda row: -float(np.linalg.norm(
        np.asarray(row["pos"])[:2] - cheese_xy)))
    return head + rest


def _rotvec_norm(a, b) -> float:
    """Angle of the rotation that takes ``b`` to ``a``."""
    from .motion import _rotvec_from_matrix
    return float(np.linalg.norm(_rotvec_from_matrix(
        np.asarray(a, dtype=np.float64) @ np.asarray(b, dtype=np.float64).T)))


def parallel_jaw_error(rot_a, rot_b) -> dict:
    """Grasp-orientation error with the parallel-jaw half turn quotiented out.

    A parallel jaw cannot tell its jaw axis from the opposite axis: the pads
    swap and the jaw line is unchanged.  The directed error is kept next to the
    quotiented one so a reader sees both numbers.
    """
    directed = _rotvec_norm(rot_a, rot_b)
    flipped = _rotvec_norm(np.asarray(rot_a) @ JAW_HALF_TURN, rot_b)
    return {"directed_rad": round(directed, 6),
            "half_turn_rad": round(flipped, 6),
            "grasp_rad": round(min(directed, flipped), 6),
            "half_turn_used": bool(flipped < directed)}


def _jaw_frame(row, bowl_pos, prefer_rot=None, yaw_rad: float = 0.0):
    thin = np.array([row["thin_axis"][0], row["thin_axis"][1], 0.0])
    if float(np.linalg.norm(thin)) < 1e-6:
        return None
    thin = thin / np.linalg.norm(thin)
    outward = np.asarray(row["pos"])[:2] - np.asarray(bowl_pos)[:2]
    if float(np.dot(thin[:2], outward)) < 0.0:
        thin = -thin
    z_axis = np.array([0.0, 0.0, -1.0])
    y_axis = np.cross(z_axis, thin)
    y_axis = y_axis / max(float(np.linalg.norm(y_axis)), 1e-9)
    x_axis = np.cross(y_axis, z_axis)
    rot = np.column_stack([x_axis, y_axis, z_axis])
    choice = {"preferred_available": prefer_rot is not None,
              "chosen": "as_framed"}
    if prefer_rot is not None:
        flipped = rot @ JAW_HALF_TURN
        err = parallel_jaw_error(rot, prefer_rot)
        if err["half_turn_used"]:
            rot = flipped
            choice["chosen"] = "half_turn"
        choice["error"] = err
        choice["as_framed_rad"] = round(_rotvec_norm(
            np.column_stack([x_axis, y_axis, z_axis]), prefer_rot), 6)
    if abs(float(yaw_rad)) > 1e-12:
        c, sn = np.cos(float(yaw_rad)), np.sin(float(yaw_rad))
        rot = rot @ np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]])
        choice = dict(choice, yaw_rad=round(float(yaw_rad), 6))
    base_z = float(row["pos"][2] - (rot @ np.array([0.0, 0.0, -0.0036]))[2])
    return thin, rot, base_z, choice


def _finger_gap(raw, data, half_gap: float) -> None:
    import mujoco
    q_finger = 0.04 * (float(half_gap) / 0.042)
    for name, sign in (("gripper0_right_finger_joint1", 1.0),
                       ("gripper0_right_finger_joint2", -1.0)):
        jid = mujoco.mj_name2id(raw, mujoco.mjtObj.mjOBJ_JOINT, name)
        data.qpos[int(raw.jnt_qposadr[jid])] = sign * q_finger


def _hand_penetrations(raw, data) -> tuple[list[dict], float]:
    import mujoco
    bad = []
    nearest = None
    for gid in range(int(raw.ngeom)):
        body = mujoco.mj_id2name(raw, mujoco.mjtObj.mjOBJ_BODY, int(raw.geom_bodyid[gid])) or ""
        name = mujoco.mj_id2name(raw, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if not body.startswith(("gripper0_", "robot0_")) or "visual" in name:
            continue
        if "collision" not in name and "pad" not in name:
            continue
        for oid in range(int(raw.ngeom)):
            oname = mujoco.mj_id2name(raw, mujoco.mjtObj.mjOBJ_GEOM, oid) or ""
            obody = mujoco.mj_id2name(raw, mujoco.mjtObj.mjOBJ_BODY, int(raw.geom_bodyid[oid])) or ""
            if oname.endswith("_g0"):
                continue
            if not any(tok in obody or tok in oname for tok in (
                "cream_cheese", "table", "flat_stove", "akita_black_bowl")):
                continue
            dist = float(mujoco.mj_geomDistance(raw, data, gid, oid, 0.05, None))
            if nearest is None or dist < nearest:
                nearest = dist
            if dist < 0.0 and len(bad) < 6:
                bad.append({"dist_m": round(dist, 5), "robot": name, "other": oname})
    return bad, float(nearest if nearest is not None else 0.05)


def _set_shadow_half_gap(shadow, half_gap: float) -> None:
    """Shadow fingers only. The live simulator qpos is not written."""
    import mujoco
    joint = float(half_gap) - PAD_HALF_JOINT_OFFSET_M
    raw, data = shadow.raw, shadow.data
    for name, sign in (("gripper0_right_finger_joint1", 1.0),
                       ("gripper0_right_finger_joint2", -1.0)):
        jid = int(mujoco.mj_name2id(raw, mujoco.mjtObj.mjOBJ_JOINT, name))
        data.qpos[int(raw.jnt_qposadr[jid])] = sign * joint


# -- where would the pads actually close? -----------------------------------
# The bowl rim is not a smooth wall: it is a ring of 19 slanted plates, each
# 2.56 x 18.70 x 37.50 mm (half extents 1.28 x 9.34 x 18.75 mm), 1.28 mm thick.
# Two different failures came from misreading that ring and calling both of them
# "contact":
#
#   r191/init2  the pads bit one plate at 0.9501 and 0.9368 m (13.3 mm apart),
#               i.e. one pad above the plate's top edge and one far below it, so
#               the bowl pivoted on the line between them (tilt 0.388 rad);
#   r192/init2  both pads closed on the same plate's *top edge* (0.9487 and
#               0.9500 m, 0.6-1.8 mm below the edge), a line contact again, and
#               the bowl rolled off it (tilt 0.430 rad).
#
# A pinch that carries the bowl puts the ring's cross-section between the pads:
# the pads sit on *different* plates, the height difference is a real face
# (5..12 mm of an 18.75 mm plate), and the lower pad is well below the plate's
# top edge.  Those three quantities are measured on the shadow model, closed to
# first touch, so the choice does not depend on a guessed closing aperture.
PINCH_TOUCH_M = 3.0e-4
PINCH_SPAN_BAND_M = (0.005, 0.012)
PINCH_EDGE_CLEAR_MIN_M = 0.0025
PINCH_CLOSE_HALF_GAPS_M = tuple(round(0.0140 - 0.0002 * k, 5) for k in range(0, 65))
# The height at which the pads bite the ring is what decides the contact pattern,
# so the window is scanned instead of assuming the lowest feasible height.  The
# middle of the window is tried first: both edges are known failure modes
# (12 mm bites the plate's top edge on init2, 26 mm only catches the lip).
HEIGHT_SCAN_M = tuple(round(0.012 + 0.002 * k, 4) for k in range(0, 8))
HEIGHT_SCAN_ORDER_M = tuple(
    sorted(HEIGHT_SCAN_M, key=lambda h: (abs(h - 0.019), -h)))
# A radial jaw closes on one plate's two faces, which is a line contact and lets
# the bowl pivot (r189b 0.410 rad, r191 0.388 rad, r192 0.430 rad).  Turning the
# jaw about the tool axis puts the pads across the *seam* between two plates, and
# that is the only pattern with a recorded level lift (init0/g33: 9.8 mm span,
# pads on g34 and g33).  The offsets are searched, not assumed: on init2 the
# radial frame has no such pose and +25 deg on g23 does (9.98 mm, g23/g22).
SEAM_YAW_DEG = tuple(sorted(
    (v for d in (10.0, 15.0, 20.0, 25.0, 30.0) for v in (d, -d)), key=abs))
SEAM_HEIGHT_M = (0.014, 0.016, 0.018, 0.020, 0.022)
PAD_GEOM_NAMES = ("gripper0_right_finger1_pad_collision",
                  "gripper0_right_finger2_pad_collision")


def _bowl_collision_geoms(raw) -> list[int]:
    """Bowl collision geoms only.

    ``*_g0`` is the scanned visual mesh with ``contype = conaffinity = 0``: the
    pads sit *inside* it, so counting it would report a touch at the open
    aperture and make every candidate look like a pinch.
    """
    import mujoco
    out = []
    for gid in range(int(raw.ngeom)):
        name = mujoco.mj_id2name(raw, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        body = mujoco.mj_id2name(raw, mujoco.mjtObj.mjOBJ_BODY,
                                 int(raw.geom_bodyid[gid])) or ""
        if "akita_black_bowl" not in name and "akita_black_bowl" not in body:
            continue
        if int(raw.geom_contype[gid]) == 0 and int(raw.geom_conaffinity[gid]) == 0:
            continue
        out.append(gid)
    return out


def _box_top_z(raw, data, gid: int) -> float:
    """World top edge of a box geom (the rim plates are boxes)."""
    import mujoco
    if int(raw.geom_type[gid]) != int(mujoco.mjtGeom.mjGEOM_BOX):
        return float(data.geom_xpos[gid][2])
    pos = np.asarray(data.geom_xpos[gid], dtype=np.float64).reshape(3)
    mat = np.asarray(data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
    size = np.asarray(raw.geom_size[gid], dtype=np.float64).reshape(3)
    return float(max(pos[2] + (mat @ (np.array([sx, sy, sz]) * size))[2]
                     for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)))


def predict_pinch(shadow) -> dict:
    """Close the shadow jaw to first touch and report where each pad lands.

    Read-only with respect to the live sim: only ``shadow.data`` moves.
    """
    import mujoco
    raw, data = shadow.raw, shadow.data
    pads = [int(mujoco.mj_name2id(raw, mujoco.mjtObj.mjOBJ_GEOM, name))
            for name in PAD_GEOM_NAMES]
    if any(p < 0 for p in pads):
        return {"ok": False, "reason": "pad_geom_missing"}
    geoms = _bowl_collision_geoms(raw)
    if not geoms:
        return {"ok": False, "reason": "no_bowl_collision_geom"}
    first: dict[int, dict] = {}
    for half in PINCH_CLOSE_HALF_GAPS_M:
        _set_shadow_half_gap(shadow, float(half))
        shadow.forward()
        for pad in pads:
            if pad in first:
                continue
            hits = []
            for gid in geoms:
                buf = np.zeros(6, dtype=np.float64)
                dist = float(mujoco.mj_geomDistance(raw, data, pad, gid, 0.05, buf))
                if dist <= PINCH_TOUCH_M:
                    hits.append({"gid": gid, "dist_m": dist,
                                 "point": [round(float(v), 6) for v in buf[3:6]]})
            if hits:
                hits.sort(key=lambda h: h["dist_m"])
                first[pad] = {"half_gap_m": float(half), "hits": hits[:4]}
        if len(first) == len(pads):
            break
    if len(first) < len(pads):
        return {"ok": False, "reason": "pad_never_contacted_bowl",
                "n_contacted": len(first)}

    per_pad = []
    for pad in pads:
        entry = first[pad]
        best = entry["hits"][0]
        z = float(np.mean([h["point"][2] for h in entry["hits"]]))
        per_pad.append({
            "pad": mujoco.mj_id2name(raw, mujoco.mjtObj.mjOBJ_GEOM, pad),
            "half_gap_m": round(entry["half_gap_m"], 5),
            "z_m": round(z, 6),
            "plate": mujoco.mj_id2name(raw, mujoco.mjtObj.mjOBJ_GEOM, best["gid"]),
            "plate_top_z": round(_box_top_z(raw, data, best["gid"]), 6),
            "plates_touched": sorted({mujoco.mj_id2name(raw, mujoco.mjtObj.mjOBJ_GEOM, h["gid"])
                                      for h in entry["hits"]}),
        })
    zs = [p["z_m"] for p in per_pad]
    span = abs(zs[0] - zs[1])
    low = per_pad[0] if zs[0] <= zs[1] else per_pad[1]
    low_below_edge = float(low["plate_top_z"]) - float(low["z_m"])
    same_plate = bool(set(per_pad[0]["plates_touched"]) & set(per_pad[1]["plates_touched"]))
    checks = {
        "different_plates": not same_plate,
        "span_in_band": PINCH_SPAN_BAND_M[0] <= span <= PINCH_SPAN_BAND_M[1],
        "lower_pad_below_edge": low_below_edge >= PINCH_EDGE_CLEAR_MIN_M,
    }
    return {
        "ok": bool(all(checks.values())),
        "checks": checks,
        "span_m": round(float(span), 6),
        "lower_below_edge_m": round(float(low_below_edge), 6),
        "pads": per_pad,
        "band": {"span_m": list(PINCH_SPAN_BAND_M),
                 "lower_below_edge_m": PINCH_EDGE_CLEAR_MIN_M,
                 "touch_m": PINCH_TOUCH_M},
        "reason": None if all(checks.values()) else ",".join(
            k for k, v in checks.items() if not v),
    }


def _envelope_clear(shadow, chosen_name: str) -> dict:
    """Nominal hand plus the ±1 mm jaw slide and a 4 mm keep-out from cheese, table and stove."""
    import mujoco
    raw, data = shadow.raw, shadow.data
    jaw = np.asarray(data.site_xmat[shadow.eef_site_id], dtype=np.float64).reshape(3, 3)[:, 0]
    pairs = []
    nearest = None
    for gid in range(int(raw.ngeom)):
        body = mujoco.mj_id2name(raw, mujoco.mjtObj.mjOBJ_BODY, int(raw.geom_bodyid[gid])) or ""
        name = mujoco.mj_id2name(raw, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if not body.startswith(("gripper0_", "robot0_")) or "visual" in name:
            continue
        if "collision" not in name and "pad" not in name:
            continue
        for oid in range(int(raw.ngeom)):
            oname = mujoco.mj_id2name(raw, mujoco.mjtObj.mjOBJ_GEOM, oid) or ""
            obody = mujoco.mj_id2name(raw, mujoco.mjtObj.mjOBJ_BODY, int(raw.geom_bodyid[oid])) or ""
            if oname.endswith("_g0"):
                continue
            if not any(tok in obody or tok in oname for tok in (
                "cream_cheese", "table", "flat_stove", "akita_black_bowl")):
                continue
            buf = np.zeros(6, dtype=np.float64)
            dist = float(mujoco.mj_geomDistance(raw, data, gid, oid, 0.05, buf))
            if nearest is None or dist < nearest:
                nearest = dist
            if dist >= 0.05:
                continue
            delta = buf[3:6] - buf[0:3]
            scale = float(np.linalg.norm(delta))
            normal = delta / scale if scale > 1e-9 else np.zeros(3)
            align = abs(float(np.dot(normal, jaw)))
            if "cream_cheese" in obody or "cream_cheese" in oname:
                kind, margin = "cheese", TOL_JAW_M
            elif "table" in obody or "table" in oname or "flat_stove" in obody or "flat_stove" in oname:
                kind, margin = "support", TOL_JAW_M
            else:
                kind, margin = "bowl", 0.0
            pairs.append((dist, align, margin, kind, name, oname))
    room = aperture_room([(d, a, m, k) for d, a, m, k, _r, _o in pairs])
    bad = []
    for dist, _align, margin, kind, robot, other in pairs:
        if dist - margin < 0.0 and len(bad) < 6:
            bad.append({"dist_m": round(dist - margin, 5), "raw_dist_m": round(dist, 5),
                        "robot": robot, "other": other, "kind": kind})
    if not room["accepts_full_band"]:
        for item in room["blocking"]:
            if len(bad) >= 6:
                break
            bad.append({"dist_m": round(item["usable_m"], 5), "robot": "envelope",
                        "other": item["kind"], "kind": item["kind"]})
    return {
        "ok": bool(room["accepts_full_band"] and not any(
            row["kind"] != "bowl" and row["dist_m"] < 0.0 for row in bad)),
        "penetrations": [row for row in bad if row["dist_m"] < 0.0 or row.get("robot") == "envelope"][:6],
        "min_dist_m": float(nearest if nearest is not None else 0.05),
        "room_m": room["room_m"],
        "accepts_full_band": room["accepts_full_band"],
        "cheese_deficit_m": room["cheese_deficit_m"],
        "band_m": APERTURE_BAND_M,
    }


def _shadow_sweep(shadow, row) -> dict:
    """Same pad-interval test as ``sweep_report``, on the shadow pose.

    It must also use the same thin-axis clause: ``sweep_report`` fails arrival
    when ``|cos(jaw, thin_axis)| < THIN_COS_MIN``, i.e. beyond 19.9 deg of yaw.
    The seam yaw scan happily produced poses at 20 and 25 deg, so plan-time and
    arrival-time disagreed by construction: C_6to1to7_r194_init1b descended
    cleanly to within 0.51 mm and then refused its own pose with
    ``wall_not_in_pad_sweep`` (thin_cosine 0.9065).  Checking it here means the
    planner only offers poses the arrival test can accept.
    """
    raw, data = shadow.raw, shadow.data
    tcp = np.asarray(data.site_xpos[shadow.eef_site_id], dtype=np.float64).reshape(3)
    rot = np.asarray(data.site_xmat[shadow.eef_site_id], dtype=np.float64).reshape(3, 3)
    pads = []
    for name in PAD_NAMES:
        gid = int(mujoco_name(raw, name))
        pos = np.asarray(data.geom_xpos[gid], dtype=np.float64).reshape(3)
        mat = np.asarray(data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
        size = np.asarray(raw.geom_size[gid], dtype=np.float64).reshape(3)
        center = rot.T @ (pos - tcp)
        halves = []
        for axis in range(3):
            extent = 0.0
            for i in range(3):
                extent += abs(float(np.dot(rot[:, axis], mat[:, i]))) * float(size[i])
            halves.append(extent)
        pads.append({"center": center, "half": halves})
    pads.sort(key=lambda item: float(item["center"][0]))
    jaw, tangent, vertical = rot[:, 0], rot[:, 1], rot[:, 2]
    corners = row["corners"]
    box_jaw = _project(corners, tcp, jaw)
    box_tan = _project(corners, tcp, tangent)
    box_vert = _project(corners, tcp, vertical)
    inner0 = float(pads[0]["center"][0]) + float(pads[0]["half"][0])
    inner1 = float(pads[1]["center"][0]) - float(pads[1]["half"][0])
    between = box_jaw[1] < inner1 and box_jaw[0] > inner0
    tan_half = float(min(pads[0]["half"][1], pads[1]["half"][1]))
    vert_half = float(min(pads[0]["half"][2], pads[1]["half"][2]))
    pad_z = float(np.mean([pads[0]["center"][2], pads[1]["center"][2]]))
    tan_overlap = not (box_tan[1] < -tan_half or box_tan[0] > tan_half)
    vert_overlap = not (box_vert[1] < pad_z - vert_half or box_vert[0] > pad_z + vert_half)
    thin = np.asarray(row["thin_axis"], dtype=np.float64).reshape(3)
    thin_xy = np.array([thin[0], thin[1], 0.0])
    jaw_xy = np.array([float(jaw[0]), float(jaw[1]), 0.0])
    cosine = None
    if float(np.linalg.norm(jaw_xy)) > 1e-6 and float(np.linalg.norm(thin_xy)) > 1e-6:
        cosine = abs(float(np.dot(jaw_xy / np.linalg.norm(jaw_xy),
                                  thin_xy / np.linalg.norm(thin_xy))))
    return {
        "ok": bool(between and tan_overlap and vert_overlap and cosine is not None
                   and cosine >= THIN_COS_MIN),
        "between_inner_faces": bool(between),
        "tangent_overlap": bool(tan_overlap),
        "vertical_overlap": bool(vert_overlap),
        "thin_cosine": None if cosine is None else round(float(cosine), 6),
    }


def mujoco_name(raw, geom_name: str) -> int:
    import mujoco
    return int(mujoco.mj_name2id(raw, mujoco.mjtObj.mjOBJ_GEOM, geom_name))


def _arm_contacts(shadow) -> list[dict]:
    """Robot geoms against the scene's static structure, at the current shadow pose.

    ``_envelope_clear`` only looks at the hand and only at the task objects, so a
    wrist inside the wooden cabinet's top board reads as clear there.  This reads
    MuJoCo's own narrow phase instead: every contact that has one robot geom and
    one non-robot geom is reported, and the caller decides what a grasp may
    touch (the bowl it closes on).  Fixtures are never allowed.
    """
    import mujoco
    raw, data = shadow.raw, shadow.data
    rows = []
    for i in range(int(data.ncon)):
        contact = data.contact[i]
        g1, g2 = int(contact.geom1), int(contact.geom2)
        n1 = mujoco.mj_id2name(raw, mujoco.mjtObj.mjOBJ_GEOM, g1) or ""
        n2 = mujoco.mj_id2name(raw, mujoco.mjtObj.mjOBJ_GEOM, g2) or ""
        b1 = mujoco.mj_id2name(raw, mujoco.mjtObj.mjOBJ_BODY, int(raw.geom_bodyid[g1])) or ""
        b2 = mujoco.mj_id2name(raw, mujoco.mjtObj.mjOBJ_BODY, int(raw.geom_bodyid[g2])) or ""
        r1 = b1.startswith(("robot0_", "gripper0_"))
        r2 = b2.startswith(("robot0_", "gripper0_"))
        if r1 == r2:
            continue
        rows.append({
            "robot_body": b1 if r1 else b2,
            "robot_geom": n1 if r1 else n2,
            "other_body": b2 if r1 else b1,
            "other_geom": n2 if r1 else n1,
            "dist_m": round(float(contact.dist), 6),
        })
    return rows


#: Bodies a grasp is allowed to touch: the bowl it closes on and the payload in it.
_GRASP_TOUCH_OK = ("akita_black_bowl_1", "cream_cheese_1")

#: Whole-arm poses a rim candidate must survive before it is offered: the pose
#: it is chosen at, the hover it is approached from, and the upright lift the
#: loaded carry will need.  The lift is expressed as a height above the grasp
#: target, so it does not depend on which init is running.
ARM_CHECK_HOVER_UP_M = 0.030
ARM_CHECK_LIFT_UP_M = 0.075


def _arm_path_clear(shadow, target, rot, seed, *, base_z: float,
                    plan_tcp_z: float | None = None) -> dict:
    """The whole arm at the approach hover and at the carry's upright lift.

    A rim can be perfect for the pads and still demand a wrist position inside
    the cabinet's top board.  r196 init1 and init2 both stopped that way: the
    pads were fine, the wrist was not.  Both poses are checked with the same
    question as every other feasibility test here - does MuJoCo report a
    penetration - and a fixture that the arm cannot be at refuses the candidate.
    Nothing is relaxed: a refused candidate is simply not offered.
    """
    from .motion import solve_ik
    out = {"poses": {}, "ok": False, "reason": "no_pose"}
    # the runtime hover is max(plan-time TCP z, target + 30 mm); the plan-time
    # TCP is where the arm already is when the plan is made
    hover_h = max(float(base_z) + ARM_CHECK_HOVER_UP_M, float(target[2]),
                  float(plan_tcp_z) if plan_tcp_z is not None else -1e9)
    levels = {"hover": hover_h,
              "lift": float(target[2]) + ARM_CHECK_LIFT_UP_M}
    blocked = []
    for label, z in levels.items():
        pose = np.asarray(target, dtype=np.float64).copy()
        pose[2] = float(z)
        ik = solve_ik(shadow, pose, rot, seed, max_iter=80, pos_tol=0.002, rot_tol=0.05)
        row = {"tcp_z": round(float(z), 6), "ik_ok": bool(ik.get("ok")),
               "pos_error_m": ik.get("pos_error_m"), "fixture_contacts": []}
        if not ik.get("ok"):
            row["reason"] = "ik_failed"
            blocked.append(label)
            out["poses"][label] = row
            continue
        shadow.set_arm(ik["q"])
        _set_shadow_half_gap(shadow, PLANNED_PAD_HALF_GAP_M)
        shadow.forward()
        bad = [c for c in _arm_contacts(shadow)
               if not str(c.get("other_body", "")).startswith(_GRASP_TOUCH_OK)]
        row["fixture_contacts"] = bad[:4]
        row["q"] = [round(float(v), 4) for v in np.asarray(ik["q"]).reshape(-1)]
        if bad:
            row["reason"] = "fixture_contact"
            blocked.append(label)
        out["poses"][label] = row
    out["blocked"] = blocked
    out["ok"] = not blocked
    out["reason"] = None if out["ok"] else "arm_path_blocked:" + "+".join(blocked)
    return out


def _open_pose(shadow, row, bowl_pos, z_up: float, seed, prefer_rot=None,
               yaw_rad: float = 0.0, plan_tcp_z: float | None = None) -> dict | None:
    """Place the narrowed hand on the shadow model. Does not touch live qpos."""
    from .motion import solve_ik
    framed = _jaw_frame(row, bowl_pos, prefer_rot=prefer_rot, yaw_rad=yaw_rad)
    if framed is None:
        return None
    thin, rot, base_z, choice = framed
    target = np.asarray(row["pos"], dtype=np.float64).copy()
    target[2] = base_z + float(z_up)
    ik = solve_ik(shadow, target, rot, seed, max_iter=80, pos_tol=0.002, rot_tol=0.05)
    # Nominal 14 mm on the shadow only. Live qpos is not written.
    shadow.set_arm(ik["q"])
    _set_shadow_half_gap(shadow, PLANNED_PAD_HALF_GAP_M)
    shadow.forward()
    envelope = _envelope_clear(shadow, row["name"])
    sweep = _shadow_sweep(shadow, row)
    # Whole arm at the hover it will be approached from and at the lift the carry
    # will need.  The hand-only envelope above cannot see a wrist in the cabinet.
    arm_path = _arm_path_clear(shadow, target, rot, seed,
                               base_z=float(base_z) + float(z_up),
                               plan_tcp_z=plan_tcp_z)
    # restore the shadow to this trial's own pose: the checks above moved it
    shadow.set_arm(ik["q"])
    _set_shadow_half_gap(shadow, PLANNED_PAD_HALF_GAP_M)
    shadow.forward()
    # Where would the pads stop if the jaw closed from here?  This is a property
    # of the pose, measured on the shadow, not a threshold on the approach.
    pinch = predict_pinch(shadow)
    ik_ok = bool(ik.get("ok"))
    return {
        "ok": bool(ik_ok and envelope["accepts_full_band"] and sweep["ok"]
                   and arm_path["ok"]),
        "ik_ok": ik_ok,
        "arm_path": arm_path,
        "q": [float(v) for v in np.asarray(ik["q"]).reshape(-1)],
        "pinch": pinch,
        "pinch_ok": bool(pinch.get("ok")),
        "target_pos": target,
        "target_rot": rot,
        "thin_xy": thin,
        "z_up_m": float(z_up),
        "pos_error_m": ik.get("pos_error_m"),
        "penetrations": envelope["penetrations"],
        "min_dist_m": round(envelope["min_dist_m"], 6),
        "cheese_deficit_m": envelope["cheese_deficit_m"],
        "aperture_band_m": APERTURE_BAND_M,
        "sweep": sweep,
        "rim": row,
        "yaw_rad": round(float(yaw_rad), 6),
        "target_rot_choice": choice,
    }


def _clear_row(shadow, row, bowl_pos, seed, prefer_rot=None,
               allow_lift: bool = True, z_up: float | None = None,
               yaw_rad: float = 0.0, plan_tcp_z: float | None = None) -> dict | None:
    """One height (nominal by default), then one cheese-only lift."""
    height = LOADED_Z_UP_M if z_up is None else float(z_up)
    trial = _open_pose(shadow, row, bowl_pos, height, seed, prefer_rot=prefer_rot,
                       yaw_rad=yaw_rad, plan_tcp_z=plan_tcp_z)
    if trial is None or trial["ok"] or not allow_lift:
        return trial
    deficit = float(trial.get("cheese_deficit_m") or 0.0)
    cheese_only = deficit > 0.0 and all(
        str(item.get("kind") or item.get("other")) in ("cheese", "cream_cheese")
        or "cream_cheese" in str(item.get("other"))
        for item in (trial.get("penetrations") or []))
    if cheese_only and 0.0 < deficit <= CHEESE_LIFT_MAX_M:
        lifted = _open_pose(
            shadow, row, bowl_pos, height + deficit + CHEESE_LIFT_MARGIN_M, seed,
            prefer_rot=prefer_rot, yaw_rad=yaw_rad, plan_tcp_z=plan_tcp_z)
        if lifted is not None:
            lifted["nominal_z_up_m"] = height
            lifted["cheese_penetration_m"] = round(deficit, 5)
            lifted["lift_m"] = round(float(deficit + CHEESE_LIFT_MARGIN_M), 5)
            return lifted
    return trial


def _clearance_target(env, row, bowl_pos, prefer_rot=None,
                      allow_lift: bool = True, z_up: float | None = None,
                      yaw_rad: float = 0.0) -> dict | None:
    """IK the open hand on the shadow model. Live qpos is not written."""
    from .motion import ShadowModel
    if _jaw_frame(row, bowl_pos, prefer_rot=prefer_rot) is None:
        return None
    shadow = ShadowModel(env.sim.model)
    shadow.sync(env.sim.data)
    try:
        live_tcp_z = float(env.tcp_pose()[0][2])
    except Exception:  # noqa: BLE001 - the check still runs without it
        live_tcp_z = None
    return _clear_row(shadow, row, bowl_pos, shadow.get_arm(), prefer_rot=prefer_rot,
                      allow_lift=allow_lift, z_up=z_up, yaw_rad=yaw_rad,
                      plan_tcp_z=live_tcp_z)


def _candidate_record(row, trial) -> dict:
    if trial is None:
        reason = "jaw_frame_unavailable"
        ok = False
        penetrations = []
        min_dist = None
        sweep = None
        ik_ok = False
        pos_error = None
    else:
        penetrations = trial.get("penetrations") or []
        sweep = trial.get("sweep")
        ik_ok = bool(trial.get("ik_ok"))
        min_dist = trial.get("min_dist_m")
        pos_error = trial.get("pos_error_m")
        ok = bool(trial.get("ok"))
        arm_path = trial.get("arm_path") or {}
        if ok:
            reason = None
        elif not ik_ok:
            reason = "ik_unreachable"
        elif penetrations:
            reason = "penetration"
        elif not (sweep or {}).get("ok"):
            reason = "pad_sweep_miss"
        elif arm_path and not arm_path.get("ok"):
            reason = str(arm_path.get("reason") or "arm_path_blocked")
        else:
            reason = "not_clear"
    return {
        "name": row["name"],
        "ok": ok,
        "reason": reason,
        "min_dist_m": min_dist,
        "penetrations": penetrations,
        "ik_ok": ik_ok,
        "pos_error_m": pos_error,
        "z_up_m": None if trial is None else trial.get("z_up_m"),
        "lift_m": None if trial is None else trial.get("lift_m"),
        "sweep": sweep,
        "arm_path": None if trial is None else trial.get("arm_path"),
        "pos": _r(row["pos"]),
        "pinch": None if trial is None else trial.get("pinch"),
        "pinch_ok": None if trial is None else trial.get("pinch_ok"),
        "target_rot_choice": None if trial is None else trial.get("target_rot_choice"),
    }


def public_plan(plan: dict) -> dict:
    """Caller-facing plan. A refusal never carries ``chosen_pos`` or ``target_pos``."""
    view = {
        "available": bool(plan.get("available")),
        "reason": plan.get("reason"),
        "scheme": plan.get("scheme"),
        "chosen_rim": plan.get("chosen_rim"),
        "chosen_body": plan.get("chosen_body"),
        "thin_half_m": plan.get("thin_half_m"),
        "alignment_before_yaw": plan.get("alignment_before_yaw"),
        "candidates": plan.get("candidates") or [],
        "g25_selected": plan.get("g25_selected"),
        "pad_center_site_z": plan.get("pad_center_site_z"),
        "tcp_z_up_m": plan.get("tcp_z_up_m"),
        "clearance_lift_m": plan.get("clearance_lift_m"),
        "cheese_penetration_m": plan.get("cheese_penetration_m"),
        "selection": plan.get("selection"),
        "selection_basis": plan.get("selection_basis"),
        "pinch_predicted_ok": plan.get("pinch_predicted_ok"),
        "pinch_fallback": plan.get("pinch_fallback"),
        "pinch": plan.get("pinch"),
        "jaw_yaw_rad": plan.get("jaw_yaw_rad"),
        "nominal_height_rims_clear": plan.get("nominal_height_rims_clear"),
        "min_clearance_m": plan.get("min_clearance_m"),
        "aperture_tol_m": plan.get("aperture_tol_m"),
        "planned_pad_half_gap_m": plan.get("planned_pad_half_gap_m"),
        "confirmed_pad_half_gap_m": plan.get("confirmed_pad_half_gap_m"),
        "finger_half_gap_m": plan.get("finger_half_gap_m"),
        "target_rot_choice": plan.get("target_rot_choice"),
    }
    if view["available"]:
        for key in ("chosen_pos", "target_pos", "tcp_at_plan"):
            if plan.get(key) is not None:
                view[key] = _r(plan[key])
    return view


def align_step_budget(error_rad: float, nominal_authority_rad_per_step: float) -> dict:
    """Steps the alignment servo needs, sized from the *measured* yaw rate.

    ``nominal_authority`` is ``output_max * dt`` from the OSC, which is a
    normalised action clip rather than the yaw the arm resolves per step.  The
    realised rate is a fraction of it (``OSC_ROT_TRACK_FRACTION``), measured on
    C_6to1to7_r190_init2.  The tolerance and the cap are untouched: a budget
    that is still too small fails the same way it did before, it is only no
    longer the deadline that decides.
    """
    authority = max(float(nominal_authority_rad_per_step) * OSC_ROT_TRACK_FRACTION, 1e-6)
    needed = int(max(0.0, float(error_rad)) / authority) + 1
    steps = int(min(max(ALIGN_STEPS, needed + ALIGN_MARGIN_STEPS), ALIGN_MAX_STEPS))
    return {"authority": authority, "needed": needed, "steps": steps,
            "nominal_authority": float(nominal_authority_rad_per_step),
            "fraction": OSC_ROT_TRACK_FRACTION,
            "floor": ALIGN_STEPS, "cap": ALIGN_MAX_STEPS}


def _declared_plan(env, ring, bowl, cheese, preferred) -> dict | None:
    """A pose measured offline, used only if it passes today's own checks.

    The declared pose is a *candidate*, not an override: if the open hand is not
    clear at that pose, or the closed pads would not bite the seam, the search
    below runs and says so.
    """
    if not isinstance(preferred, dict):
        return None
    rim = str(preferred.get("rim") or "")
    row = next((r for r in ring if r["name"].endswith(rim)), None)
    if row is None:
        return None
    frames = dict(_frame_options(row, bowl))
    frame = frames.get(str(preferred.get("frame") or "as_framed"))
    if frame is None:
        return None
    z_up = float(preferred.get("z_up_m") or LOADED_Z_UP_M)
    yaw_rad = float(np.deg2rad(float(preferred.get("yaw_deg") or 0.0)))
    trial = _clearance_target(env, row, bowl, prefer_rot=frame, allow_lift=False,
                              z_up=z_up, yaw_rad=yaw_rad)
    if trial is None:
        return None
    rec = _candidate_record(row, trial)
    rec["stage"] = "declared_probe_pose"
    rec["yaw_deg"] = float(preferred.get("yaw_deg") or 0.0)
    if not (trial["ok"] and trial.get("pinch_ok")):
        return {"rejected": rec, "reason": (
            "declared_pose_not_clear" if not trial["ok"] else "declared_pose_not_seam_pinch")}
    return {"chosen": trial, "record": rec}


def plan_pinch(env, preferred=None) -> dict:
    """One target from the live pads and the rim box whose wall faces the jaw."""
    tcp, rot = _site(env)
    pads = _pads(env)
    ring = _top_ring(env)
    if len(pads) != 2 or not ring:
        return {"available": False, "reason": "geometry_unreadable"}
    jaw = rot[:, 0].copy()
    jaw_xy = np.array([jaw[0], jaw[1], 0.0])
    if float(np.linalg.norm(jaw_xy)) < 0.2:
        return {"available": False, "reason": "jaw_not_horizontal", "jaw": _r(jaw)}
    jaw_xy = jaw_xy / np.linalg.norm(jaw_xy)
    if _cheese_near_bowl(env):
        bowl = goals.body_pos(env, "akita_black_bowl_1")
        cheese = goals.body_pos(env, "cream_cheese_1")
        checked = []
        chosen_clear = None
        selection_stage = None
        declared = _declared_plan(env, ring, bowl, cheese, preferred)
        if declared is not None and declared.get("chosen"):
            chosen_clear = declared["chosen"]
            checked.append(declared["record"])
            selection_stage = "declared_probe_pose"
        if declared is not None and declared.get("rejected"):
            checked.append(dict(declared["rejected"], stage="declared_probe_pose",
                                declared_reject=declared["reason"]))
        # Stage 1: every rim at the frozen nominal height, no lift.  A rim where
        # the open hand is clear without lifting lets the pads close on the wall.
        # The lifted poses put them on the rim's top edge, where a rim pinch is a
        # line contact and the bowl can hang off level (r189b/init2b: 0.410 rad).
        #
        # Both parallel-jaw orientations are evaluated.  The two are the same
        # grasp, but the palm sits on opposite sides of the rim, and the cheese is
        # not in the middle of the bowl: the orientation that happens to be
        # nearest the pre-connector wrist can be the one whose palm leans over
        # the cheese.  The connector is given the plan's rotation, so the
        # orientation chosen here is what the align phase gets anyway.
        if chosen_clear is None:
            deep = []
            wall = []
            seam_clear: dict[str, dict] = {}
            live_err = {}
            for row in _ring_order(ring, bowl, cheese):
                frames = _frame_options(row, bowl)
                if not frames:
                    continue
                for label, frame_rot in frames:
                    err = parallel_jaw_error(frame_rot, rot)["grasp_rad"]
                    for z_up in HEIGHT_SCAN_ORDER_M:
                        trial = _clearance_target(env, row, bowl, prefer_rot=frame_rot,
                                                  allow_lift=False, z_up=z_up)
                        if trial is None:
                            continue
                        checked.append({**_candidate_record(row, trial),
                                        "stage": "height_scan", "frame": label,
                                        "from_live_wrist_rad": round(float(err), 6)})
                        if not trial["ok"]:
                            continue
                        seam_clear[row["name"]] = row
                        live_err[id(trial)] = float(err)
                        if trial.get("pinch_ok"):
                            wall.append(trial)
                        elif abs(float(z_up) - LOADED_Z_UP_M) < 1e-9:
                            deep.append(trial)
            if wall:
                # Both pads land on different rim plates, with a real face between
                # them and the lower pad well below the plate's top edge.  Prefer the
                # most centred span, then the rim farthest from the cheese.
                span_mid = 0.5 * (PINCH_SPAN_BAND_M[0] + PINCH_SPAN_BAND_M[1])
                cheese_xy = np.asarray(cheese)[:2]

                def _score(t: dict):
                    span = float((t.get("pinch") or {}).get("span_m") or 0.0)
                    return (abs(span - span_mid),
                            -float(np.linalg.norm(np.asarray(t["rim"]["pos"])[:2] - cheese_xy)),
                            -float(live_err.get(id(t), 0.0)),
                            float(t.get("min_dist_m") or 0.0))

                chosen_clear = min(wall, key=_score)
                selection_stage = "wall_pinch_away_from_cheese"
            elif deep or seam_clear:
                # No radial frame gives a seam pinch.  Turn the jaw about the tool
                # axis and ask again: same measured test, different standing place.
                for row in list(seam_clear.values()):
                    frames = _frame_options(row, bowl)
                    if not frames:
                        continue
                    for label, frame_rot in frames:
                        err = parallel_jaw_error(frame_rot, rot)["grasp_rad"]
                        for deg in SEAM_YAW_DEG:
                            for z_up in SEAM_HEIGHT_M:
                                trial = _clearance_target(
                                    env, row, bowl, prefer_rot=frame_rot, allow_lift=False,
                                    z_up=z_up, yaw_rad=float(np.deg2rad(deg)))
                                if trial is None or not trial["ok"]:
                                    continue
                                live_err[id(trial)] = float(err)
                                if trial.get("pinch_ok"):
                                    wall.append(trial)
                                    checked.append({**_candidate_record(row, trial),
                                                    "stage": "seam_yaw_scan", "frame": label,
                                                    "yaw_deg": deg,
                                                    "from_live_wrist_rad": round(float(err), 6)})
                if wall:
                    span_mid = 0.5 * (PINCH_SPAN_BAND_M[0] + PINCH_SPAN_BAND_M[1])
                    cheese_xy = np.asarray(cheese)[:2]

                    def _score2(t: dict):
                        span = float((t.get("pinch") or {}).get("span_m") or 0.0)
                        return (abs(span - span_mid),
                                abs(float(t.get("yaw_rad") or 0.0)),
                                -float(np.linalg.norm(np.asarray(t["rim"]["pos"])[:2] - cheese_xy)),
                                -float(t.get("min_dist_m") or 0.0))

                    chosen_clear = min(wall, key=_score2)
                    selection_stage = "seam_pinch_yaw_scan"
                elif deep:
                    cheese_xy = np.asarray(cheese)[:2]
                    chosen_clear = max(deep, key=lambda t: (
                        float(np.linalg.norm(np.asarray(t["rim"]["pos"])[:2] - cheese_xy)),
                        -float(live_err.get(id(t), 0.0)),
                        float(t.get("min_dist_m") or 0.0)))
                    selection_stage = "nominal_height_away_from_cheese"
            else:
                # Stage 2: the old behaviour, one measured cheese-only lift per rim.
                for row in _two_rim_candidates(ring, bowl, cheese):
                    trial = _clearance_target(env, row, bowl, prefer_rot=rot)
                    if trial is None:
                        continue
                    checked.append({**_candidate_record(row, trial), "stage": "lifted"})
                    if trial["ok"] and chosen_clear is None:
                        chosen_clear = trial
                selection_stage = "lifted_two_rims"
        if chosen_clear is None:
            return {"available": False, "reason": "open_hand_not_clear",
                    "candidates": checked, "class": "A",
                    "planned_pad_half_gap_m": PLANNED_PAD_HALF_GAP_M}
        chosen = chosen_clear["rim"]
        target = chosen_clear["target_pos"]
        target_rot = chosen_clear["target_rot"]
        confirmed_half = abs(float(pads[0]["center_site"][0]) - float(pads[1]["center_site"][0])) / 2.0
        nearest = float(chosen_clear.get("min_dist_m") or 0.0)
        aperture_tol = APERTURE_BAND_M
        return {
            "available": True,
            "scheme": "pad_sweep_clearance_v1",
            "target_pos": target,
            "target_rot": target_rot,
            "chosen_rim": chosen["name"],
            "chosen_body": chosen["body"],
            "chosen_pos": chosen["pos"].copy(),
            "thin_half_m": float(chosen["thin_half_m"]),
            "alignment_before_yaw": None,
            "target_rot_choice": chosen_clear.get("target_rot_choice"),
            "prefer_rot_source": "live grip-site rotation at plan time",
            "candidates": checked,
            "g25_selected": chosen["name"].endswith("_g25"),
            "pad_center_site_z": -0.0036,
            "finger_half_gap_m": LOADED_HALF_GAP_M,
            "planned_pad_half_gap_m": PLANNED_PAD_HALF_GAP_M,
            "confirmed_pad_half_gap_m": float(confirmed_half),
            "min_clearance_m": nearest,
            "aperture_tol_m": float(aperture_tol),
            "tcp_z_up_m": chosen_clear.get("z_up_m", LOADED_Z_UP_M),
            "clearance_lift_m": chosen_clear.get("lift_m"),
            "cheese_penetration_m": chosen_clear.get("cheese_penetration_m"),
            "selection": selection_stage or "full_hand_clearance_two_rims",
            "selection_basis": (
                "open-hand clearance first, then where the closed pads would land: "
                "two different rim plates with a 5-12 mm face between them and the "
                "lower pad at least 2.5 mm below the plate's top edge; a measured "
                "cheese-only lift is the fallback"),
            "pinch_predicted_ok": bool(chosen_clear.get("pinch_ok")),
            "pinch_fallback": bool(selection_stage == "nominal_height_away_from_cheese"),
            "pinch": chosen_clear.get("pinch"),
            "jaw_yaw_rad": chosen_clear.get("yaw_rad"),
            "nominal_height_rims_clear": [t["rim"]["name"] for t in deep],
            "hand_shape": "measured_finger_qpos",
            "tolerances": {
                "jaw_m": TOL_JAW_M,
                "tangent_m": TOL_TANGENT_M,
                "vertical_m": TOL_VERTICAL_M,
                "thin_cosine_min": THIN_COS_MIN,
                "bowl_push_max_m": BOWL_PUSH_MAX_M,
                "align_steps": ALIGN_STEPS,
                "descend_steps": DESCEND_STEPS,
                "close_steps": CLOSE_STEPS,
                "stall_window": STALL_WINDOW,
                "stall_eps_m": STALL_EPS_M,
                "finger_half_gap_m": LOADED_HALF_GAP_M,
                "tcp_z_up_m": LOADED_Z_UP_M,
                "aperture_tol_m": float(aperture_tol),
                "aperture_center_m": PLANNED_PAD_HALF_GAP_M,
                "source": "nominal 14 mm plus the 1 mm band, checked as a jaw-slide envelope",
            },
            "tcp_at_plan": tcp.copy(),
            "pads": [
                {"name": row["name"], "body": row["body"], "pos": row["pos"].copy(),
                 "half_site_m": row["half_site_m"], "corners": row["corners"]}
                for row in pads
            ],
            "rim_corners": chosen["corners"],
        }
    ranked = []
    for row in ring:
        thin = row["thin_axis"]
        thin_xy = np.array([thin[0], thin[1], 0.0])
        norm = float(np.linalg.norm(thin_xy))
        if norm < 1e-6:
            continue
        thin_xy = thin_xy / norm
        cosine = abs(float(np.dot(jaw_xy, thin_xy)))
        ranked.append((cosine, row, thin_xy))
    if not ranked:
        return {"available": False, "reason": "no_radial_rim_box"}
    ranked.sort(key=lambda item: item[0], reverse=True)
    cosine, chosen, thin_xy = ranked[0]
    sign = 1.0 if float(np.dot(jaw_xy, thin_xy)) >= 0.0 else -1.0
    x_axis = sign * thin_xy
    z_axis = np.array([0.0, 0.0, -1.0])
    if float(np.dot(rot[:, 2], z_axis)) < 0.0:
        z_axis = -z_axis
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / max(float(np.linalg.norm(y_axis)), 1e-9)
    x_axis = np.cross(y_axis, z_axis)
    target_rot = np.column_stack([x_axis, y_axis, z_axis])
    pad_offset = target_rot @ np.array([0.0, 0.0, pad_z])
    target = chosen["pos"].copy()
    target[2] = float(chosen["pos"][2] - pad_offset[2])
    # g25 is not selected by name.  It is used only if it wins this cosine.
    return {
        "available": True,
        "scheme": SCHEME,
        "target_pos": target,
        "target_rot": target_rot,
        "chosen_rim": chosen["name"],
        "chosen_body": chosen["body"],
        "chosen_pos": chosen["pos"].copy(),
        "thin_half_m": float(chosen["thin_half_m"]),
        "alignment_before_yaw": round(float(cosine), 6),
        "target_rot_choice": {
            "preferred_available": True,
            "chosen": "jaw_sign_matches_current",
            "error": parallel_jaw_error(target_rot, rot),
        },
        "candidates": [
            {"name": row["name"], "cosine": round(float(score), 6),
             "pos": _r(row["pos"])}
            for score, row, _ in ranked[:6]
        ],
        "g25_selected": chosen["name"].endswith("_g25"),
        "pad_center_site_z": round(pad_z, 6),
        "tolerances": {
            "jaw_m": TOL_JAW_M,
            "tangent_m": TOL_TANGENT_M,
            "vertical_m": TOL_VERTICAL_M,
            "thin_cosine_min": THIN_COS_MIN,
            "bowl_push_max_m": BOWL_PUSH_MAX_M,
            "align_steps": ALIGN_STEPS,
            "descend_steps": DESCEND_STEPS,
            "close_steps": CLOSE_STEPS,
            "stall_window": STALL_WINDOW,
            "stall_eps_m": STALL_EPS_M,
            "source": "runs_lilo/r181/geometry_read.json",
        },
        "tcp_at_plan": tcp.copy(),
        "pads": [
            {"name": row["name"], "body": row["body"], "pos": row["pos"].copy(),
             "half_site_m": row["half_site_m"], "corners": row["corners"]}
            for row in pads
        ],
        "rim_corners": chosen["corners"],
    }


def _axis_errors(env, target_pos, target_rot) -> dict:
    tcp, rot = _site(env)
    delta = tcp - np.asarray(target_pos, dtype=np.float64).reshape(3)
    jaw = np.asarray(target_rot, dtype=np.float64).reshape(3, 3)[:, 0]
    tangent = np.asarray(target_rot, dtype=np.float64).reshape(3, 3)[:, 1]
    vertical = np.array([0.0, 0.0, 1.0])
    errors = {
        "jaw_m": abs(float(np.dot(delta, jaw))),
        "tangent_m": abs(float(np.dot(delta, tangent))),
        "vertical_m": abs(float(delta[2])),
        "tcp": tcp.copy(),
        "site_x_dot_target_x": float(np.dot(rot[:, 0], jaw)),
    }
    # The same quotiented grasp orientation the pad-sweep test uses.  The
    # signed dot stays in the evidence so a reader can see both numbers.
    errors["parallel_jaw"] = parallel_jaw_error(target_rot, rot)
    errors["within"] = bool(
        errors["jaw_m"] <= TOL_JAW_M
        and errors["tangent_m"] <= TOL_TANGENT_M
        and errors["vertical_m"] <= TOL_VERTICAL_M
        and errors["parallel_jaw"]["grasp_rad"] <= THIN_ROT_MAX_RAD)
    return errors


def _snapshot(env, phase: str, extra: dict | None = None) -> dict:
    tcp, _ = _site(env)
    contacts = _pair_contacts(env)
    out = {
        "phase": phase,
        "tcp": _r(tcp),
        "controller_goal": _controller_goal(env),
        "finger_qpos": _finger_qpos(env),
        "gripper_opening_m": gripper_opening(env),
        "sim_action_count": int(getattr(env, "sim_action_count", -1)),
        "contacts": contacts,
        "pad_bowl_contacts": [row for row in contacts if row["pad_geom"]],
        "official_finger_contacts": [row for row in contacts if row["official_finger_body"]],
    }
    if extra:
        out.update(extra)
    return out


def _classify(arrived: bool, closed: bool, pad_contact: bool, official: bool,
              raw_pad: int, sweep_ok: bool) -> str:
    if raw_pad > 0 and not official:
        return "D"
    if not arrived:
        return "A" if not sweep_ok else "B"
    if not closed:
        return "A"
    if not pad_contact:
        return "C"
    return "ok"


def _pad_aperture(env) -> dict:
    pads = _pads(env)
    if len(pads) != 2:
        return {"available": False, "pad_half_gap_m": None, "pad_center_distance_m": None,
                "pad_world_pos": []}
    half = abs(float(pads[0]["center_site"][0]) - float(pads[1]["center_site"][0])) / 2.0
    distance = float(np.linalg.norm(pads[0]["pos"] - pads[1]["pos"]))
    return {
        "available": True,
        "pad_half_gap_m": round(half, 6),
        "pad_center_distance_m": round(distance, 6),
        "pad_world_pos": [_r(pads[0]["pos"]), _r(pads[1]["pos"])],
        "definition": "pad_half_gap_m is half the grip-site-X pad separation; "
                      "pad_center_distance_m is the world distance; neither is |q1|+|q2|",
    }


def _aperture_row(env, index: int, action, step, installed: dict) -> dict:
    state = gripper_state(env)
    aperture = _pad_aperture(env)
    half = aperture.get("pad_half_gap_m")
    error = None if half is None else round(float(half) - PLANNED_PAD_HALF_GAP_M, 6)
    pos_now, _ = env.tcp_pose()
    return {
        "i": index,
        "phase": "aperture",
        "action": [float(v) for v in action],
        "tcp": [float(v) for v in np.asarray(pos_now).reshape(3)],
        "sim_action_count": step.get("sim_action_count"),
        "gripper_input": float(action[6]),
        "aperture_target": {
            "pad_half_gap_m": PLANNED_PAD_HALF_GAP_M,
            "internal_action": installed.get("internal_action"),
            "actuator_ctrl_m": installed.get("actuator_ctrl_m"),
        },
        "error_m": error,
        "gripper_state": state,
        "pad_aperture": aperture,
        "robot_object_contacts": _robot_contacts(env),
        "planned_pad_half_gap_m": PLANNED_PAD_HALF_GAP_M,
        "controller_owner": "geometric_skill",
    }


def _internal_held(state: dict, installed: dict) -> bool:
    current = state.get("internal_action")
    target = installed.get("internal_action")
    if not isinstance(current, list) or not isinstance(target, list):
        return False
    if len(current) != len(target):
        return False
    return all(abs(float(a) - float(b)) <= 1e-6 for a, b in zip(current, target))


def _establish_aperture(env) -> dict:
    """Set the absolute 14 mm actuator target and wait until the measured gap holds.

    The arm action stays zero. Gripper input stays zero after the target is
    installed, so format_action does not take another sign step. Live qpos is
    not written. Confirmation requires HOLD_CYCLES consecutive samples inside
    the 1 mm band with qpos tracking ctrl. Passing through the band is not enough.
    """
    installed = install_absolute_pad_half_gap(env, PLANNED_PAD_HALF_GAP_M)
    trace = []
    confirmed = False
    reason = None
    hold = 0
    window: list[float] = []
    if not installed.get("installed"):
        reason = installed.get("reason") or "aperture_target_unreachable"
    else:
        _tag_phase(env, "aperture")
        for index in range(SETTLE_MAX_STEPS):
            action = np.zeros(7, dtype=np.float64)
            step = env.step(action)
            row = _aperture_row(env, index, action, step, installed)
            trace.append(row)
            state = row["gripper_state"]
            half = (row["pad_aperture"] or {}).get("pad_half_gap_m")
            if not state.get("available") or half is None:
                reason = "aperture_unreadable"
                break
            if not _internal_held(state, installed):
                reason = "aperture_target_overwritten"
                break
            error = float(half) - PLANNED_PAD_HALF_GAP_M
            window.append(float(half))
            if len(window) > STALL_WINDOW:
                window.pop(0)
            if (len(window) == STALL_WINDOW
                    and abs(window[-1] - window[0]) < STALL_SPAN_M
                    and abs(error) > APERTURE_BAND_M):
                reason = "aperture_stall"
                break
            if abs(error) <= APERTURE_BAND_M and state.get("qpos_tracks_ctrl"):
                hold += 1
                if hold >= HOLD_CYCLES:
                    confirmed = True
                    reason = None
                    break
            else:
                hold = 0
        else:
            reason = "aperture_timeout"
    final_state = gripper_state(env)
    final_aperture = _pad_aperture(env)
    return {
        "confirmed": bool(confirmed),
        "reason": reason,
        "planned_pad_half_gap_m": PLANNED_PAD_HALF_GAP_M,
        "measured_pad_half_gap_m": final_aperture.get("pad_half_gap_m"),
        "error_m": None if final_aperture.get("pad_half_gap_m") is None else round(
            float(final_aperture["pad_half_gap_m"]) - PLANNED_PAD_HALF_GAP_M, 6),
        "band_m": APERTURE_BAND_M,
        "hold_cycles_required": HOLD_CYCLES,
        "hold_cycles": hold,
        "settle_max_steps": SETTLE_MAX_STEPS,
        "steps": len(trace),
        "installed": installed,
        "trace": trace,
        "gripper_state": final_state,
        "pad_aperture": final_aperture,
        "controller_owner": "geometric_skill",
    }


def _yaw_tilt(quat_wxyz) -> dict:
    """Yaw about the table normal and total tilt of a body quaternion."""
    w, x, y, z = (float(v) for v in quat_wxyz)
    norm = (w * w + x * x + y * y + z * z) ** 0.5
    if norm < 1e-9:
        return {"yaw_rad": None, "tilt_rad": None}
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    yaw = float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
    tilt = float(2.0 * np.arccos(min(1.0, abs(w))))
    return {"yaw_rad": round(yaw, 6), "tilt_rad": round(tilt, 6)}


def _relative_rotation(q0_wxyz, q1_wxyz) -> dict:
    """Rotation that takes q0 to q1: angle, axis and its yaw/tilt split.

    ``2*arccos(|w|)`` is the *absolute* angle of a single quaternion from
    identity.  It is not a change, and comparing it with a change bound makes
    every body whose rest frame is not identity-aligned look rotated from the
    first step: init1's bowl rests at w=0.7437, i.e. 1.4645 rad from identity,
    which is 23x the 0.0637 rad bound.  The change is the angle of
    ``q1 * q0^-1``.
    """
    if q0_wxyz is None or q1_wxyz is None:
        return {"available": False}
    a = np.asarray(q0_wxyz, dtype=np.float64).reshape(4)
    b = np.asarray(q1_wxyz, dtype=np.float64).reshape(4)
    if np.linalg.norm(a) < 1e-9 or np.linalg.norm(b) < 1e-9:
        return {"available": False}
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    w0, x0, y0, z0 = (float(v) for v in a)
    w1, x1, y1, z1 = (float(v) for v in b)
    # q_rel = q1 * conj(q0)
    w = w1 * w0 + x1 * x0 + y1 * y0 + z1 * z0
    x = -w1 * x0 + x1 * w0 - y1 * z0 + z1 * y0
    y = -w1 * y0 + x1 * z0 + y1 * w0 - z1 * x0
    z = -w1 * z0 - x1 * y0 + y1 * x0 + z1 * w0
    if w < 0.0:
        w, x, y, z = -w, -x, -y, -z
    angle = float(2.0 * np.arccos(max(-1.0, min(1.0, w))))
    vec = np.array([x, y, z], dtype=np.float64)
    n = float(np.linalg.norm(vec))
    axis = None if n < 1e-9 else [round(float(v), 6) for v in (vec / n)]
    return {
        "available": True,
        "angle_rad": round(angle, 6),
        "axis": axis,
        "yaw_rad": round(float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))), 6),
        "tilt_rad": round(float(2.0 * np.arccos(min(1.0, abs(w)))), 6),
    }


def _bowl_change(before: dict | None, after: dict | None) -> dict:
    """Translation, yaw and tilt of the bowl between two readings."""
    if not before or not after or before.get("pos") is None or after.get("pos") is None:
        return {"available": False}
    p0 = np.asarray(before["pos"], dtype=np.float64).reshape(3)
    p1 = np.asarray(after["pos"], dtype=np.float64).reshape(3)
    y0 = _yaw_tilt(before.get("quat_wxyz") or [1, 0, 0, 0])
    y1 = _yaw_tilt(after.get("quat_wxyz") or [1, 0, 0, 0])
    yaw_delta = None
    if y0["yaw_rad"] is not None and y1["yaw_rad"] is not None:
        yaw_delta = round(float((y1["yaw_rad"] - y0["yaw_rad"] + np.pi) % (2.0 * np.pi) - np.pi), 6)
    rel = _relative_rotation(before.get("quat_wxyz"), after.get("quat_wxyz"))
    return {
        "available": True,
        "xy_shift_m": round(float(np.linalg.norm((p1 - p0)[:2])), 6),
        "z_shift_m": round(float(p1[2] - p0[2]), 6),
        "from": [round(float(v), 6) for v in p0],
        "to": [round(float(v), 6) for v in p1],
        "yaw_from_rad": y0["yaw_rad"],
        "yaw_to_rad": y1["yaw_rad"],
        "yaw_delta_rad": yaw_delta,
        "tilt_from_rad": y0["tilt_rad"],
        "tilt_to_rad": y1["tilt_rad"],
        # absolute tilt of each reading; kept for continuity, never compared
        # with the change bound (see _relative_rotation).
        "tilt_abs_from_rad": y0["tilt_rad"],
        "tilt_abs_to_rad": y1["tilt_rad"],
        "rel_rot_rad": rel.get("angle_rad"),
        "rel_rot_axis": rel.get("axis"),
        "rel_yaw_rad": rel.get("yaw_rad"),
        "rel_tilt_rad": rel.get("tilt_rad"),
    }


def classify_drift(*, bowl: dict, rim_shift_m: float | None, rim_radius_m: float | None,
                   first_official_contact: int | None, drift_step: int | None) -> dict:
    """Name what moved, using the same 3 mm bound the guard already uses.

    A rotation moves a rim point of radius r by r * angle, so the angle that
    moves the rim by BOWL_PUSH_MAX_M is the rotation analogue of the existing
    translation bound.  Nothing here widens either bound.
    """
    if not bowl.get("available"):
        return {"class": "unavailable", "why": "bowl_pose_unavailable"}
    xy = float(bowl["xy_shift_m"])
    yaw = bowl.get("yaw_delta_rad")
    tilt_abs = bowl.get("tilt_to_rad")
    # The change, not the absolute quaternion angle.  init1's bowl rests at
    # 1.4645 rad from identity, so comparing tilt_to_rad with the change bound
    # classified a 0.005 deg wobble as a 1.46 rad rotation.
    rel = bowl.get("rel_rot_rad")
    rel_axis = bowl.get("rel_rot_axis")
    rot_bound = None
    if rim_radius_m and rim_radius_m > 1e-6:
        rot_bound = round(float(BOWL_PUSH_MAX_M / rim_radius_m), 6)
    rotation_seen = bool(yaw is not None and rot_bound is not None and abs(yaw) > rot_bound)
    if rel is not None and rot_bound is not None and rel > rot_bound:
        rotation_seen = True
    contact_before = bool(first_official_contact is not None and drift_step is not None
                          and int(first_official_contact) <= int(drift_step))
    if xy > BOWL_PUSH_MAX_M and not rotation_seen:
        cls = "bowl_translated_by_contact"
    elif rotation_seen:
        cls = "bowl_rotated_by_contact" if contact_before else "bowl_rotated_without_measured_contact"
    elif rim_shift_m is not None and rim_shift_m > BOWL_PUSH_MAX_M:
        cls = "rim_reference_moved_bowl_static"
    else:
        cls = "no_measured_motion"
    return {
        "class": cls,
        "bowl_xy_shift_m": xy,
        "bowl_yaw_delta_rad": yaw,
        "bowl_tilt_rad": tilt_abs,
        "bowl_tilt_abs_rad": tilt_abs,
        "bowl_rel_rot_rad": rel,
        "bowl_rel_rot_axis": rel_axis,
        "bowl_rel_tilt_rad": bowl.get("rel_tilt_rad"),
        "rim_shift_m": None if rim_shift_m is None else round(float(rim_shift_m), 6),
        "rim_radius_m": None if rim_radius_m is None else round(float(rim_radius_m), 6),
        "rotation_bound_rad": rot_bound,
        "translation_bound_m": BOWL_PUSH_MAX_M,
        "first_official_finger_contact_step": first_official_contact,
        "drift_step": drift_step,
        "contact_preceded_drift": contact_before,
        "bounds_unchanged": True,
    }


def _tag_phase(env, phase: str) -> None:
    ctx = getattr(env, "step_context", None)
    if isinstance(ctx, dict):
        ctx["phase"] = phase
        ctx["controller_owner"] = "geometric_skill"


def _widen_aperture_for_entry(env, guard: dict) -> dict:
    """Hold the top of the frozen 14 +/- 1 mm band while the open pads come down.

    See ``DESCEND_ENTRY_HALF_GAP_M``: the measured interference was lateral and
    only 0.16 mm deep, so 0.4 mm more half-gap clears it inside the band the
    mechanism already authorises.  Nothing about the pinch changes: the pads
    still close after the descent and meet the plates at the same half-gaps.
    """
    installed = install_absolute_pad_half_gap(env, DESCEND_ENTRY_HALF_GAP_M)
    if installed.get("installed"):
        guard["installed"] = installed
    step = env.step(np.zeros(7))
    half = (_pad_aperture(env) or {}).get("pad_half_gap_m")
    return {
        "target_half_gap_m": DESCEND_ENTRY_HALF_GAP_M,
        "nominal_half_gap_m": PLANNED_PAD_HALF_GAP_M,
        "band_m": APERTURE_BAND_M,
        "installed": bool(installed.get("installed")),
        "reason": installed.get("reason"),
        "measured_half_gap_m": None if half is None else round(float(half), 6),
        "inside_nominal_band": None if half is None else bool(in_nominal_band(float(half))),
        "widening_per_side_m": round(DESCEND_ENTRY_HALF_GAP_M - PLANNED_PAD_HALF_GAP_M, 6),
        "sim_action_count": step.get("sim_action_count"),
        "controller_owner": "geometric_skill",
    }


def _descend_goals(z_now: float, z_target: float, *,
                   coarse_gap_m: float = DESCEND_COARSE_GAP_M,
                   micro_step_m: float = DESCEND_MICRO_STEP_M) -> list[float]:
    """Z goals for the open-pad entry: one coarse gate, then <=1 mm steps.

    Pure function so the offline test can check the shape without an env.
    The last goal is always the frozen target itself.
    """
    z_target = float(z_target)
    z_gate = z_target + float(coarse_gap_m)
    goals: list[float] = []
    if float(z_now) > z_gate + 1e-4:
        goals.append(z_gate)
    z = min(float(z_now), z_gate)
    while z - float(micro_step_m) > z_target + 1e-6:
        z -= float(micro_step_m)
        goals.append(z)
    goals.append(z_target)
    return goals


def _descend_to_target(env, target, rot, *, record, abort_if_drift, gripper_fn,
                       descend_steps: int,
                       contact_probe=None) -> dict:
    """Two-segment open-pad descent that stops on the first finger-bowl contact.

    ``abort_if_drift`` keeps its existing job (bowl pushed/rotated).  The new
    stop is the contact itself, checked on the step it appears, so the pads
    never get to push a rim plate through 3 mm of travel before anyone notices.
    A contact stop is a refusal, never a grasp: the caller's ``arrived`` stays
    False and the close is not attempted.

    Arrival is still the frozen ``TOL_VERTICAL_M`` band.  C_6to1to7_r194_init1
    showed why a per-goal 0.5 mm tolerance cannot be the test: this arm holds a
    ~0.4-0.5 mm steady-state lag against its own goal, so a 0.5 mm demand never
    becomes true and the stall detector ends the descent half a millimetre above
    the 6 mm gate, which is *above* the pose the plan verified.  The micro goals
    are therefore nudges: they are issued in order, a segment that does not
    converge is not an error by itself, and only the frozen band decides arrival.
    """
    probe = contact_probe or _finger_bowl_contact
    target = np.asarray(target, dtype=np.float64).reshape(3)
    tcp0 = np.asarray(env.tcp_pose()[0], dtype=np.float64).reshape(3)
    goals = _descend_goals(float(tcp0[2]), float(target[2]))
    contact: dict = {}
    segments: list[dict] = []
    steps = 0
    reason = None
    idle = 0
    for index, goal_z in enumerate(goals):
        label = "descend" if index == 0 else "descend_micro"

        def _abort(row, _label=label):
            why = abort_if_drift(row)
            if why:
                return why
            hit = probe(env)
            if hit:
                contact.update(hit)
                contact.setdefault("phase", _label)
                return "descend_finger_bowl_contact"
            return None

        before = np.asarray(env.tcp_pose()[0], dtype=np.float64).reshape(3)
        goal = np.array([target[0], target[1], goal_z], dtype=np.float64)
        seg = servo_toward(
            env, goal, rot, gripper=0.0,
            max_steps=int(descend_steps) if index == 0 else DESCEND_MICRO_STEPS,
            pos_tol_m=TOL_VERTICAL_M if index == 0 else DESCEND_MICRO_TOL_M,
            rot_tol_rad=ALIGN_ROT_TOL_RAD,
            stall_window=STALL_WINDOW, stall_eps_m=STALL_EPS_M,
            log=record(label), abort_fn=_abort, gripper_fn=gripper_fn)
        after = np.asarray(env.tcp_pose()[0], dtype=np.float64).reshape(3)
        steps += int(seg.get("steps") or 0)
        moved = float(before[2] - after[2])
        segments.append({"phase": label, "goal_z": round(float(goal_z), 6),
                         "reason": seg.get("reason"), "steps": seg.get("steps"),
                         "moved_down_m": round(moved, 6)})
        reason = seg.get("reason")
        if reason in ("descend_finger_bowl_contact", "bowl_pushed", "target_geom_drift",
                      "aperture_drift", "aperture_unreadable",
                      "aperture_target_overwritten", "bowl_translated_by_contact",
                      "bowl_rotated_by_contact", "bowl_rotated_without_measured_contact",
                      "rim_reference_moved_bowl_static"):
            break
        if reason != "reached" and moved < 0.0002:
            idle += 1
            if idle >= 2:
                break
        else:
            idle = 0
    final = np.asarray(env.tcp_pose()[0], dtype=np.float64).reshape(3)
    vertical = float(final[2] - target[2])
    in_band = abs(vertical) <= TOL_VERTICAL_M
    # How much the straight entry actually descended.  This is the declared
    # trigger for the detour: if the column itself works, the entry arrives and
    # none of this runs; if it descended almost nothing while commanding a full
    # goal (r196/init2: 0.05 mm in 8 steps of -0.394), the column is the problem
    # and a different TCP route is the only thing left to try.
    entry_descent_m = float(tcp0[2] - final[2])
    detour = None
    if (reason not in ("descend_finger_bowl_contact", "bowl_pushed", "target_geom_drift",
                       "aperture_drift", "aperture_unreadable",
                       "aperture_target_overwritten", "bowl_translated_by_contact",
                       "bowl_rotated_by_contact", "bowl_rotated_without_measured_contact",
                       "rim_reference_moved_bowl_static")
            and not in_band and not contact):
        detour = _descend_detour(
            env, target, rot, probe=probe, abort_if_drift=abort_if_drift,
            gripper_fn=gripper_fn, record=record,
            max_steps=max(int(DESCEND_STEPS) - int(steps), 1),
            entry_descent_m=float(entry_descent_m))
        steps += int(detour.get("steps") or 0)
        if detour.get("contact"):
            contact = detour["contact"]
            reason = "descend_finger_bowl_contact"
        elif detour.get("aborted"):
            reason = detour["aborted"]
        final = np.asarray(env.tcp_pose()[0], dtype=np.float64).reshape(3)
        vertical = float(final[2] - target[2])
        in_band = abs(vertical) <= TOL_VERTICAL_M
    if reason not in ("descend_finger_bowl_contact", "bowl_pushed", "target_geom_drift",
                      "aperture_drift", "aperture_unreadable",
                      "aperture_target_overwritten", "bowl_translated_by_contact",
                      "bowl_rotated_by_contact", "bowl_rotated_without_measured_contact",
                      "rim_reference_moved_bowl_static") and in_band:
        reason = "reached"
    return {
        "ok": reason == "reached",
        "reason": reason,
        "steps": steps,
        "segments": segments,
        "contact": contact or None,
        "final_tcp": _r(final),
        "final_tcp_residual_m": round(float(np.linalg.norm(final - target)), 6),
        "vertical_error_m": round(vertical, 6),
        "arrival_band_m": TOL_VERTICAL_M,
        "in_arrival_band": bool(in_band),
        "scheme": "coarse_then_micro",
        "coarse_gap_m": DESCEND_COARSE_GAP_M,
        "micro_step_m": DESCEND_MICRO_STEP_M,
        "detour": detour,
    }


def _descend_detour(env, target, rot, *, probe, abort_if_drift, gripper_fn,
                    record, max_steps: int, entry_descent_m: float) -> dict:
    """Bounded route change for an entry whose straight column does not move.

    Why a route change and not a joint-space one
    --------------------------------------------
    This env exposes a 6-D pose delta plus one gripper command.  There is no
    joint command, so *any* planned joint path can only be executed as its FK
    image through the same OSC.  C_6to1to7_r196_init2 is the measurement that
    says so: the straight entry held its 20 mm goal (``action_z = -0.394``,
    ``controller_goal`` 19.7 mm below the TCP) and the TCP moved 0.05 mm, while
    the same phase's ``align`` achieved 0.0107 rad/step - the arm tracks
    sideways and in rotation and does not descend at that column.  Re-planning
    IK nodes on the *same vertical line* therefore commands the same TCP
    positions again; that is not a new attempt, it is the same one.

    What this does instead: it moves the TCP *off* that column, descends
    beside it, and comes back under the rim plane.  Every leg is a TCP target
    through the same controller, with the same 20 mm lookahead, the same open
    pads, the same arrival band, the same drift monitors and the same per-step
    finger-bowl contact probe.  Legs, order, step caps and the trigger are
    fixed before the run and reported per leg, so "the detour ran and changed
    the motion" is a measurement, not a claim.

    Declared trigger (caller-side, see ``_descend_to_target``): the linear
    entry ended without contact and without arrival, and it descended less
    than ``DETOUR_TRIGGER_DESCENT_M`` in total.  One attempt per stage.
    """
    target = np.asarray(target, dtype=np.float64).reshape(3)
    rot = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    out: dict = {"ok": False, "steps": 0, "reason": None, "contact": None,
                 "aborted": None, "scheme": "detour_lift_shift_descend_return",
                 "trigger": {"entry_descent_m": round(float(entry_descent_m), 6),
                             "limit_m": float(DETOUR_TRIGGER_DESCENT_M)},
                 "legs": []}
    if float(entry_descent_m) > float(DETOUR_TRIGGER_DESCENT_M):
        out["reason"] = "trigger_not_met"
        return out

    tcp0 = np.asarray(env.tcp_pose()[0], np.float64).reshape(3)
    # Shift away from whatever stands next to the bowl, in the xy plane.  This
    # is read from the scene on the step, not tuned per init.
    shift_dir = _detour_shift_direction(env, target)
    out["shift_direction"] = [round(float(v), 4) for v in shift_dir]
    out["shift_m"] = float(DETOUR_SHIFT_M)
    out["start_tcp"] = _r(tcp0)

    def leg(name, goal, *, step_m: float, cap: int) -> dict:
        remaining = int(max_steps) - int(out["steps"])
        if remaining <= 0:
            return {"leg": name, "reason": "detour_step_budget", "steps": 0}
        goal = np.asarray(goal, dtype=np.float64).reshape(3)
        run = servo_toward(
            env, goal, rot, gripper=0.0, max_steps=min(int(cap), remaining),
            pos_tol_m=float(step_m) * 0.5, rot_tol_rad=ALIGN_ROT_TOL_RAD,
            stall_window=STALL_WINDOW, stall_eps_m=STALL_EPS_M,
            log=record(f"detour_{name}"), abort_fn=_guard,
            # keep the entry's aperture guard active: the pads must not drift
            # out of the frozen band while the detour moves the TCP
            gripper_fn=gripper_fn)
        out["steps"] += int(run.get("steps") or 0)
        now = np.asarray(env.tcp_pose()[0], np.float64).reshape(3)
        row = {"leg": name, "goal": _r(goal), "reached_tcp": _r(now),
               "reason": run.get("reason"), "steps": run.get("steps"),
               "residual_m": round(float(np.linalg.norm(now - goal)), 6)}
        out["legs"].append(row)
        return row

    def _guard(row):
        why = abort_if_drift(row)
        if why:
            out["aborted"] = why
            return why
        hit = probe(env)
        if hit:
            out["contact"] = {**hit, "phase": "detour"}
            return "descend_finger_bowl_contact"
        return None

    current = tcp0
    # 1) lift clear of whatever the entry was resting on
    lifted = current + np.array([0.0, 0.0, float(DETOUR_LIFT_M)])
    leg("lift", lifted, step_m=0.004, cap=8)
    if out["aborted"] or out["contact"]:
        out["reason"] = out["aborted"] or "descend_finger_bowl_contact"
        return out
    # 2) shift sideways off the column
    current = np.asarray(env.tcp_pose()[0], np.float64).reshape(3)
    shifted = current + shift_dir * float(DETOUR_SHIFT_M)
    leg("shift", shifted, step_m=0.005, cap=8)
    if out["aborted"] or out["contact"]:
        out["reason"] = out["aborted"] or "descend_finger_bowl_contact"
        return out
    # 3) descend beside the column, to just above the rim plane
    current = np.asarray(env.tcp_pose()[0], np.float64).reshape(3)
    beside = np.array([current[0], current[1],
                       float(target[2]) + float(DETOUR_APPROACH_GAP_M)])
    leg("descend", beside, step_m=0.005, cap=60)
    if out["aborted"] or out["contact"]:
        out["reason"] = out["aborted"] or "descend_finger_bowl_contact"
        return out
    # 4) come back under the rim plane
    current = np.asarray(env.tcp_pose()[0], np.float64).reshape(3)
    back = np.array([float(target[0]), float(target[1]), float(current[2])])
    leg("return", back, step_m=0.004, cap=12)
    if out["aborted"] or out["contact"]:
        out["reason"] = out["aborted"] or "descend_finger_bowl_contact"
        return out
    # 5) last millimetres onto the grasp pose
    leg("final", target, step_m=0.002, cap=10)
    if out["aborted"] or out["contact"]:
        out["reason"] = out["aborted"] or "descend_finger_bowl_contact"
        return out
    now = np.asarray(env.tcp_pose()[0], np.float64).reshape(3)
    out["final_tcp"] = _r(now)
    out["final_gap_m"] = round(float(np.linalg.norm(now - target)), 6)
    out["ok"] = bool(abs(float(now[2] - target[2])) <= TOL_VERTICAL_M)
    out["reason"] = "detour_complete"
    return out


def _detour_shift_direction(env, target) -> np.ndarray:
    """Unit xy direction whose shifted column has the most room around it.

    Eight compass directions at the declared step length; the score is the
    smallest xy distance from the shifted point to any object standing on the
    table (the table itself and the fixed mounts are the support, not
    obstacles).  Deterministic: ties break on the fixed angle order.  This is
    read from the scene on the step, so no init gets a hand-picked direction.
    """
    target = np.asarray(target, dtype=np.float64).reshape(3)
    model, data = env.model, env.data
    raw = getattr(model, "_model", model)
    obstacles: list[np.ndarray] = []
    for index in range(int(raw.nbody)):
        name = raw.body(index).name or ""
        if (not name or name.startswith(("robot0", "gripper0", "fixed_mount"))
                or name in ("world", "table")):
            continue
        pos = np.asarray(data.xpos[index], dtype=np.float64)
        if float(pos[2]) < 0.87 or float(pos[2]) > 1.05:
            continue
        obstacles.append(pos[:2])
    angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    best = None
    for angle in angles:
        direction = np.array([float(np.cos(angle)), float(np.sin(angle)), 0.0])
        point = target[:2] + float(DETOUR_SHIFT_M) * direction[:2]
        if obstacles:
            score = min(float(np.linalg.norm(point - o)) for o in obstacles)
        else:
            score = float(np.linalg.norm(point - target[:2]))
        if best is None or score > best[0] + 1e-9:
            best = (score, direction)
    return best[1] if best is not None else np.array([1.0, 0.0, 0.0])


def execute_pinch(env, *, require_cheese: bool, rest_z: float,
                  on_phase: Callable[[str, dict], None] | None = None) -> dict:
    """Confirm the measured aperture, then align and descend only if that shape is clear."""
    bowl0 = goals.body_pos(env, "akita_black_bowl_1")
    bowl0_pose = _body_pose(env, "akita_black_bowl_1")
    established = _establish_aperture(env) if require_cheese else None
    # The plan may declare the stage-2 grasp pose that an offline carry probe
    # measured; it is re-checked against today's clearance and pinch tests.
    preferred = getattr(env, "declared_grasp", None)
    plan = plan_pinch(env, preferred=preferred) if established is None or established.get("confirmed") else {
        "available": False, "reason": "aperture_not_confirmed", "candidates": []}
    plan_view = public_plan(plan)
    out: dict[str, Any] = {
        "scheme": SCHEME,
        "controller_owner": "geometric_skill",
        "require_cheese": bool(require_cheese),
        "rest_z": float(rest_z),
        "bowl_contents": "empty" if not require_cheese else "loaded",
        "plan": plan_view,
        "aperture_establish": established,
        "tolerances_frozen_before_motion": plan.get("tolerances"),
    }
    if not plan.get("available"):
        out["motion_trace"] = [] if established is None else list(established.get("trace") or [])
        if established is not None and on_phase is not None and established.get("trace"):
            why = established.get("reason") or "aperture_attempt"
            frame = "aperture_timeout" if why in ("aperture_timeout", "aperture_stall") else "aperture_attempt"
            on_phase(frame, {"tcp": established["trace"][-1].get("tcp"),
                             "phase": frame, "reason": why,
                             "error_m": established.get("error_m")})
        out.update(ok=False, closed=False, lifted=False, failure_class="A",
                   reason=plan.get("reason"), grasp_confirmed=False,
                   held_confirmed=False, payload_ready=False)
        return out
    target = np.asarray(plan["target_pos"], dtype=np.float64).reshape(3)
    target_rot = np.asarray(plan["target_rot"], dtype=np.float64).reshape(3, 3)
    hover = target.copy()
    hover[2] = max(float(plan["tcp_at_plan"][2]), float(target[2]) + 0.03)

    def phase(name, **extra):
        snap = _snapshot(env, name, extra or None)
        out.setdefault("phases", {})[name] = snap
        if on_phase is not None:
            on_phase(name, snap)

    phase("before_motion", computed_target=_r(target), chosen=plan["chosen_rim"])
    frozen_target = target.copy()
    frozen_rim = np.asarray(plan["chosen_pos"], dtype=np.float64).reshape(3).copy()
    chosen_name = str(plan["chosen_rim"])
    trace: list[dict] = []
    seen_contact = {"hit": False}
    first_official = {"step": None, "sim_action_count": None}
    drift: dict = {"triggered": False}
    prev_tcp: np.ndarray | None = None
    prev_goal: np.ndarray | None = None
    dt = float(env.control_timestep() or 0.05)
    # The pose to servo: the planned grasp orientation or its parallel-jaw
    # half turn, whichever the arm already holds more closely.  Both are the
    # same grasp; only the travel differs.
    _, rot_now = _site(env)
    planned_rad = _rotvec_norm(target_rot, rot_now)
    half_rad = _rotvec_norm(target_rot @ JAW_HALF_TURN, rot_now)
    use_half = bool(half_rad < planned_rad)
    frozen_rot_exec = (target_rot @ JAW_HALF_TURN) if use_half else target_rot.copy()
    part = env.osc_part() if hasattr(env, "osc_part") else None
    out_max_rot = 0.5
    if part is not None:
        try:
            out_max_rot = float(np.asarray(part.output_max).reshape(-1)[3])
        except Exception:  # noqa: BLE001
            out_max_rot = 0.5
    nominal_authority = max(out_max_rot * dt, 1e-6)
    # `output_max * dt` is the OSC *normalised action clip*, not the yaw the arm
    # actually resolves per step: with the frozen gains the realised yaw rate is
    # a fraction of it.  Measured on C_6to1to7_r190_init2: 0.658 rad resolved in
    # 49 align steps (0.0134 rad/step) while the nominal authority claimed
    # 0.025 rad/step, so a legitimate 0.97 rad alignment was budgeted 49 steps
    # and cut at 0.315 rad.  Size the budget with the conservative measured
    # fraction so convergence, not the deadline, ends the servo.
    grasp_err0 = float(parallel_jaw_error(frozen_rot_exec, rot_now)["grasp_rad"])
    budget = align_step_budget(grasp_err0, nominal_authority)
    authority = float(budget["authority"])
    needed = int(budget["needed"])
    align_steps = int(budget["steps"])
    out["align_plan"] = {
        "planned_rot_error_rad": round(planned_rad, 6),
        "half_turn_rot_error_rad": round(half_rad, 6),
        "chosen": "half_turn" if use_half else "planned",
        "grasp_error_rad": round(grasp_err0, 6),
        "osc_rot_authority_nominal_rad_per_step": round(nominal_authority, 6),
        "osc_rot_track_fraction": OSC_ROT_TRACK_FRACTION,
        "osc_rot_authority_rad_per_step": round(authority, 6),
        "steps_needed_by_authority": needed,
        "align_steps": align_steps,
        "align_steps_floor": ALIGN_STEPS,
        "align_steps_cap": ALIGN_MAX_STEPS,
        "note": ("step budget is sized from the measured grasp-orientation error and the "
                 "frozen OSC rotation authority; no tolerance is changed"),
    }
    out["events"] = [{
        "event": "target_frozen",
        "chosen_rim": chosen_name,
        "target_tcp": _r(frozen_target),
        "rim_pos": _r(frozen_rim),
        "descend_steps_cap": DESCEND_STEPS,
        "stall_window": STALL_WINDOW,
        "stall_eps_m": STALL_EPS_M,
        "tolerances_m": [TOL_JAW_M, TOL_TANGENT_M, TOL_VERTICAL_M],
    }]

    def record(phase_name: str):
        def _log(row: dict) -> None:
            nonlocal prev_tcp, prev_goal
            goal = _controller_goal(env)
            tcp = np.asarray(row["tcp"], dtype=np.float64).reshape(3)
            tcp_vel = None if prev_tcp is None else _r((tcp - prev_tcp) / dt)
            goal_w = None if goal.get("world") is None else np.asarray(goal["world"], dtype=np.float64)
            goal_vel = None
            if goal_w is not None and prev_goal is not None:
                goal_vel = _r((goal_w - prev_goal) / dt)
            contacts = _robot_contacts(env)
            axis = _axis_errors(env, frozen_target, frozen_rot_exec)
            if phase_name.startswith("descend") and not seen_contact["hit"] and contacts:
                seen_contact["hit"] = True
                phase("first_contact", n_contacts=len(contacts))
            official_now = [c for c in contacts if c.get("official_finger_body")]
            if first_official["step"] is None and official_now:
                first_official["step"] = row.get("i")
                first_official["sim_action_count"] = row.get("sim_action_count")
                first_official["phase"] = phase_name
                phase("first_official_finger_contact",
                      n_contacts=len(official_now),
                      geoms=[c.get("other_geom") for c in official_now])
            trace.append({
                "phase": phase_name,
                "i": row.get("i"),
                "sim_action_count": row.get("sim_action_count"),
                "target_tcp": _r(frozen_target),
                "tcp": _r(tcp),
                "axis_error_m": {
                    "jaw_m": round(float(axis["jaw_m"]), 6),
                    "tangent_m": round(float(axis["tangent_m"]), 6),
                    "vertical_m": round(float(axis["vertical_m"]), 6),
                    "site_x_dot_target_x": round(float(axis["site_x_dot_target_x"]), 6),
                    "parallel_jaw_grasp_rad": round(float(axis["parallel_jaw"]["grasp_rad"]), 6),
                },
                "action": row.get("action"),
                "controller_goal": goal,
                "tcp_vel_m_s": tcp_vel,
                "controller_goal_vel_m_s": goal_vel,
                "finger_qpos": _finger_qpos(env),
                "gripper_input": None if row.get("action") is None else float(row["action"][6]),
                "gripper_state": gripper_state(env),
                "pad_aperture": _pad_aperture(env),
                "planned_pad_half_gap_m": plan.get("planned_pad_half_gap_m", PLANNED_PAD_HALF_GAP_M),
                "confirmed_pad_half_gap_m": plan.get("confirmed_pad_half_gap_m"),
                "aperture_tol_m": plan.get("aperture_tol_m"),
                "finger_bowl_contacts": [
                    row_c for row_c in contacts
                    if row_c["official_finger_body"] or row_c["pad_geom"]
                ],
                "robot_object_contacts": contacts,
                "forbidden_gripper_contacts": [
                    row_c for row_c in contacts
                    if str(row_c.get("robot_body", "")).startswith(("gripper0_", "robot0_"))
                    and "pad" not in str(row_c.get("robot_geom", ""))
                ],
                "joint_limits": _joint_limits(env),
                "bowl": _body_pose(env, "akita_black_bowl_1"),
                "cheese": _body_pose(env, "cream_cheese_1"),
            })
            prev_tcp = tcp.copy()
            if goal_w is not None:
                prev_goal = goal_w.copy()
        return _log

    def abort_if_drift(_row: dict) -> str | None:
        bowl_now = goals.body_pos(env, "akita_black_bowl_1")
        bowl_xy = None
        if bowl0 is not None and bowl_now is not None:
            bowl_xy = float(np.linalg.norm(np.asarray(bowl_now)[:2] - np.asarray(bowl0)[:2]))
        rim_now = _geom_pos(env, chosen_name)
        rim_shift = None if rim_now is None else float(np.linalg.norm(rim_now - frozen_rim))
        triggered = bool((bowl_xy is not None and bowl_xy > BOWL_PUSH_MAX_M)
                         or (rim_shift is not None and rim_shift > BOWL_PUSH_MAX_M))
        if not triggered:
            return None
        radius = None
        if bowl0 is not None:
            radius = float(np.linalg.norm((frozen_rim - np.asarray(bowl0))[:2]))
        report = classify_drift(
            bowl=_bowl_change(bowl0_pose, _body_pose(env, "akita_black_bowl_1")),
            rim_shift_m=rim_shift, rim_radius_m=radius,
            first_official_contact=first_official["step"], drift_step=_row.get("i"))
        drift.update({
            "triggered": True,
            "step": _row.get("i"),
            "sim_action_count": _row.get("sim_action_count"),
            "phase": drift.get("phase") or None,
            "report": report,
        })
        out["drift"] = dict(drift)
        return str(report["class"])

    if established is not None:
        trace.extend(established.get("trace") or [])
        phase("aperture_confirmed", measured_pad_half_gap_m=established.get("measured_pad_half_gap_m"),
              planned_pad_half_gap_m=PLANNED_PAD_HALF_GAP_M,
              aperture_tol_m=plan.get("aperture_tol_m"),
              confirmed_pad_half_gap_m=plan.get("confirmed_pad_half_gap_m"))
    guard = {
        "installed": (established or {}).get("installed") or {},
        "recovery_used": False,
        "recovering": False,
        "recovery_left": 0,
    }

    def gripper_fn():
        if not require_cheese:
            return -1.0, True, None
        state = gripper_state(env)
        aperture = _pad_aperture(env)
        half = aperture.get("pad_half_gap_m")
        if not state.get("available") or half is None:
            return 0.0, False, "aperture_unreadable"
        if guard["installed"] and not _internal_held(state, guard["installed"]):
            return 0.0, False, "aperture_target_overwritten"
        if in_nominal_band(float(half)):
            guard["recovering"] = False
            return 0.0, True, None
        if guard["recovery_used"] and not guard["recovering"]:
            return 0.0, False, "aperture_drift"
        if not guard["recovering"]:
            bowl_now = goals.body_pos(env, "akita_black_bowl_1")
            shifted = False
            if bowl0 is not None and bowl_now is not None:
                shifted = float(np.linalg.norm(
                    np.asarray(bowl_now)[:2] - np.asarray(bowl0)[:2])) > BOWL_PUSH_MAX_M
            forbidden = [row for row in _robot_contacts(env) if not row.get("pad_geom")]
            if shifted or forbidden or not _cheese_near_bowl(env):
                return 0.0, False, "aperture_drift"
            install_absolute_pad_half_gap(env, PLANNED_PAD_HALF_GAP_M)
            guard["recovering"] = True
            guard["recovery_used"] = True
            guard["recovery_left"] = 30
            _tag_phase(env, "aperture_recovery")
        guard["recovery_left"] -= 1
        if guard["recovery_left"] < 0:
            guard["recovering"] = False
            return 0.0, False, "aperture_drift"
        return 0.0, False, None

    _tag_phase(env, "align")
    align = servo_toward(
        env, hover, frozen_rot_exec, gripper=0.0, max_steps=align_steps,
        pos_tol_m=TOL_JAW_M, rot_tol_rad=ALIGN_ROT_TOL_RAD,
        stall_window=STALL_WINDOW, stall_eps_m=STALL_EPS_M,
        log=record("align"), abort_fn=abort_if_drift, gripper_fn=gripper_fn)
    phase("aligned_open", servo_reason=align.get("reason"), servo_steps=align.get("steps"))
    stop_reasons = {"bowl_pushed", "target_geom_drift", "aperture_drift",
                    "aperture_unreadable", "aperture_target_overwritten",
                    "bowl_translated_by_contact", "bowl_rotated_by_contact",
                    "bowl_rotated_without_measured_contact",
                    "rim_reference_moved_bowl_static", "align_not_converged",
                    "descend_finger_bowl_contact"}
    # Alignment is a precondition, not a suggestion: a hand that arrives with the
    # wrong yaw sweeps the rim sideways on the way down.  Measure it and stop if
    # it did not converge, rather than descending into the bowl and calling the
    # resulting bowl motion a "target drift".
    align_measured = parallel_jaw_error(frozen_rot_exec, _site(env)[1])
    align_ok = bool(align_measured["grasp_rad"] <= ALIGN_ROT_TOL_RAD)
    out["align_check"] = {
        **align_measured,
        "command": "half_turn" if use_half else "planned",
        "tolerance_rad": ALIGN_ROT_TOL_RAD,
        "aligned": align_ok,
        "servo_reason": align.get("reason"),
        "servo_steps": align.get("steps"),
        "servo_budget": align_steps,
        "achieved_rad_per_step": (
            None if not align.get("steps") else round(
                (grasp_err0 - float(align_measured["grasp_rad"]))
                / max(1, int(align.get("steps"))), 6)),
    }
    stopped = align.get("reason") in stop_reasons
    if stopped:
        descend = {"reason": align.get("reason"), "steps": 0, "ok": False}
    elif not align_ok:
        descend = {"reason": "align_not_converged", "steps": 0, "ok": False}
    else:
        _tag_phase(env, "descend")
        widen = _widen_aperture_for_entry(env, guard)
        descend = _descend_to_target(
            env, frozen_target, frozen_rot_exec, record=record,
            abort_if_drift=abort_if_drift, gripper_fn=gripper_fn,
            descend_steps=DESCEND_STEPS)
        descend["entry_aperture"] = widen
    settle = None
    if descend.get("reason") == "reached":
        lag = _axis_errors(env, target, frozen_rot_exec)["vertical_m"]
        if float(lag) > DESCEND_SETTLE_M:
            _tag_phase(env, "descend_depth")
            used = int(descend.get("steps") or 0)

            def _settle_abort(row):
                why = abort_if_drift(row)
                if why:
                    return why
                hit = _finger_bowl_contact(env)
                if hit:
                    descend.setdefault("contact", None)
                    descend["contact"] = {**hit, "phase": "descend_depth"}
                    return "descend_finger_bowl_contact"
                return None

            settle = servo_toward(
                env, frozen_target, frozen_rot_exec, gripper=0.0,
                max_steps=max(1, DESCEND_STEPS - used),
                pos_tol_m=DESCEND_SETTLE_M, rot_tol_rad=ALIGN_ROT_TOL_RAD,
                stall_window=STALL_WINDOW, stall_eps_m=STALL_EPS_M,
                log=record("descend_depth"), abort_fn=_settle_abort,
                gripper_fn=gripper_fn)
            settle = {**settle,
                      "lag_before_m": round(float(lag), 6),
                      "lag_after_m": round(float(_axis_errors(
                          env, target, frozen_rot_exec)["vertical_m"]), 6),
                      "tolerance_m": DESCEND_SETTLE_M}
    errors = _axis_errors(env, target, frozen_rot_exec)
    sweep = sweep_report(env, plan["chosen_rim"])
    bowl1 = goals.body_pos(env, "akita_black_bowl_1")
    pushed = None
    if bowl0 is not None and bowl1 is not None:
        pushed = float(np.linalg.norm(np.asarray(bowl1)[:2] - np.asarray(bowl0)[:2]))
    push_ok = pushed is not None and pushed <= BOWL_PUSH_MAX_M
    aborted = (descend.get("reason") in stop_reasons
               or align.get("reason") in stop_reasons
               or (settle or {}).get("reason") in stop_reasons)
    arrived = bool(errors["within"] and sweep.get("ok") and push_ok and not aborted)
    out["motion_trace"] = trace
    out["descend"] = {
        "align_reason": align.get("reason"),
        "align_steps": align.get("steps"),
        "reason": descend.get("reason"),
        "steps": descend.get("steps"),
        "entry_scheme": descend.get("scheme"),
        "entry_segments": descend.get("segments"),
        "entry_coarse_gap_m": descend.get("coarse_gap_m"),
        "entry_micro_step_m": descend.get("micro_step_m"),
        "entry_aperture": descend.get("entry_aperture"),
        "finger_bowl_contact_during_descend": descend.get("contact"),
        "depth_settle": None if settle is None else {
            k: v for k, v in settle.items() if k not in ("actions", "trace")},
        "errors": {k: (round(v, 6) if isinstance(v, float) else _r(v) if k == "tcp" else v)
                   for k, v in errors.items()},
        "sweep": sweep,
        "align_check": out.get("align_check"),
        "drift": drift.get("report"),
        "bowl_xy_shift_m": None if pushed is None else round(pushed, 6),
        "push_ok": bool(push_ok),
        "aborted": bool(aborted),
        "stall_window": STALL_WINDOW,
        "stall_eps_m": STALL_EPS_M,
        "descend_steps_cap": DESCEND_STEPS,
    }
    out["arrived"] = arrived
    if arrived:
        out["events"].append({"event": "arrived", "sim_action_count": int(getattr(env, "sim_action_count", -1))})
    phase("before_close", arrived=arrived, sweep_ok=sweep.get("ok"),
          computed_target=_r(frozen_target), errors=out["descend"]["errors"])
    if not arrived:
        if aborted:
            failure = "A"
            reason = str(descend.get("reason") if descend.get("reason") in stop_reasons
                         else (settle or {}).get("reason")
                         if (settle or {}).get("reason") in stop_reasons
                         else align.get("reason"))
        elif not errors["within"]:
            failure = "B"
            reason = "control_short_of_frozen_tolerance"
        elif not push_ok:
            failure = "A"
            reason = "bowl_pushed_before_close"
        else:
            failure = "A"
            reason = "wall_not_in_pad_sweep"
        out.update(ok=False, closed=False, lifted=False, failure_class=failure,
                   reason=reason, grasp_confirmed=False,
                   held_confirmed=False, payload_ready=False)
        return out

    tracker = grasp_mod.GraspConfirmTracker(rest_z=rest_z)

    def watch(phase_name: str):
        sink = record(phase_name)

        def _log(row):
            sink(row)
            cmd = float(row.get("action", [0] * 7)[6]) if row.get("action") is not None else 1.0
            tracker.observe(env, gripper_command=cmd, dt_s=dt)
        return _log

    _tag_phase(env, "close")
    close = servo_toward(
        env, frozen_target, frozen_rot_exec, gripper=1.0, max_steps=CLOSE_STEPS,
        stop_when_reached=False, pos_tol_m=0.004, log=watch("close"))
    contacts = _pair_contacts(env)
    official = grasp_mod.bowl_contact_pairs(env)
    pad_hits = [row for row in contacts if row["pad_geom"]]
    out["closed"] = True
    out["close"] = {
        "steps": close.get("steps"),
        "reason": close.get("reason"),
        "gripper_command": 1.0,
        "gripper_opening_m": gripper_opening(env),
        "finger_qpos": _finger_qpos(env),
        "controller_goal": _controller_goal(env),
        "pad_bowl_contacts": pad_hits,
        "official_finger_bowl": official.get("finger_bowl_from_pairs"),
        "controller_owner": "geometric_skill",
    }
    out["events"].append({"event": "closed", "sim_action_count": int(getattr(env, "sim_action_count", -1))})
    phase("after_close")
    if not pad_hits:
        failure = _classify(True, True, False, bool(official.get("finger_bowl_from_pairs")),
                            len(pad_hits), True)
        # Open and leave the bowl.  A second close is not attempted here:
        # the sweep was already true, so another squeeze is not new geometry.
        servo_toward(env, target + np.array([0.0, 0.0, 0.02]), frozen_rot_exec,
                     gripper=-1.0, max_steps=16, pos_tol_m=0.008)
        out.update(ok=False, lifted=False, failure_class=failure or "C",
                   reason="close_without_pad_bowl_contact", grasp_confirmed=False,
                   held_confirmed=False, payload_ready=False,
                   retreat_after_failed_close=True)
        return out

    lift_pos = frozen_target + np.array([0.0, 0.0, LIFT_M])
    _tag_phase(env, "lift")
    lift = servo_toward(env, lift_pos, frozen_rot_exec, gripper=1.0, max_steps=30,
                        pos_tol_m=0.008, stop_when_reached=True, log=watch("lift"))
    out["events"].append({"event": "lift", "sim_action_count": int(getattr(env, "sim_action_count", -1))})
    _tag_phase(env, "hold")
    hold = servo_toward(env, lift_pos, frozen_rot_exec, gripper=1.0, max_steps=12,
                        stop_when_reached=False, pos_tol_m=0.015, log=watch("hold"))
    phase("test_lift")
    bowl = goals.body_pos(env, "akita_black_bowl_1")
    lifted = bowl is not None and float(bowl[2]) >= float(rest_z) + 0.008
    table = grasp_mod.bowl_contact_pairs(env).get("bowl_table_contact")
    finger = bool(grasp_mod.bowl_contact_pairs(env).get("finger_bowl_from_pairs"))
    payload = goals.payload_state(env)
    cheese_ok = True
    if require_cheese:
        cheese_ok = bool(payload.get("contact")) and payload.get("xy_offset_m") is not None \
            and float(payload["xy_offset_m"]) <= float(goals.ON_XY_TOL_M)
    reading = tracker.confirmed_at or (tracker.history[-1] if tracker.history else {})
    # Empty-bowl calibration cannot satisfy the cheese clauses.  Those stay
    # in the official reading.  geometry_pass uses the other frozen clauses.
    cheese_fails = {"cheese_not_in_contact", "cheese_xy_beyond_30mm", "cheese_xy_unavailable"}
    official_fails = [item for item in (reading.get("failed") or []) if item not in cheese_fails]
    geometry_pass = bool(lifted and finger and table is False and not official_fails and cheese_ok)
    held_window = any(
        not [item for item in (row.get("failed") or []) if item not in cheese_fails]
        for row in tracker.history)
    pad_names = {row["other_geom"] for row in _pair_contacts(env) if row.get("pad_geom")}
    bilateral = all(name in pad_names for name in PAD_NAMES)
    # Cheese clauses stay in the official reading.  They do not fail the hold.
    held_confirmed = bool(held_window and bilateral)
    xy = payload.get("xy_offset_m")
    payload_ready = bool(payload.get("contact")) and xy is not None \
        and float(xy) <= float(goals.ON_XY_TOL_M)
    loaded_confirm = bool(held_confirmed and payload_ready)
    if held_confirmed and require_cheese and not payload_ready:
        hold_reason = "payload_not_ready"
    elif held_confirmed:
        hold_reason = None
    else:
        hold_reason = "lift_did_not_hold_grasp"
    out["events"].append({
        "event": "hold_check",
        "held_confirmed": held_confirmed,
        "payload_ready": payload_ready,
        "bilateral_pad_contact": bilateral,
        "sim_action_count": int(getattr(env, "sim_action_count", -1)),
    })
    out.update({
        "lift": {"steps": lift.get("steps"), "reason": lift.get("reason"),
                 "hold_steps": hold.get("steps"), "planner": "servo_toward"},
        "lifted": bool(lifted),
        "finger_bowl_contact": finger,
        "bilateral_pad_contact": bilateral,
        "bowl_table_contact": table,
        "cheese_retained": cheese_ok if require_cheese else None,
        "held_confirmed": held_confirmed,
        "payload_ready": payload_ready,
        "grasp_confirmed": loaded_confirm if require_cheese else False,
        "empty_bowl_does_not_claim_loaded_confirm": not require_cheese,
        "confirm_failed": reading.get("failed"),
        "geometry_pass": geometry_pass,
        "ok": loaded_confirm if require_cheese else geometry_pass,
        "failure_class": None if (loaded_confirm if require_cheese else geometry_pass) else "C",
        "reason": hold_reason if require_cheese else (None if geometry_pass else "lift_did_not_hold_grasp"),
        "bowl_z": None if bowl is None else float(bowl[2]),
        # Tilt and the cheese's pose in the bowl frame are recorded next to the
        # world-xy payload check, so a hanging-tilt grasp is visible as such
        # instead of only as a payload miss.
        "bowl_tilt_rad": payload.get("bowl_tilt_rad"),
        "cheese_relative_in_bowl": payload.get("relative_pos_in_bowl"),
        "confirm_samples": len(tracker.history),
    })
    return out

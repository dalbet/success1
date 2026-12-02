"""Named geometric bowl grasp.  Not a model action.

Scheme ``bridge_rim_topdown_v1``:
the existing connector leaves the TCP above the bowl; this skill plans the
rest of the way to the live rim with the already-converging OSC goal-error
bridge, closes only after that pose is reached, then lifts.  No set_qpos,
teleport, weld, or physics edit.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import goals
from . import grasp_confirm as grasp_mod
from .boundary import gripper_opening
from .motion import execute_joint_path, plan_to_pose, servo_toward
from .reaching import TargetObject

SCHEME = "bridge_rim_pinch_settle_v1"
# Calib 2 reached the 12 mm tracker tolerance 9.4 mm above the pinch
# target.  The pads then closed in free air.  Close now requires the
# site to be within 4 mm of that target in z and 8 mm in xy.
CLOSE_Z_M = 0.004
CLOSE_XY_M = 0.008
BOWL = TargetObject(name="akita_black_bowl_1", body="akita_black_bowl_1_main",
                    kind="akita_black_bowl", role="geometric rim grasp")
ARRIVE_M = 0.012
# panda_gripper.xml: grip_site is the eef origin (z=0.097 in the hand);
# the pad box bottom sits about 12 mm below that site.  A cavity target
# (center, rim_z-8 mm) was blocked: calib 1 moved 101 mm and stopped with
# the site 8.9 mm off center and 2.1 mm above the rim.
PAD_BELOW_TCP_M = 0.012
# The 4 mm inset put the site in the cavity.  On sep_init0 the servo
# reached that pose (z error 2.3 mm, xy error 1.5 mm), the gripper closed
# to 1 mm, and no finger touched the bowl.
RIM_INSET_M = 0.0
# Pads sit about 12 mm below the grip site.  2 mm above the rim puts the
# pad bottom about 10 mm down the wall, across the jaw rather than on the lip.
TCP_ABOVE_RIM_M = 0.002
LIFT_M = 0.045


def rim_grasp_pose(env) -> dict:
    """Pinch the live rim between the open fingers.

    The grip site goes to the rim along the current finger axis (site Y),
    not into the cavity.  Orientation is the connector's current top-down
    pose, so the fingers already open along that radius.
    """
    box = goals.world_aabb(env, "akita_black_bowl_1")
    origin = goals.body_pos(env, "akita_black_bowl_1")
    if box is None or origin is None:
        return {"available": False, "reason": "bowl_geometry_unreadable"}
    low = np.asarray(box["low"], dtype=np.float64)
    high = np.asarray(box["high"], dtype=np.float64)
    tcp_pos, tcp_rot = env.tcp_pose()
    rot = np.asarray(tcp_rot, dtype=np.float64).reshape(3, 3)
    # A kinematic read at the init pose put the open-finger vector entirely
    # on grip-site X (site frame [-0.077, 0, 0]).  Column 1 is not the jaw.
    model, data = env.model, env.data
    left_id = int(model.body_name2id("gripper0_right_leftfinger"))
    right_id = int(model.body_name2id("gripper0_right_rightfinger"))
    finger_axis = (np.asarray(data.xpos[left_id], dtype=np.float64)
                   - np.asarray(data.xpos[right_id], dtype=np.float64))
    radial = np.array([finger_axis[0], finger_axis[1], 0.0], dtype=np.float64)
    norm = float(np.linalg.norm(radial))
    if norm < 0.02:
        return {"available": False, "reason": "finger_axis_not_horizontal",
                "finger_axis": [float(v) for v in finger_axis]}
    radial /= norm
    radius = float(0.5 * max(high[0] - low[0], high[1] - low[1]))
    # The AABB half-extent is the corner of the rim boxes, about 7 mm
    # outside the wall.  axis_init0 put the site there and the pads closed
    # in free air.  Use the rim collision geom that faces the jaw.
    model, data = env.model, env.data
    bowl_id = int(model.body_name2id("akita_black_bowl_1_main"))
    best = None
    best_align = -1.0
    for gid in range(int(model.ngeom)):
        if int(model.geom_bodyid[gid]) != bowl_id:
            continue
        gpos = np.asarray(data.geom_xpos[gid], dtype=np.float64)
        offset = gpos[:2] - np.asarray(origin[:2], dtype=np.float64)
        align = float(np.dot(offset, radial[:2]))
        height = float(gpos[2])
        if best is None or height > best[0] + 1e-4 or (
                abs(height - best[0]) <= 1e-4 and align > best_align):
            best = (height, gid, gpos.copy())
            best_align = align
    if best is None:
        return {"available": False, "reason": "bowl_rim_geom_missing"}
    # Keep only geoms on the top ring, then the one most facing the jaw.
    top_z = best[0]
    facing = None
    facing_align = -1e9
    for gid in range(int(model.ngeom)):
        if int(model.geom_bodyid[gid]) != bowl_id:
            continue
        gpos = np.asarray(data.geom_xpos[gid], dtype=np.float64)
        if float(gpos[2]) < top_z - 0.004:
            continue
        offset = gpos[:2] - np.asarray(origin[:2], dtype=np.float64)
        align = float(np.dot(offset, radial[:2]))
        if align > facing_align:
            facing_align = align
            facing = (gid, gpos.copy(), align)
    gid, gpos, align = facing
    pad_z = []
    site = int(model.site_name2id("gripper0_right_grip_site"))
    site_rot = np.asarray(data.site_xmat[site], dtype=np.float64).reshape(3, 3)
    site_pos = np.asarray(data.site_xpos[site], dtype=np.float64)
    for name in ("gripper0_right_finger1_pad_collision",
                 "gripper0_right_finger2_pad_collision"):
        pid = int(model.geom_name2id(name))
        local = site_rot.T @ (np.asarray(data.geom_xpos[pid], dtype=np.float64) - site_pos)
        pad_z.append(float(local[2]))
    pad_center_below = -float(np.mean(pad_z))
    pinch_r = float(np.linalg.norm(gpos[:2] - np.asarray(origin[:2], dtype=np.float64)))
    target = np.array([
        float(gpos[0]), float(gpos[1]),
        float(gpos[2]) + pad_center_below,
    ], dtype=np.float64)
    return {
        "available": True,
        "scheme": SCHEME,
        "target_pos": target,
        "target_rot": rot,
        "bowl_origin": [float(v) for v in origin],
        "aabb_low": [float(v) for v in low],
        "aabb_high": [float(v) for v in high],
        "rim_z": float(high[2]),
        "radius_xy_m": radius,
        "pinch_radius_m": pinch_r,
        "rim_geom": model.geom_id2name(int(gid)),
        "rim_geom_pos": [float(v) for v in gpos],
        "finger_axis_xy": [float(radial[0]), float(radial[1])],
        "pad_center_below_tcp_m": round(pad_center_below, 6),
        "finger_axis_source": "gripper0_right_leftfinger minus rightfinger",
        "evidence": "rim collision centers sit near 47 mm; the AABB half-extent is the box corner. axis_init0 closed outside that wall.",
        "tcp_at_plan": [float(v) for v in np.asarray(tcp_pos).reshape(3)],
        "descend_request_m": float(np.asarray(tcp_pos).reshape(3)[2] - target[2]),
    }


def _plan_and_execute(env, reaching, target_pos, target_rot, *, gripper: float,
                      stage_id: str = "bowl_to_stove", log=None) -> dict:
    collision = env.collision_model(grasp_body="akita_black_bowl_1_main",
                                    clearance=reaching.corridor_clearance_m)
    from .boundary import contact_policy
    policy = contact_policy(stage_id)
    planned = plan_to_pose(
        collision, target_pos, target_rot, rng=reaching.rng,
        time_limit_s=reaching.time_limit_s, max_nodes=reaching.max_nodes,
        terminal_policy=policy, terminal_zone_m=reaching.terminal_zone_m)
    if not planned.get("ok"):
        return {"ok": False, "stage": "plan", "reason": planned.get("reason"),
                "planner": planned.get("planner")}
    run = execute_joint_path(
        env, planned["path"], gripper=float(gripper), max_steps=reaching.max_steps,
        tcp_tol_m=reaching.tcp_tol_m, rot_tol_rad=reaching.rot_tol_rad,
        log=log)
    run["planner"] = planned.get("planner")
    run["controller_owner"] = "geometric_skill"
    return run


def grasp_bowl(env, reaching, *, require_cheese: bool, rest_z: float,
               on_phase=None) -> dict:
    """Pad-sweep pinch.  ``reaching`` is unused; the chain still passes it."""
    del reaching
    from .pad_sweep import execute_pinch
    return execute_pinch(env, require_cheese=require_cheese, rest_z=rest_z,
                         on_phase=on_phase)


def _grasp_bowl_legacy(env, reaching, *, require_cheese: bool, rest_z: float) -> dict:
    """Previous TCP-distance pinch.  Not used.  Kept out of the call path."""
    pose = rim_grasp_pose(env)
    out: dict[str, Any] = {
        "scheme": SCHEME,
        "controller_owner": "geometric_skill",
        "pose": {k: v for k, v in pose.items() if k != "target_rot"},
        "require_cheese": bool(require_cheese),
        "rest_z": float(rest_z),
    }
    if not pose.get("available"):
        out.update(ok=False, reason=pose.get("reason"), closed=False, lifted=False)
        return out
    target_pos = pose["target_pos"]
    target_rot = pose["target_rot"]
    descend = _plan_and_execute(env, reaching, target_pos, target_rot, gripper=-1.0)
    out["descend"] = {k: descend.get(k) for k in (
        "ok", "reason", "steps", "final_tcp_residual_m", "final_tcp", "planner")}
    settle = servo_toward(
        env, target_pos, target_rot, gripper=-1.0, max_steps=48,
        pos_tol_m=0.003, rot_tol_rad=0.08, stop_when_reached=True)
    tcp_now = np.asarray(env.tcp_pose()[0], dtype=np.float64).reshape(3)
    z_err = abs(float(tcp_now[2] - target_pos[2]))
    xy_err = float(np.linalg.norm(tcp_now[:2] - target_pos[:2]))
    # The grip site cannot enter the rim box.  geom_init0 stalled
    # 8.8 mm above that box center and 4.3 mm off it, which is the wall.
    against_wall = (settle.get("reason") == "stalled"
                    and xy_err <= CLOSE_XY_M and z_err <= 0.012)
    arrived = (z_err <= CLOSE_Z_M and xy_err <= CLOSE_XY_M) or against_wall
    out["settle"] = {
        "steps": settle.get("steps"),
        "reason": settle.get("reason"),
        "z_error_m": round(z_err, 6),
        "xy_error_m": round(xy_err, 6),
        "final_tcp": [float(v) for v in tcp_now],
        "planner_residual_m": descend.get("final_tcp_residual_m"),
        "against_wall": bool(against_wall),
    }
    out["arrived"] = arrived
    out["arrive_tol_m"] = {"z_m": CLOSE_Z_M, "xy_m": CLOSE_XY_M}
    out["measured_descend_m"] = round(float(pose["tcp_at_plan"][2] - tcp_now[2]), 6)
    if not arrived:
        out.update(ok=False, closed=False, lifted=False,
                   reason="descend_not_arrived_close_refused")
        return out
    tracker = grasp_mod.GraspConfirmTracker(rest_z=rest_z)
    dt = env.control_timestep() or 0.05

    def _watch(row):
        cmd = 1.0
        action = row.get("action")
        if action is not None and len(action) >= 7:
            cmd = float(action[6])
        tracker.observe(env, gripper_command=cmd, dt_s=dt)

    # Close in place.  Do not start a new trajectory.
    close = servo_toward(env, target_pos, target_rot, gripper=1.0, max_steps=36,
                         stop_when_reached=False, pos_tol_m=0.015, log=_watch)
    opening = gripper_opening(env)
    tcp_after_close = np.asarray(env.tcp_pose()[0], dtype=np.float64).reshape(3)
    close_drift = float(np.linalg.norm(tcp_after_close - target_pos))
    out["close"] = {
        "steps": close.get("steps"),
        "reason": close.get("reason"),
        "gripper_opening_m": opening,
        "tcp_drift_m": round(close_drift, 6),
        "gripper_command": 1.0,
        "controller_owner": "geometric_skill",
    }
    if opening is None or float(opening) > 0.04 or close_drift > 0.025:
        out.update(ok=False, closed=False, lifted=False,
                   reason="close_did_not_hold_pose")
        return out
    out["closed"] = True
    closed_contacts = grasp_mod.bowl_contact_pairs(env)
    out["close"]["finger_bowl_contact"] = closed_contacts.get("finger_bowl_from_pairs")
    if not closed_contacts.get("finger_bowl_from_pairs"):
        out.update(ok=False, lifted=False,
                   reason="close_without_finger_bowl_contact",
                   finger_bowl_contact=False,
                   bowl_table_contact=closed_contacts.get("bowl_table_contact"))
        return out
    # A grasped rim is already in contact, so a free-space plan reports
    # start_in_collision (sep_init0).  Lift with the same goal-error servo.
    lift_pos = target_pos + np.array([0.0, 0.0, LIFT_M])
    lift = servo_toward(env, lift_pos, target_rot, gripper=1.0, max_steps=40,
                        pos_tol_m=0.01, stop_when_reached=True, log=_watch)
    lift["planner"] = "servo_toward"
    hold = servo_toward(env, lift_pos, target_rot, gripper=1.0, max_steps=16,
                        stop_when_reached=False, pos_tol_m=0.02, log=_watch)
    out["lift"] = {k: lift.get(k) for k in (
        "ok", "reason", "steps", "final_tcp_residual_m", "final_tcp", "planner")}
    bowl = goals.body_pos(env, "akita_black_bowl_1")
    contacts = grasp_mod.bowl_contact_pairs(env)
    payload = goals.payload_state(env)
    lifted = None if bowl is None else float(bowl[2]) >= float(rest_z) + 0.008
    finger = bool(contacts.get("finger_bowl_from_pairs"))
    table = contacts.get("bowl_table_contact")
    cheese_ok = True
    if require_cheese:
        cheese_ok = bool(payload.get("contact")) and payload.get("xy_offset_m") is not None \
            and float(payload["xy_offset_m"]) <= float(goals.ON_XY_TOL_M)
    # The window is the samples taken on the real close/lift/hold steps.
    # A fresh tracker would throw that window away.
    reading = tracker.confirmed_at or (tracker.history[-1] if tracker.history else {})
    confirmed = bool(tracker.confirmed_at)
    out.update({
        "lifted": bool(lifted),
        "finger_bowl_contact": finger,
        "bowl_table_contact": table,
        "cheese_retained": cheese_ok if require_cheese else None,
        "grasp_confirmed": confirmed,
        "confirm_failed": reading.get("failed"),
        "bowl_z": None if bowl is None else float(bowl[2]),
        "hold_steps": hold.get("steps"),
        "confirm_samples": len(tracker.history),
        "ok": bool(arrived and lifted and finger and table is False and cheese_ok),
        "reason": None,
    })
    if not out["ok"]:
        if not lifted:
            out["reason"] = "bowl_not_lifted"
        elif not finger or table is not False:
            out["reason"] = "no_sustained_finger_bowl_grasp"
        elif not cheese_ok:
            out["reason"] = "cheese_not_retained"
        else:
            out["reason"] = "geometric_grasp_failed"
    return out


def separate_gripper_from_cheese(env, reaching, *, atom_check=None,
                                hold_steps: int = 12,
                                lift_step_m: float = 0.002,
                                lift_steps: int = 4) -> dict:
    """Open first, then lift only as far as needed to clear an overlap.

    The bowl-approach planner refuses ``start_in_collision``.  On
    C_6to1to7_r180_pinch_settle_init0 every violation was a finger against
    cream_cheese_1, deepest 0.68 mm, after the cheese skill.  This moves
    the live arm; it does not edit the collision model.

    C_6to1to7_r193_init2b showed why "open and lift 30 mm in one servo" is not
    safe: the pads were 0.58 mm inside the cheese that was still resting on the
    bowl, so the lift carried the pads *through* the scene -- the bowl rose
    4.7 mm and the cheese dropped 17 mm, and ``cheese_in_bowl`` was gone before
    stage 2 could plan.  Opening in place retracts the pads without any
    translation; translation is allowed only afterwards, in 2 mm probes, and
    only while ``atom_check`` (the previous stage's atom) still holds.
    """
    decl = reaching.takeover_for("bowl_to_stove")
    collision = env.collision_model(grasp_body=decl.get("grasp_body"),
                                    clearance=reaching.corridor_clearance_m)
    q = np.asarray(env.arm_qpos(), dtype=np.float64)
    ok, _, violations, _ = collision._curve(q, policy=None)
    if ok:
        return {"needed": False, "moved": False, "steps": 0, "n_violations": 0}
    cheese = "cream_cheese_1_main"
    other = []
    deepest = 0.0
    for row in violations:
        bodies = [str(b) for b in (row.get("bodies") or [])]
        touched = cheese in bodies and any(b.startswith("gripper0_") for b in bodies)
        if not touched:
            other.append(row)
        if row.get("depth") is not None:
            deepest = min(deepest, float(row["depth"]))
    if other or deepest < -0.005:
        return {"needed": True, "moved": False, "refused": True,
                "deepest_m": round(deepest, 6), "n_violations": len(violations),
                "other": other[:4]}
    pos, rot = env.tcp_pose()
    pos = np.asarray(pos, dtype=np.float64).reshape(3)
    rot = np.asarray(rot, dtype=np.float64).reshape(3, 3)

    def still_colliding():
        col = env.collision_model(grasp_body=decl.get("grasp_body"),
                                  clearance=reaching.corridor_clearance_m)
        qq = np.asarray(env.arm_qpos(), dtype=np.float64)
        ok_, _, left_, _ = col._curve(qq, policy=None)
        return bool(ok_), left_

    def atom_ok():
        if atom_check is None:
            return True, None
        reading = atom_check()
        return bool(reading.get("passed")), reading

    # Phase A: open in place.  Translating while the pads are still inside the
    # cheese is what dragged the bowl in r193/init2b, so the arm holds its pose.
    hold = servo_toward(env, pos, rot, gripper=-1.0,
                        gripper_fn=lambda: (-1.0, False, None),
                        max_steps=int(hold_steps), pos_tol_m=0.002)
    ok_a, left_a = still_colliding()
    intact, reading = atom_ok()
    lifts: list[dict] = []
    # Phase B: only for the residual overlap, and only while the atom holds.
    if not ok_a and intact:
        target = pos.copy()
        for k in range(int(lift_steps)):
            target = target + np.array([0.0, 0.0, float(lift_step_m)])
            leg = servo_toward(env, target, rot, gripper=-1.0, max_steps=6,
                               pos_tol_m=0.0015, stop_when_reached=True)
            ok_k, left_k = still_colliding()
            intact, reading = atom_ok()
            lifts.append({"up_m": round(float(lift_step_m * (k + 1)), 6),
                          "steps": leg.get("steps"),
                          "tcp": leg.get("final_tcp"),
                          "clear": ok_k, "atom_intact": intact})
            if ok_k or not intact:
                break
    ok2, left = still_colliding()
    lift_total = 0.0 if not lifts else float(lifts[-1]["up_m"])
    return {
        "needed": True,
        "moved": True,
        "refused": False,
        "steps": int(hold.get("steps") or 0) + sum(int(r.get("steps") or 0) for r in lifts),
        "hold_steps": hold.get("steps"),
        "hold_reason": hold.get("reason"),
        "lift_legs": lifts,
        "lift_m": round(lift_total, 6),
        "gripper_command": -1.0,
        "deepest_before_m": round(deepest, 6),
        "n_before": len(violations),
        "clear_after": bool(ok2),
        "n_after": len(left),
        "clear_after_open_only": bool(ok_a),
        "n_after_open_only": len(left_a),
        "atom_intact": bool(intact),
        "atom_reading": (None if reading is None else {
            k: reading.get(k) for k in ("id", "passed", "upper_pos", "lower_pos")}),
        "remaining": left[:4],
        "controller_owner": "geometric_skill",
        "evidence": ("r180 open+lift start_in_collision max depth 0.68 mm; "
                     "r193/init2b 30 mm lift dragged bowl+cheese, so open-in-place "
                     "first and only 2 mm probes after"),
    }

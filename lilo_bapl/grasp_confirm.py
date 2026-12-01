"""Candidate grasp-confirm for hybrid hand-off.  Not a verified boundary.

Checked after every policy ``env.step``, not at chunk boundaries.  Empty close,
a small opening, or a one-step collision is never enough.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import boundary as boundary_mod
from . import goals

#: Frozen before this round.  Candidate diagnostic, not a proven grasp basin.
CANDIDATE_THRESHOLDS = {
    "status": "candidate_not_verified",
    "finger_contact_window": 6,
    "bowl_lift_min_m": 0.008,
    "bowl_table_must_clear": True,
    "motion_speed_gate_m_s": 0.02,
    "motion_cosine_min": 0.35,
    "motion_rel_speed_max_m_s": 0.12,
    "cheese_xy_max_m": float(goals.ON_XY_TOL_M),
    "cheese_contact_required": True,
    "not_sufficient": [
        "gripper_close_command",
        "small_finger_gap",
        "single_step_finger_bowl_hit",
    ],
    "note": ("candidate conditions for this hybrid round only; they are not a "
             "verified reliable grasp boundary"),
}


def bowl_contact_pairs(env, bowl: str = "akita_black_bowl_1") -> dict:
    """Every MuJoCo contact that involves the bowl body's geoms."""
    body = goals.object_body_name(env, bowl)
    if body is None:
        return {"available": False, "pairs": [], "reason": "bowl_body_missing"}
    try:
        model, data = env.model, env.data
        body_id = int(model.body_name2id(body))
        pairs = []
        table_hits = 0
        finger_hits = 0
        for index in range(int(data.ncon)):
            contact = data.contact[index]
            g1, g2 = int(contact.geom1), int(contact.geom2)
            b1 = model.body_id2name(int(model.geom_bodyid[g1])) or ""
            b2 = model.body_id2name(int(model.geom_bodyid[g2])) or ""
            if body not in (b1, b2) and body_id not in (
                    int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])):
                continue
            other = b2 if b1 == body else b1
            n1 = model.geom_id2name(g1) or ""
            n2 = model.geom_id2name(g2) or ""
            row = {"geoms": [n1, n2], "bodies": [b1, b2], "other_body": other,
                   "dist": round(float(contact.dist), 6)}
            pairs.append(row)
            if other == "table" or other.startswith("table"):
                table_hits += 1
            if other.startswith("gripper0_") and (
                    "finger" in other or other.endswith("_tip") or "pad" in other):
                finger_hits += 1
        return {
            "available": True,
            "pairs": pairs[:32],
            "n_pairs": len(pairs),
            "bowl_table_contact": bool(table_hits),
            "finger_bowl_from_pairs": bool(finger_hits),
        }
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "pairs": [], "reason": f"{type(exc).__name__}: {exc}"}


def _finite3(value) -> np.ndarray | None:
    if value is None:
        return None
    try:
        arr = np.asarray(value, dtype=np.float64).reshape(-1)[:3]
    except Exception:  # noqa: BLE001
        return None
    if arr.size < 3 or not np.all(np.isfinite(arr)):
        return None
    return arr


def evaluate_snapshot(snap: dict, *, rest_z: float | None,
                      contact_streak: int,
                      thresholds: dict | None = None) -> dict:
    """Pure check on a recorded snapshot.  Used by the live tracker and CPU tests."""
    th = dict(CANDIDATE_THRESHOLDS if thresholds is None else thresholds)
    finger = snap.get("finger_bowl_contact")
    opening = snap.get("gripper_opening_m")
    command = snap.get("gripper_command")
    empty_close = bool(
        opening is not None and float(opening) < 0.03 and finger is False)
    closed_cmd = command is not None and float(command) > 0.5
    reasons_fail: list[str] = []
    if finger is not True:
        reasons_fail.append("no_finger_bowl_contact")
    window = int(th["finger_contact_window"])
    if int(contact_streak) < window:
        reasons_fail.append("finger_contact_window_short")
    bowl_z = snap.get("bowl_z")
    lifted = None
    if rest_z is None or bowl_z is None:
        reasons_fail.append("bowl_z_unavailable")
    else:
        lifted = float(bowl_z) >= float(rest_z) + float(th["bowl_lift_min_m"])
        if not lifted:
            reasons_fail.append("bowl_not_lifted_from_table_rest")
    table = snap.get("bowl_table_contact")
    if th.get("bowl_table_must_clear"):
        if table is None:
            reasons_fail.append("bowl_table_contact_unreadable")
        elif table:
            reasons_fail.append("bowl_still_on_table")
    cheese_xy = snap.get("cheese_xy_m")
    cheese_contact = snap.get("cheese_bowl_contact")
    if th.get("cheese_contact_required") and cheese_contact is not True:
        reasons_fail.append("cheese_not_in_contact")
    if cheese_xy is None:
        reasons_fail.append("cheese_xy_unavailable")
    elif float(cheese_xy) > float(th["cheese_xy_max_m"]):
        reasons_fail.append("cheese_xy_beyond_30mm")
    v_tcp = _finite3(snap.get("tcp_linvel"))
    v_bowl = _finite3(snap.get("bowl_linvel"))
    motion_ok = None
    if v_tcp is None or v_bowl is None:
        reasons_fail.append("motion_unreadable")
    else:
        n_t = float(np.linalg.norm(v_tcp))
        n_b = float(np.linalg.norm(v_bowl))
        rel = float(np.linalg.norm(v_bowl - v_tcp))
        gate = float(th["motion_speed_gate_m_s"])
        if n_t >= gate and n_b >= gate:
            cosine = float(np.dot(v_tcp, v_bowl) / max(n_t * n_b, 1e-12))
            motion_ok = bool(cosine >= float(th["motion_cosine_min"])
                             and rel <= float(th["motion_rel_speed_max_m_s"]))
        else:
            # At rest relative to the hand after the lift: relative speed is the evidence.
            motion_ok = bool(rel <= float(th["motion_rel_speed_max_m_s"]))
        if not motion_ok:
            reasons_fail.append("bowl_tcp_motion_mismatch")
    confirmed = not reasons_fail
    if empty_close:
        confirmed = False
        reasons_fail.append("empty_close_is_not_grasp")
    if closed_cmd and finger is not True:
        confirmed = False
        if "no_finger_bowl_contact" not in reasons_fail:
            reasons_fail.append("close_command_without_finger_contact")
    return {
        "confirmed": bool(confirmed),
        "candidate": True,
        "empty_close": empty_close,
        "lifted": lifted,
        "motion_ok": motion_ok,
        "contact_streak": int(contact_streak),
        "failed": reasons_fail,
        "thresholds": {k: th[k] for k in th if k != "note"},
    }


class GraspConfirmTracker:
    """Running window over live env reads.  Never steps the env."""

    def __init__(self, *, rest_z: float | None = None,
                 thresholds: dict | None = None):
        self.thresholds = dict(CANDIDATE_THRESHOLDS if thresholds is None else thresholds)
        self.rest_z = None if rest_z is None else float(rest_z)
        self.contact_streak = 0
        self.prev_tcp = None
        self.history: list[dict] = []
        self.confirmed_at: dict | None = None

    def bind_rest_z(self, z: float) -> None:
        if self.rest_z is None and z is not None:
            self.rest_z = float(z)

    def observe(self, env, *, gripper_command: float | None,
                dt_s: float = 0.05) -> dict:
        if getattr(env, "stub_grasp_confirm", None) is True:
            reading = {"confirmed": True, "candidate": True, "empty_close": False,
                       "failed": [], "contact_streak": int(self.thresholds["finger_contact_window"]),
                       "thresholds": self.thresholds}
            self.confirmed_at = reading
            return reading
        if getattr(env, "stub_grasp_confirm", None) is False:
            return {"confirmed": False, "candidate": True, "empty_close": False,
                    "failed": ["stub_not_confirmed"], "contact_streak": 0,
                    "thresholds": self.thresholds}
        contacts = bowl_contact_pairs(env)
        try:
            state = goals.payload_state(env)
        except Exception as exc:  # noqa: BLE001
            state = {"available": False, "reason": f"{type(exc).__name__}: {exc}"}
        bowl_z = None if not state.get("bowl_pos") else float(state["bowl_pos"][2])
        self.bind_rest_z(bowl_z)
        tcp_pos = None
        try:
            pos, _ = env.tcp_pose()
            tcp_pos = np.asarray(pos, dtype=np.float64).reshape(3)
        except Exception:  # noqa: BLE001
            tcp_pos = None
        tcp_linvel = None
        if tcp_pos is not None and self.prev_tcp is not None and dt_s:
            tcp_linvel = (tcp_pos - self.prev_tcp) / float(dt_s)
        if tcp_pos is not None:
            self.prev_tcp = tcp_pos.copy()
        bowl_vel = None
        try:
            bowl_vel = goals.free_joint_velocity(env, "akita_black_bowl_1")
        except Exception:  # noqa: BLE001
            bowl_vel = None
        finger = contacts.get("finger_bowl_from_pairs") if contacts.get("available") else None
        if finger is True:
            self.contact_streak += 1
        else:
            self.contact_streak = 0
        opening = None
        try:
            opening = boundary_mod.gripper_opening(env)
        except Exception:  # noqa: BLE001
            opening = None
        snap = {
            "finger_bowl_contact": finger,
            "gripper_opening_m": opening,
            "gripper_command": gripper_command,
            "bowl_z": bowl_z,
            "bowl_table_contact": contacts.get("bowl_table_contact")
            if contacts.get("available") else None,
            "cheese_bowl_contact": state.get("contact"),
            "cheese_xy_m": state.get("xy_offset_m"),
            "tcp_linvel": None if tcp_linvel is None else [float(v) for v in tcp_linvel],
            "bowl_linvel": None if bowl_vel is None else [float(v) for v in bowl_vel[:3]],
            "bowl_contacts": contacts,
            "payload_available": bool(state.get("available")),
        }
        reading = evaluate_snapshot(snap, rest_z=self.rest_z,
                                    contact_streak=self.contact_streak,
                                    thresholds=self.thresholds)
        reading["snapshot"] = snap
        self.history.append({k: v for k, v in reading.items() if k != "snapshot"})
        if reading["confirmed"] and self.confirmed_at is None:
            self.confirmed_at = reading
        return reading


def support_for_release(env, *, bowl: str = "akita_black_bowl_1",
                        site: str = "flat_stove_1_cook_region",
                        parent: str = "flat_stove_1") -> dict:
    """Support evidence required before the planner may open the gripper."""
    native = goals.on_site_under(env, bowl, site, parent=parent)
    parent_hit = goals.check_contact(env, parent, bowl)
    passed = bool(native.get("available") and native.get("passed"))
    return {
        "passed": passed,
        "native_on": native,
        "parent_contact": parent_hit.get("contact"),
        "height_ok": native.get("height_ok"),
        "xy_ok": native.get("xy_ok"),
        "note": "release is refused until the native On bowl stove reading is true",
    }

"""Physical expert for the bowl-grasp local skill.

Every move goes through ``env.step`` (7-D OSC).  There is no ``set_qpos``,
object teleport, MuJoCo weld, or kinematic attach.  Cheese-in-bowl is formed
by pick-and-place.  Training frames start at/near the existing connector
takeover and cover aim / close / lift / brief hold only.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pi05_libero import observe

from . import goals
from . import grasp_confirm as grasp_mod
from .motion import execute_joint_path, plan_to_pose
from .reaching import ReachingModule, TargetObject, reset_reference_rot

SKILL_PROMPT = "grasp the bowl and hold it"
CHEESE = TargetObject(name="cream_cheese_1", body="cream_cheese_1_main",
                      kind="cream_cheese", role="expert cheese place")
BOWL = TargetObject(name="akita_black_bowl_1", body="akita_black_bowl_1_main",
                    kind="akita_black_bowl", role="expert bowl grasp")


def _clip7(action) -> np.ndarray:
    value = np.asarray(action, dtype=np.float64).reshape(-1)
    if value.shape[0] != 7:
        raise ValueError(f"OSC action must be 7-D, got {value.shape}")
    return np.clip(value, -1.0, 1.0)


class FrameRecorder:
    """Stores contract-identical observations plus oracle kinematics."""

    def __init__(self):
        self.frames: list[dict] = []
        self.banned = False
        self.ban_reason: str | None = None

    def capture(self, env, *, action: np.ndarray, source: str, phase: str,
                original_index: int) -> dict:
        raw = env.observe(flip_images=False)
        packed = observe.build_obs(raw, rotate=True)
        snap = grasp_mod.bowl_contact_pairs(env)
        payload = goals.payload_state(env)
        tcp_pos, tcp_rot = env.tcp_pose()
        from .env_inproc import mat2quat
        row = {
            "original_index": int(original_index),
            "sim_action_count": int(env.sim_action_count),
            "phase": str(phase),
            "action_source": str(source),
            "skill_prompt": SKILL_PROMPT,
            "image": packed["main_images"],
            "wrist_image": packed["wrist_images"],
            "state8": packed["states"],
            "action7": np.asarray(action, dtype=np.float32).reshape(7),
            "tcp_pos": [float(v) for v in tcp_pos],
            "tcp_quat_xyzw": mat2quat(tcp_rot),
            "gripper_finger_qpos": [float(v) for v in env.gripper_qpos()],
            "bowl_contacts": snap,
            "bowl_pos": payload.get("bowl_pos"),
            "bowl_quat_wxyz": payload.get("bowl_quat"),
            "cheese_pos": payload.get("cheese_pos"),
            "cheese_quat_wxyz": payload.get("cheese_quat"),
            "quat_order_note": payload.get("quat_order_note"),
            "contract": packed["contract"],
        }
        self.frames.append(row)
        return row


def step_and_maybe_record(env, recorder: FrameRecorder | None, action,
                          *, source: str, phase: str,
                          record: bool, tracker=None) -> dict:
    action = _clip7(action)
    original_index = int(env.sim_action_count)
    out = env.step(action)
    if record and recorder is not None:
        recorder.capture(env, action=action, source=source, phase=phase,
                         original_index=original_index)
        if tracker is not None:
            dt = env.control_timestep() or 0.05
            tracker.observe(env, gripper_command=float(action[6]), dt_s=dt)
    return out


def osc_repeat(env, action, n: int, *, recorder=None, source: str, phase: str,
               record: bool, tracker=None) -> None:
    action = _clip7(action)
    for _ in range(int(n)):
        step_and_maybe_record(env, recorder, action, source=source,
                              phase=phase, record=record, tracker=tracker)


def plan_execute(env, reaching: ReachingModule, target: TargetObject,
                 reset_rot, *, gripper: float, stage_id: str,
                 extra_bodies: tuple[str, ...] = ()) -> dict:
    plan = reaching.plan(target, reset_rot=reset_rot, stage_id=stage_id)
    if not plan.get("ok"):
        return {"ok": False, "stage": "plan", "reason": plan.get("reason"),
                "plan": {k: v for k, v in plan.items() if k != "path"}}
    collision = env.collision_model(
        grasp_body=(plan.get("takeover_declaration") or {}).get("grasp_body"),
        extra_moving_bodies=extra_bodies)
    run = execute_joint_path(env, plan["path"], gripper=float(gripper),
                             max_steps=reaching.max_steps,
                             tcp_tol_m=reaching.tcp_tol_m,
                             rot_tol_rad=reaching.rot_tol_rad,
                             final_settle_steps=reaching.final_settle_steps,
                             final_tol_m=reaching.final_tol_m)
    run["approach"] = plan.get("approach")
    run["ok"] = bool(run.get("ok"))
    run["collision_model_grasp_body"] = collision.grasp_body
    return run


def servo_offset(env, *, dpos, gripper: float, steps: int, recorder=None,
                 source: str, phase: str, record: bool, tracker=None) -> None:
    """Open-loop OSC offset, split across ``steps``.  Live physics only."""
    delta = np.asarray(dpos, dtype=np.float64).reshape(3)
    scale = 0.05
    per = np.clip(delta / max(int(steps), 1) / scale, -1.0, 1.0)
    action = np.zeros(7, dtype=np.float64)
    action[:3] = per
    action[6] = float(gripper)
    osc_repeat(env, action, steps, recorder=recorder, source=source,
               phase=phase, record=record, tracker=tracker)


def bowl_radius_xy(env) -> float:
    box = goals.world_aabb(env, "akita_black_bowl_1")
    if not box:
        return 0.045
    low = np.asarray(box["low"], dtype=np.float64)
    high = np.asarray(box["high"], dtype=np.float64)
    return float(0.5 * max(high[0] - low[0], high[1] - low[1]))


def cheese_in_bowl(env) -> dict:
    return goals.on_object_object(env, "cream_cheese_1", "akita_black_bowl_1")


def place_cheese_expert(env, reaching: ReachingModule, reset_rot) -> dict:
    """Pick cheese and put it in the bowl through OSC.  Not a training segment."""
    out = {"ok": False, "steps": []}
    reach = plan_execute(env, reaching, CHEESE, reset_rot, gripper=-1.0,
                         stage_id="cheese_to_bowl")
    out["steps"].append({"id": "reach_cheese", "ok": bool(reach.get("ok")),
                         "reason": reach.get("reason")})
    if not reach.get("ok"):
        out["reason"] = "cheese_reach_failed"
        return out
    servo_offset(env, dpos=[0.0, 0.0, -0.070], gripper=-1.0, steps=18,
                 record=False, source="expert_osc", phase="cheese_descend")
    osc_repeat(env, [0, 0, 0, 0, 0, 0, 1.0], 22, record=False,
               source="expert_osc", phase="cheese_close")
    servo_offset(env, dpos=[0.0, 0.0, 0.090], gripper=1.0, steps=20,
                 record=False, source="expert_osc", phase="cheese_lift")
    reach_bowl = plan_execute(env, reaching, BOWL, reset_rot, gripper=1.0,
                              stage_id="bowl_to_stove",
                              extra_bodies=("cream_cheese_1_main",))
    out["steps"].append({"id": "carry_to_bowl", "ok": bool(reach_bowl.get("ok")),
                         "reason": reach_bowl.get("reason")})
    if not reach_bowl.get("ok"):
        out["reason"] = "cheese_carry_failed"
        return out
    servo_offset(env, dpos=[0.0, 0.0, -0.045], gripper=1.0, steps=14,
                 record=False, source="expert_osc", phase="cheese_insert")
    osc_repeat(env, [0, 0, 0, 0, 0, 0, -1.0], 18, record=False,
               source="expert_osc", phase="cheese_release")
    servo_offset(env, dpos=[0.0, 0.0, 0.080], gripper=-1.0, steps=16,
                 record=False, source="expert_osc", phase="cheese_retreat")
    atom = cheese_in_bowl(env)
    out["atom"] = {k: atom.get(k) for k in
                   ("passed", "available", "xy_distance_m", "contact", "z_order_ok")}
    out["ok"] = bool(atom.get("passed"))
    if not out["ok"]:
        out["reason"] = "cheese_not_in_bowl_after_physical_place"
    return out


def grasp_bowl_expert(env, *, perturbation: dict, recorder: FrameRecorder,
                      rest_z: float, require_cheese: bool) -> dict:
    """Aim / close / lift / hold from the connector endpoint.  Recorded."""
    axis = perturbation.get("rim_offset_axis")
    sign = float(perturbation.get("rim_offset_sign") or 0)
    hover = float(perturbation.get("hover_z_delta_m") or 0.0)
    radius = bowl_radius_xy(env)
    rim = 0.55 * radius
    dx = dy = 0.0
    if axis == "x":
        dx = sign * rim
    elif axis == "y":
        dy = sign * rim
    source = "expert_osc"
    tracker = grasp_mod.GraspConfirmTracker(rest_z=rest_z)
    kw = dict(recorder=recorder, source=source, record=True, tracker=tracker)
    if abs(hover) > 1e-6:
        servo_offset(env, dpos=[0.0, 0.0, hover], gripper=-1.0, steps=8,
                     phase="takeover_hover", **kw)
    if abs(dx) > 1e-6 or abs(dy) > 1e-6:
        servo_offset(env, dpos=[dx, dy, 0.0], gripper=-1.0, steps=12,
                     phase="aim_rim", **kw)
    servo_offset(env, dpos=[0.0, 0.0, -0.075], gripper=-1.0, steps=20,
                 phase="descend", **kw)
    osc_repeat(env, [0, 0, 0, 0, 0, 0, 1.0], 24, phase="close", **kw)
    servo_offset(env, dpos=[0.0, 0.0, 0.050], gripper=1.0, steps=16,
                 phase="lift", **kw)
    osc_repeat(env, [0, 0, 0, 0, 0, 0, 1.0], 10, phase="hold", **kw)
    bowl_z = goals.body_pos(env, "akita_black_bowl_1")
    lifted = None if bowl_z is None else float(bowl_z[2]) >= float(rest_z) + 0.008
    contacts = grasp_mod.bowl_contact_pairs(env)
    payload = goals.payload_state(env)
    finger = bool(contacts.get("finger_bowl_from_pairs"))
    table = contacts.get("bowl_table_contact")
    cheese_ok = True
    if require_cheese:
        cheese_ok = bool(payload.get("contact")) and (
            payload.get("xy_offset_m") is not None
            and float(payload["xy_offset_m"]) <= 0.030)
    phases = {row["phase"] for row in recorder.frames}
    has_skill = {"descend", "close", "lift", "hold"} <= phases
    valid = bool(lifted and finger and table is False and cheese_ok
                 and has_skill and len(recorder.frames) >= 8)
    confirmed = bool(tracker.confirmed_at)
    return {
        "ok": valid,
        "grasp_confirmed": confirmed,
        "bowl_lifted_8mm": lifted,
        "finger_bowl_contact": finger,
        "bowl_table_contact": table,
        "cheese_retained": cheese_ok if require_cheese else None,
        "confirm_ever": confirmed,
        "contact_streak_max": max((h.get("contact_streak") or 0)
                                  for h in tracker.history) if tracker.history else 0,
        "n_frames": len(recorder.frames),
        "phases": sorted(phases),
        "cut_rationale": ("segment starts at/near connector takeover; covers "
                          "aim/close/lift/hold; cheese prep and connector "
                          "transport are excluded from labels"),
    }


def run_attempt(env, *, reaching: ReachingModule, slot: dict,
                perturbations: dict) -> dict:
    recorder = FrameRecorder()
    reset_rot = reset_reference_rot(env)
    rest_z = float(goals.body_pos(env, "akita_black_bowl_1")[2])
    contents = slot["bowl_contents"]
    pert = dict(perturbations[slot["perturbation"]])
    prep = {"ok": True, "skipped": True}
    if contents == "cheese":
        prep = place_cheese_expert(env, reaching, reset_rot)
        if not prep.get("ok"):
            return {
                "ok": False,
                "reason": prep.get("reason") or "cheese_prep_failed",
                "prep": prep,
                "valid_training_segment": False,
                "bowl_contents": contents,
                "n_frames": 0,
            }
    reach = plan_execute(env, reaching, BOWL, reset_rot, gripper=-1.0,
                         stage_id="bowl_to_stove")
    if not reach.get("ok"):
        return {
            "ok": False,
            "reason": "bowl_connector_failed",
            "prep": prep,
            "connector": {k: reach.get(k) for k in ("ok", "reason")},
            "valid_training_segment": False,
            "bowl_contents": contents,
            "n_frames": 0,
        }
    grasp = grasp_bowl_expert(env, perturbation=pert, recorder=recorder,
                              rest_z=rest_z, require_cheese=(contents == "cheese"))
    valid = bool(grasp.get("ok") and recorder.frames)
    return {
        "ok": valid,
        "reason": None if valid else "grasp_failed",
        "prep": prep,
        "connector": {"ok": True},
        "grasp": grasp,
        "valid_training_segment": valid,
        "bowl_contents": contents,
        "n_frames": len(recorder.frames),
        "frames": recorder.frames,
        "rest_z": rest_z,
        "perturbation": pert,
        "skill_prompt": SKILL_PROMPT,
    }

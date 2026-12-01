"""Objects, approach poses and the LiLo-inspired reaching module.

LiLo-VLA (arXiv 2602.21531v1, code ``YY-GX/LiLo-VLA`` @
``64aa29d77f5457afb3d1642cfc84534dc1e81fad``) splits transport from
interaction: a Reaching Module moves the arm to a pose expressed in the target
object's frame, then an object-centric interaction policy performs the skill.

What this file borrows (and what it does not)
---------------------------------------------
Borrowed (mechanism, re-implemented here, not imported):

* the *idea* of an approach pose generated in the target object's reference
  frame, from which the policy takes over;
* free-space planning against the real scene before every skill, not only once;
* declaring the planner's ground truth as oracle.

Not borrowed: LiLo's learned reaching policy, its openvla-oft interaction
policy, its recovery loop, its training data.  This module plans with MuJoCo and
executes with the existing OSC controller; the VLA stays frozen and untouched.

The approach pose is a *geometric* construction, stated explicitly so nobody
mistakes it for a learned pose:

    grasp point  = object body origin + R_obj @ [0, 0, h]
    approach     = grasp point + R_obj @ [0, 0, clearance]
    orientation  = R_reset rotated about world z by the object's yaw

with ``h`` and ``clearance`` frozen in the plan document.  For every object in
this suite the bodies are upright, so the construction reduces to a top-down
approach; the rotation is still expressed through the object's own rotation so
the code does the right thing if a body is not upright.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .motion import (
    CLEARANCE_M,
    CollisionModel,
    ShadowModel,
    execute_joint_path,
    plan_to_pose,
)
from .boundary import CANDIDATE, contact_policy

#: Approach heights, frozen before the run (metres above the object origin).
APPROACH_CLEARANCE_M = 0.115
#: Grasp height above the object origin for a top grasp, per object class.
GRASP_OFFSET_M = {
    "cream_cheese": 0.045,
    "akita_black_bowl": 0.040,
    "flat_stove_button": 0.022,
}
#: Below this height difference the object counts as upright and the approach
#: axis is world z; above it the object frame is used as-is.
UPRIGHT_EPS = 1e-9


def yaw_of(rot: np.ndarray) -> float:
    return float(math.atan2(rot[1, 0], rot[0, 0]))


def rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.asarray([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


@dataclass(frozen=True)
class TargetObject:
    """One planned target: the name the plan declares, and what it means."""

    name: str            # e.g. "cream_cheese_1"
    body: str            # e.g. "cream_cheese_1_main"
    kind: str            # "cream_cheese" | "akita_black_bowl" | "flat_stove_button"
    role: str            # human-readable role in the chain


def approach_pose(shadow: ShadowModel, target: TargetObject, *,
                  reset_rot: np.ndarray, clearance: float = APPROACH_CLEARANCE_M,
                  grasp_offset: float | None = None,
                  offset_local: list[float] | None = None,
                  tcp_rot_local: list[float] | None = None,
                  takeover: dict | None = None) -> dict:
    """Approach pose in the target object's frame (see the module docstring).

    Two constructions exist and the verdict records which one ran:

    ``geometric_candidate``  the declared ``grasp_offset + clearance`` above the
        object origin.  This is geometry, not evidence: it says the arm *can*
        stand there, never that the frozen policy *works* from there.
    ``evidence_grasp_entry``  ``offset_local`` (and, when supplied,
        ``tcp_rot_local``) is measured on a recorded successful trajectory in the
        target's own frame.  It is still labelled candidate, because a fresh
        policy call at that pose does not inherit the recorded rollout's chunk
        history.

    The orientation is deliberately *not* re-synthesised from the object yaw:
    a measured entry pose is a full 6-DoF pose, and asking the wrist for a
    top-down rotation it never held made IK report a reachable pose as
    unreachable.
    """
    pose = shadow.body_pose(target.body)
    if pose is None:
        return {"available": False, "reason": f"body {target.body!r} not in the model",
                "target": target.name}
    pos, rot = pose
    rot = np.asarray(rot, dtype=np.float64)
    offset = GRASP_OFFSET_M.get(target.kind, 0.03) if grasp_offset is None else grasp_offset
    rotation_mode = None
    if offset_local is not None:
        local = np.asarray(offset_local, dtype=np.float64).reshape(3)
        approach_point = np.asarray(pos, dtype=np.float64) + rot @ local
        grasp_point = approach_point
        if tcp_rot_local is not None:
            target_rot = rot @ np.asarray(tcp_rot_local, dtype=np.float64).reshape(3, 3)
            rotation_mode = "recorded_tcp_rotation_in_object_frame"
        else:
            target_rot = None
            rotation_mode = "yaw_quantised_top_down (no recorded rotation declared)"
        construction = {
            "mode": "evidence_grasp_entry",
            "offset_local_m": [float(v) for v in local],
            "offset_local_norm_m": float(np.linalg.norm(local)),
            "rotation_mode": rotation_mode,
            "note": ("grasp point and approach point coincide: the recorded pose is "
                     "the measured grasp entry, not a hand-made clearance above it"),
        }
    else:
        # The object's own up axis is column 2 of its rotation.
        up = rot[:, 2]
        up = up / max(float(np.linalg.norm(up)), 1e-9)
        grasp_point = np.asarray(pos, dtype=np.float64) + up * float(offset)
        approach_point = grasp_point + up * float(clearance)
        local = None
        target_rot = None
        rotation_mode = "yaw_quantised_top_down"
        construction = {
            "mode": "geometric_candidate",
            "grasp_offset_m": float(offset),
            "approach_clearance_m": float(clearance),
            "rotation_mode": rotation_mode,
            "note": ("geometric construction only: reachability, not evidence that the "
                     "frozen full-task policy works from this pose"),
        }
    if target_rot is None:
        yaw = yaw_of(rot)
        # quantise to the nearest 90 degrees so the gripper never asks for a wrist
        # flip that the 7-DoF arm cannot follow from a top-down pose
        yaw = round(yaw / (math.pi / 2.0)) * (math.pi / 2.0)
        target_rot = rot_z(yaw) @ np.asarray(reset_rot, dtype=np.float64)
    object_yaw = round(yaw_of(rot), 6)
    declared = dict(takeover or {})
    geometric_approach = np.asarray(approach_point, dtype=np.float64).reshape(3).copy()
    xy_world = declared.get("approach_xy_world_offset_m")
    if xy_world is not None:
        if offset_local is not None:
            return {"available": False,
                    "reason": "approach_xy_world_offset_m cannot be combined with offset_local_m",
                    "target": target.name}
        xy = np.asarray(xy_world, dtype=np.float64).reshape(-1)
        if xy.shape != (2,) or not np.all(np.isfinite(xy)):
            return {"available": False,
                    "reason": "approach_xy_world_offset_m must be a finite 2-vector",
                    "target": target.name}
        if tcp_rot_local is not None:
            return {"available": False,
                    "reason": "xy-only patch refuses a simultaneous rotation override",
                    "target": target.name}
        approach_point = geometric_approach.copy()
        approach_point[0] = float(pos[0]) + float(xy[0])
        approach_point[1] = float(pos[1]) + float(xy[1])
        construction = dict(construction)
        construction["xy_world_offset_m"] = [float(xy[0]), float(xy[1])]
        construction["xy_frame"] = "world"
        construction["height_unchanged"] = True
        construction["rotation_unchanged"] = True
        construction["geometric_approach_pos"] = [float(v) for v in geometric_approach]
        construction["patched_approach_pos"] = [float(v) for v in approach_point]
        construction["delta_from_geometric_m"] = [
            float(approach_point[0] - geometric_approach[0]),
            float(approach_point[1] - geometric_approach[1]),
            float(approach_point[2] - geometric_approach[2]),
        ]
        construction["note"] = (
            "geometric height and yaw-quantised rotation kept; only world x/y of "
            "the approach point is replaced. This is not a bowl-local offset."
        )
    level = "candidate"
    if declared.get("mode") not in (None, ""):
        level = str(declared.get("mode"))
    return {
        "available": True,
        "target": target.name,
        "kind": target.kind,
        "role": target.role,
        "status": (declared.get("status") or CANDIDATE),
        "declared_mode": level,
        "construction": construction,
        "object_pos": [float(v) for v in pos],
        "object_rot": [float(v) for v in rot.reshape(-1)],
        "object_up_axis": [float(v) for v in rot[:, 2]],
        "object_yaw_rad": object_yaw,
        "grasp_point": [float(v) for v in grasp_point],
        "approach_pos": [float(v) for v in approach_point],
        "approach_rot": [float(v) for v in np.asarray(target_rot).reshape(-1)],
        "frame": "object_frame",
        "built_by": ("evidence_grasp_entry" if offset_local is not None
                     else "geometric_top_down_in_object_frame"),
        "pinned_orientation_from_evidence": bool(tcp_rot_local is not None and offset_local is not None),
        "oracle": True,
        "evidence": declared.get("evidence"),
        "policy_basin_evidence": bool(declared.get("policy_basin_evidence", False)),
        "source_state_evidence": bool(declared.get("source_state_evidence", False)),
        "not_proof_of": ["policy_success_from_this_pose", "in_distribution_start"],
    }


class ReachingModule:
    """LiLo-inspired free-space reach: plan, then execute through OSC."""

    def __init__(self, env, *, max_steps: int = 320, time_limit_s: float = 12.0,
                 max_nodes: int = 2600, seed: int = 0,
                 start_joint_limit: float = 0.85,
                 tcp_tol_m: float = 0.010, rot_tol_rad: float = 0.100,
                 clearance: float = APPROACH_CLEARANCE_M,
                 corridor_clearance_m: float = CLEARANCE_M,
                 terminal_zone_m: float | None = None,
                 final_settle_steps: int = 0,
                 final_tol_m: float | None = None,
                 takeover: dict | None = None):
        self.env = env
        self.max_steps = int(max_steps)
        self.time_limit_s = float(time_limit_s)
        self.max_nodes = int(max_nodes)
        self.rng = np.random.default_rng(int(seed))
        self.start_joint_limit = float(start_joint_limit)
        self.tcp_tol_m = float(tcp_tol_m)
        self.rot_tol_rad = float(rot_tol_rad)
        self.clearance = float(clearance)
        #: Free-space margin used *outside* the terminal zone.  Declared per plan.
        self.corridor_clearance_m = float(corridor_clearance_m)
        #: TCP radius of the terminal zone, inside which the declared contact
        #: policy governs.  Defaults to the arrival tolerance when not declared.
        self.terminal_zone_m = float(tcp_tol_m if terminal_zone_m is None
                                     else terminal_zone_m)
        #: Extra steps allowed to close the last waypoint's residual, and the
        #: residual that counts as settled.  Declared by the plan.
        self.final_settle_steps = int(final_settle_steps)
        self.final_tol_m = None if final_tol_m is None else float(final_tol_m)
        #: Declared takeover construction from the plan.  ``None`` means the
        #: geometric candidate; anything else is copied into the plan evidence.
        self.takeover = dict(takeover or {})
        per_stage = self.takeover.get("per_stage") or {}
        self.per_stage = dict(per_stage)

    def takeover_for(self, stage_id: str | None) -> dict:
        """The declaration that applies to one stage, defaults folded in."""
        merged = {k: v for k, v in self.takeover.items() if k != "per_stage"}
        merged.update(self.per_stage.get(str(stage_id)) or {})
        return merged

    # -- planning ------------------------------------------------------
    def plan(self, target: TargetObject, *, reset_rot: np.ndarray,
             stage_id: str | None = None) -> dict:
        shadow = self.env.shadow()
        declaration = self.takeover_for(stage_id) if self.takeover else {}
        grasp_body = declaration.get("grasp_body")
        collision = self.env.collision_model(grasp_body=grasp_body,
                                             clearance=self.corridor_clearance_m)
        pose = approach_pose(shadow, target, reset_rot=reset_rot,
                             clearance=float(declaration.get("clearance_m", self.clearance)),
                             offset_local=declaration.get("offset_local_m"),
                             tcp_rot_local=declaration.get("tcp_rot_local"),
                             takeover=declaration)
        if not pose["available"]:
            return {"ok": False, "reason": "approach_pose_unavailable", "approach": pose}
        # The arrival pose is a grasp: judge it with the stage's declared contact
        # policy, not with the free-space clearance.  The terminal zone is the
        # connector's own declared approach radius (``terminal_zone_m``); only the
        # final approach into the gap between the object and its neighbours is
        # judged by contact, everything before it by the free-space margin.
        stage_policy = contact_policy(stage_id)
        seeds = []
        if declaration.get("ik_seed_q") is not None:
            seeds.append(declaration["ik_seed_q"])
        result = plan_to_pose(collision, pose["approach_pos"], pose["approach_rot"],
                              seeds=seeds, rng=self.rng,
                              time_limit_s=self.time_limit_s, max_nodes=self.max_nodes,
                              terminal_policy=stage_policy,
                              terminal_zone_m=self.terminal_zone_m,
                              reference_path=declaration.get("reference_joint_path"),
                              goal_pos_tol_m=self.tcp_tol_m,
                              goal_rot_tol_rad=self.rot_tol_rad,
                              min_free_clearance_m=0.010)
        result["approach"] = pose
        result["takeover_declaration"] = declaration
        result["terminal_policy"] = {"id": stage_policy.get("id"),
                                     "policy": stage_policy,
                                     "zone_m": self.terminal_zone_m,
                                     "why": ("the arrival pose is a grasp; the declared "
                                             "expected pairs (object, support table) are "
                                             "allowed there and nowhere else")}
        result["collision_stats"] = {"checks": collision.checks,
                                     "contacts": collision.contact_checks,
                                     "distances": collision.distance_checks,
                                     "clearance_m": collision.clearance,
                                     "grasp_body": collision.grasp_body,
                                     "insertion_exclusions": collision.insertion_exclusions}
        return result

    # -- execution -----------------------------------------------------
    def execute(self, plan: dict, *, gripper: float = 1.0, log=None) -> dict:
        if not plan.get("ok"):
            return {"ok": False, "reason": "no_plan", "plan_ok": False}
        approach = plan.get("approach") or {}
        # One entry contract for every planner.  The question "is the arm at the
        # pose this skill was asked for" is not answered differently because the
        # joints came from a reused reference path or from a Cartesian path; the
        # path-end question is recorded next to it, not used in its place.
        run = execute_joint_path(self.env, plan["path"], gripper=gripper,
                                max_steps=self.max_steps, log=log,
                                tcp_tol_m=self.tcp_tol_m, rot_tol_rad=self.rot_tol_rad,
                                final_settle_steps=self.final_settle_steps,
                                final_tol_m=self.final_tol_m,
                                task_pos=approach.get("approach_pos"),
                                task_rot=approach.get("approach_rot"))
        run["entry_contract"] = {
            "id": "task_pose",
            "applies_to_planner": plan.get("planner"),
            "pos_tol_m": float(self.tcp_tol_m),
            "rot_tol_rad": float(self.rot_tol_rad),
            "planned_end_task_pos_error_m": run.get("planned_end_task_pos_error_m"),
            "planned_end_task_rot_error_rad": run.get("planned_end_task_rot_error_rad"),
            "actual_task_pos_error_m": run.get("task_pos_error_m"),
            "actual_task_rot_error_rad": run.get("task_rot_error_rad"),
            "reached_path_end": run.get("reached_path_end"),
            "reached_task_target": run.get("reached_task_target"),
            "path_type_is_not_an_exemption": True,
        }
        # Re-check what actually happened, not what was planned.  The same
        # declared grasp target is excluded here, so the executed-path check
        # asks the same question the plan asked.
        collision = self.env.collision_model(
            grasp_body=(plan.get("takeover_declaration") or {}).get("grasp_body"),
            clearance=self.corridor_clearance_m)
        realised = []
        for q in run["trajectory"]:
            realised.append(np.asarray(q, dtype=np.float64))
        stage_policy = (plan.get("terminal_policy") or {}).get("policy")
        zone_m = (plan.get("terminal_policy") or {}).get("zone_m")
        actual_check = collision.check_path(realised, policy=stage_policy,
                                            zone_m=zone_m) if realised else {
            "ok": None, "n_points": 0, "reason": "no_trajectory"}
        run["actual_path_check"] = actual_check
        run["servo_ok"] = bool(run.get("ok"))
        # A run that reached the pose through a colliding trajectory is a failure,
        # and the reason has to say so rather than leaving the servo's "ok" claim.
        if not bool((actual_check or {}).get("ok", True)):
            run["ok"] = False
            run["reason"] = "executed_path_in_collision"
        run["planner"] = plan.get("planner")
        run["planned_path_check"] = plan.get("path_check")
        run["terminal_policy"] = plan.get("terminal_policy")
        run["planned_waypoints"] = len(plan.get("path") or [])
        return run

    def reach(self, target: TargetObject, *, reset_rot: np.ndarray,
              gripper: float = 1.0, log=None, stage_id: str | None = None) -> dict:
        """Plan and execute one reach; returns the whole evidence bundle."""
        plan = self.plan(target, reset_rot=reset_rot, stage_id=stage_id)
        if not plan.get("ok"):
            return {"ok": False, "stage": "plan", "reason": plan.get("reason"),
                    "plan": {k: v for k, v in plan.items() if k != "path"}}
        run = self.execute(plan, gripper=gripper, log=log)
        run["approach"] = plan["approach"]
        run["plan"] = {k: v for k, v in plan.items() if k != "path"}
        run["ok"] = bool(run.get("ok") and (run.get("actual_path_check") or {}).get("ok", True))
        return run


def reset_reference_rot(env) -> np.ndarray:
    """The post-reset TCP orientation: the declared top-down grasp orientation.

    Read from the live state at reset, so it is a measurement, not a constant.
    """
    _, rot = env.tcp_pose()
    return np.asarray(rot, dtype=np.float64)


__all__ = ["APPROACH_CLEARANCE_M", "GRASP_OFFSET_M", "ReachingModule", "TargetObject",
           "approach_pose", "reset_reference_rot", "rot_z", "yaw_of", "CLEARANCE_M"]

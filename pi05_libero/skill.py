"""SkillSpec and the declared predicates of the two-stage plan.

The plan is a fixed structured JSON document (``configs/pi05_plan_*.json``):
stage 1 instruction, stage 2 instruction, the object names, the completion
predicates, the prior objective that must survive, the candidate takeover
conditions, the action limits and the stop reasons.  No language model chooses
any of it at run time.

Honesty rules encoded here, not in prose:

* A predicate reports ``passed``, ``failed`` or ``unavailable``.  ``unavailable``
  is never treated as a pass — the caller stops and names the missing evidence.
* Every predicate carries its own ``status`` copied from the plan
  (``native``, ``declared_unverified``, ...), so a reader cannot mistake the
  drawer-opening check for a LIBERO goal atom.
* Takeover conditions are ``candidate_not_verified``: passing one means "this
  rollout was allowed to start", never "the policy is reliable here".
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

PASSED = "passed"
FAILED = "failed"
UNAVAILABLE = "unavailable"


def _row(pid: str, kind: str, status: str, passed: bool | None, observed: Any,
         threshold: Any, note: str = "") -> dict:
    if passed is None:
        verdict = UNAVAILABLE
    else:
        verdict = PASSED if passed else FAILED
    return {"id": pid, "kind": kind, "status": status, "verdict": verdict,
            "passed": passed, "observed": observed, "threshold": threshold, "note": note}


def in_region_box(geometry: dict, point) -> dict:
    """LIBERO's ``SiteObject.in_box``, reproduced line for line.

    Source: ``libero/libero/envs/objects/site_object.py``::

        total_size = np.abs(this_mat @ self.size)
        ub = this_position + total_size
        lb = this_position - total_size
        lb[2] -= 0.01
        return np.all(other_position > lb) and np.all(other_position < ub)

    No tolerance is added, no axis is swapped and the 1 cm floor allowance is
    kept, because changing any of them would make this a different predicate
    than the one LIBERO's own goal check uses.  ``scripts/probe_libero_task.py``
    compares this function against the live region instance on a grid.
    """
    if not geometry or geometry.get("size") is None or geometry.get("mat") is None:
        return {"available": False, "inside": None, "reason": "site_geometry_missing"}
    mat = np.asarray(geometry["mat"], dtype=np.float64).reshape(3, 3)
    size = np.asarray(geometry["size"], dtype=np.float64).reshape(-1)[:3]
    centre = np.asarray(geometry.get("xyz"), dtype=np.float64).reshape(-1)[:3]
    value = np.asarray(point, dtype=np.float64).reshape(-1)[:3]
    total = np.abs(mat @ size)
    upper = centre + total
    lower = centre - total
    lower[2] -= 0.01
    inside = bool(np.all(value > lower) and np.all(value < upper))
    return {"available": True, "inside": inside,
            "lower": [float(x) for x in lower], "upper": [float(x) for x in upper],
            "half_size": [float(x) for x in size]}


def object_position(snapshot: dict, name: str) -> tuple[list[float] | None, str | None]:
    """World position of an object's root body, in the order LIBERO reads it.

    LIBERO evaluates ``In``/``On`` on ``sim.data.body_xpos[obj_body_id[name]]``,
    i.e. the object's *root* body (``<name>_main``), so that name wins if it is
    present.  The observation-derived ``sim.objects`` entry is only a fallback,
    and the source actually used is always reported next to the number.
    """
    poses = snapshot.get("named_poses") or {}
    bodies = poses.get("bodies") or {}
    for key in (f"{name}_main", name):
        if key in bodies:
            return [float(x) for x in np.asarray(bodies[key]).reshape(-1)[:3]], f"bodies[{key}]"
    objects = ((poses.get("sim") or {}).get("objects")) or {}
    row = objects.get(name)
    if isinstance(row, dict) and row.get("pos") is not None:
        return ([float(x) for x in np.asarray(row["pos"]).reshape(-1)[:3]],
                f"sim.objects[{name}]")
    return None, None


def region_atom(snapshot: dict, *, site: str, obj: str) -> dict:
    """One LIBERO goal atom ``(In <obj> <site>)`` from ground-truth poses.

    ``In`` for a site is ``check_contact`` (always true for sites) and
    ``check_contain`` (``in_box``), so the atom reduces to box containment —
    exactly what ``SiteObjectState.check_contain`` computes.
    """
    poses = snapshot.get("named_poses") or {}
    sites = poses.get("sites") or {}
    geometry = (poses.get("site_geometry") or {}).get(site)
    position, source = object_position(snapshot, obj)
    out = {"site": site, "object": obj, "object_position": position,
           "object_position_source": source, "site_position": sites.get(site)}
    if position is None:
        return {**out, "available": False, "inside": None, "reason": "object_position_missing"}
    if geometry is None:
        return {**out, "available": False, "inside": None, "reason": "site_geometry_missing"}
    geo = dict(geometry)
    if geo.get("xyz") is None:
        geo["xyz"] = sites.get(site)
    reading = in_region_box(geo, position)
    return {**out, **reading, "predicate": "In", "evidence": "mujoco_ground_truth_poses"}


def site_displacement(snapshot: dict, *, site: str, baseline: list[float] | None) -> dict:
    """Euclidean displacement of a named site from its post-reset position."""
    sites = (snapshot.get("named_poses") or {}).get("sites") or {}
    if site not in sites or baseline is None:
        return {"available": False, "site": site,
                "reason": "site_missing" if site not in sites else "baseline_missing"}
    now = np.asarray(sites[site], dtype=np.float64).reshape(-1)[:3]
    was = np.asarray(baseline, dtype=np.float64).reshape(-1)[:3]
    return {"available": True, "site": site, "displacement_m": float(np.linalg.norm(now - was)),
            "now": [float(x) for x in now], "baseline": [float(x) for x in was]}


def eval_stage_goal(goal: dict, *, snapshot: dict, raw_obs: dict | None,
                    baseline: dict, native: dict | None) -> dict:
    """Evaluate one declared stage goal.  Never invents a pass."""
    kind = str(goal.get("kind") or "")
    status = str(goal.get("status") or "declared_unverified")
    gid = str(goal.get("id") or kind or "goal")
    if kind == "native":
        if native is None:
            return _row(gid, kind, status, None, None, True, "native signal was not read")
        value = bool(native.get("native_goal"))
        return _row(gid, kind, status, value, value, True,
                    "LIBERO's own success latch (env.native_goal)")
    if kind == "region_atom":
        reading = region_atom(snapshot, site=str(goal["site"]), obj=str(goal["object"]))
        if not reading.get("available"):
            return _row(gid, kind, status, None, reading, None,
                        "region site or object root-body position not readable")
        return _row(gid, kind, status, bool(reading["inside"]), reading, None,
                    f"LIBERO goal atom ({goal.get('predicate', 'In')} "
                    f"{goal['object']} {goal['site']}) evaluated from ground-truth poses")
    if kind == "site_displacement":
        reading = site_displacement(snapshot, site=str(goal["site"]),
                                    baseline=baseline.get(str(goal["site"])))
        minimum = float(goal.get("min_m", 0.05))
        if not reading.get("available"):
            return _row(gid, kind, status, None, reading, minimum,
                        "site position not readable from env.state_snapshot")
        return _row(gid, kind, status, bool(reading["displacement_m"] >= minimum),
                    round(reading["displacement_m"], 6), minimum,
                    "structural predicate, not a LIBERO goal atom")
    if kind == "gripper_open":
        if raw_obs is None:
            return _row(gid, kind, status, None, None, goal.get("min_m"), "no observation")
        opening = float(np.sum(np.abs(np.asarray(raw_obs["robot0_gripper_qpos"],
                                                 dtype=np.float64).reshape(-1)[:2])))
        minimum = float(goal.get("min_m", 0.02))
        return _row(gid, kind, status, bool(opening >= minimum), round(opening, 6), minimum,
                    "achieved finger separation read from the env observation")
    return _row(gid, kind, status, None, None, None, f"unknown predicate kind {kind!r}")


@dataclass(frozen=True)
class StageSpec:
    id: str
    instruction: str
    goal: dict
    max_actions: int
    max_generations: int

    @classmethod
    def from_doc(cls, doc: dict) -> "StageSpec":
        return cls(id=str(doc["id"]), instruction=str(doc["instruction"]),
                   goal=dict(doc["goal"]), max_actions=int(doc["max_actions"]),
                   max_generations=int(doc["max_generations"]))


@dataclass(frozen=True)
class SkillSpec:
    plan_id: str
    suite: str
    task: int
    language: str
    language_source: str
    target_object: str
    recipient_object: str
    stages: tuple[StageSpec, ...]
    prior_objective: dict
    takeover: tuple[dict, ...]
    connector: dict
    limits: dict
    stop_reasons: tuple[str, ...]
    source_path: str
    raw: dict = field(default_factory=dict, repr=False)

    # ---- loading -------------------------------------------------------
    @classmethod
    def load(cls, path: str | Path) -> "SkillSpec":
        doc = json.loads(Path(path).read_text())
        task = doc["task"]
        stages = tuple(StageSpec.from_doc(item) for item in doc["stages"])
        if len(stages) != 2:
            raise ValueError(f"the structured plan must declare exactly 2 stages, got {len(stages)}")
        ids = [item.id for item in stages]
        if len(set(ids)) != len(ids):
            raise ValueError(f"stage ids must be unique, got {ids}")
        return cls(plan_id=str(doc["plan_id"]), suite=str(task["suite"]), task=int(task["task"]),
                   language=str(task["language"]), language_source=str(task["language_source"]),
                   target_object=str(doc["objects"]["target"]),
                   recipient_object=str(doc["objects"]["recipient"]),
                   stages=stages, prior_objective=dict(doc["prior_objective"]),
                   takeover=tuple(doc["candidate_takeover_conditions"]),
                   connector=dict(doc["connector"]), limits=dict(doc["action_limit"]),
                   stop_reasons=tuple(doc["stop_reasons"]),
                   source_path=str(Path(path).resolve()), raw=doc)

    # ---- stage accessors ----------------------------------------------
    @property
    def stage1(self) -> StageSpec:
        return self.stages[0]

    @property
    def stage2(self) -> StageSpec:
        return self.stages[1]

    def baseline(self, snapshot: dict) -> dict:
        """Positions a displacement predicate measures against (post-reset)."""
        sites = (snapshot.get("named_poses") or {}).get("sites") or {}
        needed = {str(self.stage1.goal.get("site")), str(self.prior_objective.get("site"))}
        return {name: [float(x) for x in np.asarray(sites[name]).reshape(-1)[:3]]
                for name in needed if name and name in sites}

    def describe(self) -> dict:
        return {
            "plan_id": self.plan_id,
            "suite": self.suite,
            "task": self.task,
            "language": self.language,
            "language_source": self.language_source,
            "target_object": self.target_object,
            "recipient_object": self.recipient_object,
            "stages": [{"id": s.id, "instruction": s.instruction,
                        "goal": {"kind": s.goal.get("kind"), "status": s.goal.get("status")},
                        "max_actions": s.max_actions, "max_generations": s.max_generations}
                       for s in self.stages],
            "prior_objective": self.prior_objective,
            "candidate_takeover_conditions": list(self.takeover),
            "connector": self.connector,
            "limits": self.limits,
            "stop_reasons": list(self.stop_reasons),
            "source_path": self.source_path,
        }


def eval_takeover(conditions: tuple[dict, ...] | list[dict], evidence: dict) -> dict:
    """Evaluate the candidate takeover conditions of the boundary protocol.

    Evidence keys, all produced by the chain itself:

    ``connector``      the MotionConnector result (converged, step deltas)
    ``prior_objective`` the prior-objective goal row
    ``raw_obs``        the observation the policy would start from
    """
    connector = evidence.get("connector") or {}
    prior = evidence.get("prior_objective") or {}
    raw_obs = evidence.get("raw_obs")
    rows = []
    for cond in conditions:
        cid = str(cond["id"])
        expr = str(cond.get("expr") or "")
        status = str(cond.get("status") or "candidate_not_verified")
        if cid == "connector_converged":
            limit = float(cond.get("max_m", 0.02))
            value = connector.get("final_distance_m")
            passed = None if value is None else bool(value <= limit)
            observed, threshold = value, limit
            note = "distance from the pre-grasp target at the end of the connector"
        elif cid == "handoff_delta_small":
            limit = float(cond.get("max_step_m", 0.05))
            value = connector.get("max_step_translation_m")
            passed = None if value is None else bool(value <= limit)
            observed, threshold = value, limit
            note = "largest single-step end-effector translation during the connector"
        elif cid == "prior_objective_held":
            passed = None if prior.get("passed") is None else bool(prior.get("passed"))
            observed = prior.get("observed")
            threshold = prior.get("threshold")
            note = "stage 2 is never started on a scene whose stage-1 objective was lost"
        elif cid == "gripper_open":
            minimum = float(cond.get("min_m", 0.02))
            if raw_obs is None:
                passed, observed = None, None
            else:
                observed = float(np.sum(np.abs(np.asarray(
                    raw_obs["robot0_gripper_qpos"], dtype=np.float64).reshape(-1)[:2])))
                passed = bool(observed >= minimum)
            threshold = minimum
            note = "achieved finger separation before the first stage-2 query"
        else:
            passed, observed, threshold = None, None, None
            note = f"condition {cid!r} has no implementation in this backend"
        verdict = UNAVAILABLE if passed is None else (PASSED if passed else FAILED)
        rows.append({"id": cid, "expr": expr, "status": status, "verdict": verdict,
                     "passed": passed, "observed": observed, "threshold": threshold,
                     "note": note})
    failed = [row["id"] for row in rows if row["verdict"] != PASSED]
    allowed = not failed
    reason = None
    if failed:
        reason = ("takeover_evidence_unavailable"
                  if any(row["verdict"] == UNAVAILABLE for row in rows)
                  else "takeover_conditions_not_met")
    return {"decision": "allow_policy_takeover" if allowed else "stop_before_policy",
            "allowed": allowed, "failed": failed, "stop_reason": reason,
            "checks": rows, "threshold_status": "candidate_not_verified"}


def eval_joint(goals: list[tuple[str, dict]], *, snapshot: dict, native: dict | None) -> dict:
    """The final conjunction: every declared atom now, plus LIBERO's own latch.

    ``env.native_goal`` is a *latch*: the env service sets it on the step LIBERO
    reported success and never clears it.  So "atoms now" and "latched" are two
    different facts, and a disagreement is reported as one of the two named
    anomalies instead of being averaged into a pass.
    """
    rows = []
    for gid, goal in goals:
        rows.append(eval_stage_goal(goal, snapshot=snapshot, raw_obs=None,
                                    baseline={}, native=None))
    passed_flags = [row["passed"] for row in rows]
    atoms_now = None if any(flag is None for flag in passed_flags) else all(passed_flags)
    latch = None if native is None else bool(native.get("native_goal"))
    anomaly = None
    if atoms_now is None:
        anomaly = "atom_evidence_unavailable"
    elif latch is None:
        anomaly = "native_latch_unreadable"
    elif atoms_now and not latch:
        anomaly = "latch_missing_while_atoms_hold"
    elif latch and not atoms_now:
        anomaly = "momentary_success_not_sustained"
    ok = bool(atoms_now) and latch is True
    return {
        "id": "joint",
        "atoms": rows,
        "atoms_now": atoms_now,
        "native_latched": latch,
        "agreement": anomaly is None,
        "anomaly": anomaly,
        "passed": ok,
        "verdict": PASSED if ok else (UNAVAILABLE if atoms_now is None else FAILED),
        "note": ("all declared atoms hold now and LIBERO latched its own success"
                 if ok else "see anomaly/latch fields; never folded into a pass"),
    }


__all__ = ["FAILED", "PASSED", "UNAVAILABLE", "SkillSpec", "StageSpec",
           "eval_joint", "eval_stage_goal", "eval_takeover", "in_region_box",
           "object_position", "region_atom", "site_displacement"]

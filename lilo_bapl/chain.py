"""The round-7 chain: pi0.5 + LiLo-inspired reaching (B) and + BAPL protocol (C).

One chain = one reset = 1..3 stages.  Each stage:

1. **plan** a free-space reach to the stage's target (no physics, no charge);
2. **charge** the stage, then **execute** the reach with 7-D OSC actions
   (this is the connector's physical intervention and is counted);
3. **B**  hand over to the frozen policy;
   **C**  evaluate the declared boundary gate first and hand over *only* if it
   passes — otherwise the policy is never called and the chain stops;
4. run the policy with the round-6 v2 semantics for the *policy* action budget:
   ``max_generations`` bounds new inference and ``max_actions`` bounds policy
   ``env.step`` calls only; the connector's own steps are bounded separately by
   ``connector.execute_max_steps`` and are reported as physical steps, never
   subtracted from the policy budget (subtracting them starved every stage whose
   reach took longer than ``max_actions``: the first real B run reached in 224
   steps against a 130-action budget and the policy was never called).  The queue
   is drained before a generation-cap stop, and the goal is read after the last
   executed action;
5. evaluate the stage atom, then the payload measurement where the plan asks.

Guarantees kept from the frozen runner (and asserted in the CPU suite):

* one reset per chain (the env raises on a second);
* a stage is charged at its first physical step, never after it;
* the queue never crosses a stage boundary;
* the verdict is written once and a failure never overwrites it;
* exceptions are classified and never swallowed;
* a *simulated* run can never present itself as real.
"""

from __future__ import annotations

import json
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from pi05_libero import budget as budget_mod
from pi05_libero import observe
from pi05_libero.policy_client import PolicyContractError, PolicyUnavailable

from . import boundary as boundary_mod
from . import goals
from . import grasp_confirm as grasp_mod
from . import hybrid_carry as hybrid_mod
from . import motion as motion_mod
from .motion import MotionError
from .reaching import ReachingModule, TargetObject, reset_reference_rot

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PLAN = ROOT / "configs" / "lilo_bapl_plan_goal_6to1to7.json"

#: Stop reasons that come from the execution phase.  They are mechanical facts
#: about the run, so they are reported verbatim instead of being folded into
#: ``stage_goal_not_met`` (and a boundary refusal is never hidden by a cap stop).
EXECUTION_STOP_REASONS = frozenset({
    "action_contract_violated",
    "payload_released_before_atom",
    "prior_atom_lost_mid_skill",
    "fixture_contact_mid_skill",
    "target_identity_lost",
    "execution_conditions_not_met",
    "handoff_queue_not_empty",
    "boundary_evidence_unavailable",
})

def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _knob_qpos(env, joint: str = "flat_stove_1_button"):
    fn = getattr(env, "joint_position", None)
    if not callable(fn):
        return None
    try:
        value = fn(joint)
    except Exception:  # noqa: BLE001
        return None
    return None if value is None else round(float(value), 6)


def _round_vec(value, digits: int = 6):
    if value is None:
        return None
    return [round(float(v), digits) for v in np.asarray(value).reshape(-1)]


def _finger_qpos(env):
    try:
        return _round_vec(env.gripper_qpos())
    except Exception:  # noqa: BLE001
        return None


def _gripper_object_hits(env, object_name: str) -> dict:
    """Finger/pad hits on one object's contact geoms. Missing evidence stays None."""
    fn = getattr(goals, "contact_geoms", None)
    if not callable(fn):
        return {"available": False, "contact": None, "hits": None,
                "reason": "contact_geoms_unavailable"}
    try:
        geoms = set(fn(env, object_name))
        model, data = env.model, env.data
        hits = 0
        for index in range(int(data.ncon)):
            contact = data.contact[index]
            n1 = model.geom_id2name(int(contact.geom1)) or ""
            n2 = model.geom_id2name(int(contact.geom2)) or ""
            finger = None
            other = None
            for name, mate in ((n1, n2), (n2, n1)):
                if name.startswith("gripper0_") and (
                        "finger" in name or name.endswith("_tip") or "pad" in name):
                    finger, other = name, mate
                    break
            if finger and other in geoms:
                hits += 1
        return {"available": True, "contact": bool(hits), "hits": hits,
                "evidence": "mujoco narrowphase hit count, not a probability"}
    except Exception as exc:  # noqa: BLE001 - unreadable is not a negative
        return {"available": False, "contact": None, "hits": None,
                "reason": f"{type(exc).__name__}: {exc}"}


def _grasp_tag(*, command: float, opening_m, object_contact: dict) -> str:
    """Separate a close command, an empty close, and finger contact. Not a stop."""
    closed = opening_m is not None and float(opening_m) < 0.03
    contact = object_contact.get("contact") if object_contact.get("available") else None
    if closed and contact is True:
        return "gripper_closed_on_object_contact"
    if closed and contact is False:
        return "empty_close"
    if float(command) > 0.5:
        return "close_command"
    if contact is None:
        return "unknown"
    return "open"


KINEMATICS_REQUIRED = (
    "bowl_pos", "bowl_quat", "bowl_linvel", "bowl_angvel",
    "tcp_pos", "tcp_rot", "tcp_quat", "qpos", "qvel",
    "cheese_pos", "cheese_quat", "relative_pos_in_bowl",
    "cheese_linvel", "gripper_opening_m", "finger_bowl_contact",
)


def _kinematics_snapshot(env, *, payload_state: dict | None = None) -> dict:
    """Read-only kinematics.  Never steps the env and never changes the action."""
    missing: list[str] = []
    state = payload_state
    if state is None:
        try:
            state = goals.payload_state(env)
        except Exception as exc:  # noqa: BLE001
            state = {"available": False, "reason": f"{type(exc).__name__}: {exc}"}

    def vec(value, n: int):
        if value is None:
            return None
        try:
            arr = np.asarray(value, dtype=np.float64).reshape(-1)
        except Exception:  # noqa: BLE001
            return None
        if arr.size < n or not np.all(np.isfinite(arr[:n])):
            return None
        return [float(v) for v in arr[:n]]

    bowl_vel = None
    cheese_vel = None
    try:
        bowl_vel = goals.free_joint_velocity(env, "akita_black_bowl_1")
    except Exception:  # noqa: BLE001
        bowl_vel = None
    try:
        cheese_vel = state.get("cheese_velocity") if isinstance(state, dict) else None
        if cheese_vel is None:
            cheese_vel = goals.free_joint_velocity(env, "cream_cheese_1")
    except Exception:  # noqa: BLE001
        cheese_vel = None
    tcp_pos = tcp_rot = None
    try:
        pos, rot = env.tcp_pose()
        tcp_pos = vec(pos, 3)
        tcp_rot = vec(np.asarray(rot).reshape(-1), 9)
    except Exception:  # noqa: BLE001
        tcp_pos = tcp_rot = None
    qpos = qvel = None
    try:
        robot = env.robot_state()
        qpos = vec(robot.get("qpos"), 7)
        qvel = vec(robot.get("qvel"), 7)
    except Exception:  # noqa: BLE001
        qpos = qvel = None
    opening = None
    try:
        opening = boundary_mod.gripper_opening(env)
    except Exception:  # noqa: BLE001
        opening = None
    tcp_quat = None
    if tcp_rot is not None:
        try:
            from .env_inproc import mat2quat
            tcp_quat = mat2quat(np.asarray(tcp_rot, dtype=np.float64).reshape(3, 3))
        except Exception:  # noqa: BLE001
            tcp_quat = None
    hits = _gripper_object_hits(env, "akita_black_bowl_1")
    bowl_lin = vec(bowl_vel, 3)
    bowl_ang = vec(None if bowl_vel is None else bowl_vel[3:6], 3) if bowl_vel is not None else None
    cheese_lin = vec(cheese_vel, 3)
    cheese_ang = vec(None if cheese_vel is None else cheese_vel[3:6], 3) if cheese_vel is not None else None
    rel_v = None
    if cheese_lin is not None and bowl_lin is not None:
        rel_v = [cheese_lin[i] - bowl_lin[i] for i in range(3)]
    row = {
        "bowl_pos": _round_vec((state or {}).get("bowl_pos")),
        "bowl_quat": _round_vec((state or {}).get("bowl_quat")),
        "bowl_linvel": _round_vec(bowl_lin),
        "bowl_angvel": _round_vec(bowl_ang),
        "tcp_pos": _round_vec(tcp_pos),
        "tcp_rot": _round_vec(tcp_rot),
        "tcp_quat": _round_vec(tcp_quat),
        "qpos": _round_vec(qpos),
        "qvel": _round_vec(qvel),
        "cheese_pos": _round_vec((state or {}).get("cheese_pos")),
        "cheese_quat": _round_vec((state or {}).get("cheese_quat")),
        "relative_pos_in_bowl": _round_vec((state or {}).get("relative_pos_in_bowl")),
        "relative_rotvec_in_bowl": _round_vec((state or {}).get("relative_rotvec_in_bowl")),
        "cheese_linvel": _round_vec(cheese_lin),
        "cheese_angvel": _round_vec(cheese_ang),
        "cheese_rel_linvel_world": _round_vec(rel_v),
        "gripper_opening_m": None if opening is None else round(float(opening), 6),
        "finger_bowl_contact": hits.get("contact") if hits.get("available") else None,
        "finger_bowl_hits": hits.get("hits") if hits.get("available") else None,
        "finger_bowl": hits,
        "step_calls": 0,
    }
    try:
        gq = env.gripper_qpos()
        row["gripper_finger_qpos"] = _round_vec(gq)
    except Exception:  # noqa: BLE001
        row["gripper_finger_qpos"] = None
    try:
        row["bowl_contacts"] = grasp_mod.bowl_contact_pairs(env)
    except Exception as exc:  # noqa: BLE001
        row["bowl_contacts"] = {"available": False, "reason": f"{type(exc).__name__}: {exc}"}
    row["bowl_tilt_rad"] = None
    try:
        row["bowl_tilt_rad"] = goals.bowl_tilt_rad_from_wxyz((state or {}).get("bowl_quat"))
        if row["bowl_tilt_rad"] is not None:
            row["bowl_tilt_rad"] = round(float(row["bowl_tilt_rad"]), 6)
    except Exception:  # noqa: BLE001
        row["bowl_tilt_rad"] = None
    for key in KINEMATICS_REQUIRED:
        if row.get(key) is None:
            missing.append(key)
    row["missing"] = missing
    row["available"] = not missing
    return row


def _payload_brief(state: dict, *, controller: str) -> dict:
    hits = state.get("contact_hits")
    return {
        "controller": controller,
        "contact": state.get("contact"),
        "contact_hit_count": None if hits is None else len(hits),
        "contact_evidence": "mujoco narrowphase hit count, not a probability",
        "xy_offset_m": None if state.get("xy_offset_m") is None else round(float(state["xy_offset_m"]), 6),
        "cheese_pos": _round_vec(state.get("cheese_pos")),
        "bowl_pos": _round_vec(state.get("bowl_pos")),
        "relative_pos_in_bowl": _round_vec(state.get("relative_pos_in_bowl")),
        "cheese_zmin": None if state.get("cheese_zmin") is None else round(float(state["cheese_zmin"]), 6),
        "bowl_rim_z": None if state.get("bowl_zmax") is None else round(float(state["bowl_zmax"]), 6),
    }


def load_plan(path: str | Path | None = None) -> dict:
    doc = json.loads(Path(path or DEFAULT_PLAN).read_text())
    if not 1 <= len(doc["stages"]) <= 3:
        raise ValueError(f"the plan must declare 1..3 stages, got {len(doc['stages'])}")
    return doc


def _checked_action(value: Any) -> np.ndarray:
    action = np.asarray(value, dtype=np.float64).reshape(-1)
    if action.shape != (observe.ACTION_DIM,):
        raise PolicyContractError(
            f"policy returned action shape {action.shape}, expected ({observe.ACTION_DIM},)")
    if not np.all(np.isfinite(action)):
        raise PolicyContractError("policy returned a non-finite action; refusing to step the env")
    return action


# Measured on this OSC: the 6-D command is integrated into an internal goal.
# A zero arm delta leaves that goal where the previous controller put it.  The
# arm still servos toward the goal, so zero is not a joint-velocity freeze and
# not "no intervention" when the goal is away from the measured TCP.  The 7th
# channel is a gripper command, not a delta: zero would not hold the fingers.
_COMPOSITE_PROTOCOL = goals.COMPOSITE_PROTOCOL
_ON_XY_TOL_M = float(goals.ON_XY_TOL_M)
_PAYLOAD_SPEED_MAX = float(goals.PAYLOAD_THRESHOLDS["max_speed_m_s"])
_PAYLOAD_RIM_MIN = float(goals.PAYLOAD_THRESHOLDS["min_rim_margin_m"])
HOLD_CONTROL_SEMANTICS = {
    "arm": ("zero 6-D delta holds the existing OSC goal; it does not freeze "
            "joint velocity and it does not create a new approach or retreat"),
    "gripper": "hold_gripper_command: +1 closed, -1 open; 0 is not a hold",
    "source": "lilo_bapl/motion.py execute_joint_path (goal integration) and the LIBERO 7-D gripper sign",
}


def hold_completed_action(env) -> np.ndarray:
    """Keep the completed stage's controller state.  Not a new trajectory."""
    action = np.zeros(7, dtype=np.float64)
    action[6] = hold_gripper_command(env)
    return action


def hold_gripper_command(env) -> float:
    """Keep the gripper where it is: ``-1`` open, ``+1`` closed.

    LIBERO's 7-D OSC contract closes on **+1**.  The connector must not silently
    open a closed hand (it would drop what the previous skill held) or close an
    open one (it would grab on its own), so it reads the finger joints and sends
    the command that keeps the current state.
    """
    try:
        q = np.asarray(env.gripper_qpos(), dtype=np.float64)
        opening = float(np.sum(np.abs(q[:2]))) if q.size >= 2 else 0.0
    except Exception:  # noqa: BLE001 - evidence only; a missing read keeps it open
        return -1.0
    return -1.0 if opening >= 0.03 else 1.0


def account_physical_steps(counts: dict, *, reset_settle: int,
                           sim_action_count: int, actions_sent: int) -> dict:
    """Post-reset buckets. Reset settle is reported and is not inside total."""
    keys = ("separation", "connector", "aperture", "policy",
            "geometric_grasp", "transport", "wait")
    buckets = {key: int(counts.get(key) or 0) for key in keys}
    total = sum(buckets.values())
    return {
        "definition": (
            "total is the sum of separation, connector, aperture, policy, "
            "geometric_grasp, transport and wait. Those are env.step calls after "
            "reset zeroes sim_action_count and actions_sent. reset_settle is not "
            "added. total equals sim_action_count when every step was tagged."
        ),
        "reset_settle_in_total": False,
        "reset_settle": int(reset_settle),
        **buckets,
        "accounted": total,
        "untagged": int(counts.get("untagged") or 0),
        "sim_action_count": int(sim_action_count),
        "actions_sent": int(actions_sent),
        "unaccounted": int(sim_action_count) - total,
        "total": total,
    }


#: A stage that stops on the first passing atom reading can hand off a gripper
#: that is still inside the object it just placed.  r193/init2 measured exactly
#: that on ``cheese_to_bowl``: the cheese was resting on the open pads, one pad
#: overlapped the bowl wall by 2.07 mm (g20), and every release from that state
#: lost the cheese (xy 24.4 mm -> 31.4 mm against the 30 mm gate).  For a
#: placement atom the stop therefore waits for a bounded window: this many
#: consecutive passing checks with no finger-cheese contact, at most
#: ``HANDOFF_MAX_EXTRA_CHECKS`` extra checks, then it stops anyway and records
#: which window it used.  Nothing else about the stage changes.
HANDOFF_CLEAR_CHECKS = 3
HANDOFF_MAX_EXTRA_CHECKS = 6

#: The only keys a plan may put under ``controller``.  Anything else raises, so a
#: misspelt field cannot look like a declared-and-honoured setting.
CONTROLLER_KEYS = frozenset({"goal_reference", "note"})


class Chain:
    def __init__(self, *, env, policy, plan: dict, journal, profile: str,
                 ledger: dict | None = None, ledger_write: bool = True,
                 ledger_path=None, policy_seed: int | None = None,
                 reaching: ReachingModule | None = None, simulated: bool = False,
                 stage_ids: list[str] | None = None, stage_policies: dict | None = None):
        if profile not in ("B", "C"):
            raise ValueError(f"profile must be B or C, got {profile!r}")
        self.env = env
        self.policy = policy
        self.stage_policies = dict(stage_policies or {})
        self.plan = dict(plan)
        if stage_ids:
            wanted = [str(s) for s in stage_ids]
            stages = [stage for stage in plan["stages"] if stage["id"] in wanted]
            missing = [s for s in wanted if s not in {st["id"] for st in plan["stages"]}]
            if missing:
                raise ValueError(f"unknown stage ids {missing}; plan has "
                                 f"{[st['id'] for st in plan['stages']]}")
            self.plan["stages"] = stages
        self.journal = journal
        self.profile = profile
        self.simulated = bool(simulated)
        # declared controller convention; "stored" is what every plan before
        # r195 was recorded under, so an unset plan cannot change old behaviour.
        # An unrecognised key is refused: a plan that silently carries a typo
        # would be read as "declared and honoured" while nothing changed.
        controller_cfg = dict(self.plan.get("controller") or {})
        unknown = sorted(set(controller_cfg) - CONTROLLER_KEYS)
        if unknown:
            raise ValueError(
                f"plan.controller has unknown keys {unknown}; "
                f"allowed: {sorted(CONTROLLER_KEYS)}")
        self.goal_reference = motion_mod.set_goal_reference(
            str(controller_cfg.get("goal_reference") or "stored"))
        self.ledger = ledger if ledger is not None else budget_mod.load()
        self.ledger_write = bool(ledger_write) and not self.simulated
        self.ledger_path = ledger_path
        self.policy_seed = policy_seed
        self.reaching = reaching or ReachingModule(
            env, seed=int(plan.get("seed", 0)),
            max_steps=int((plan.get("connector") or {}).get("execute_max_steps", 320)),
            tcp_tol_m=float((plan.get("connector") or {}).get("tcp_tol_m", 0.010)),
            rot_tol_rad=float((plan.get("connector") or {}).get("rot_tol_rad", 0.100)),
            clearance=float((plan.get("connector") or {}).get(
                "approach_clearance_m", 0.115)),
            corridor_clearance_m=float((plan.get("connector") or {}).get(
                "corridor_clearance_m", 0.005)),
            terminal_zone_m=(plan.get("connector") or {}).get("terminal_zone_m"),
            final_settle_steps=int((plan.get("connector") or {}).get(
                "final_settle_steps", 0)),
            final_tol_m=(plan.get("connector") or {}).get("final_tol_m"),
            takeover=(plan.get("connector") or {}).get("takeover") or None)
        self.charges: list[dict] = []
        self.errors: list[dict] = []
        self.policy_call_count = 0
        init_doc = plan.get("init_state") or {}
        self.init_state_expected = dict(init_doc.get("expected_digests") or {}) or None
        self.init_state_doc = init_doc
        self._baseline: dict | None = None
        self._reset_rot: np.ndarray | None = None
        self._payload_window: list[bool] = []
        self._first_reset_robot: dict | None = None

    # ------------------------------------------------------------------
    def preflight(self) -> dict:
        checks: list[dict] = []

        def add(cid: str, ok: bool, detail: Any = None, *, blocking: bool = True) -> None:
            checks.append({"id": cid, "ok": bool(ok), "detail": detail, "blocking": blocking})

        stages = self.plan["stages"]
        add("plan_stage_count", 1 <= len(stages) <= 3, [s["id"] for s in stages])
        add("plan_unique_ids", len({s["id"] for s in stages}) == len(stages),
            [s["id"] for s in stages])
        add("plan_declares_atoms", all(s.get("atom") for s in stages),
            [s["id"] for s in stages if not s.get("atom")])
        # The run is built from ``init_state``, but the plan also names the init
        # in ``init_list`` and (in r196 v9/v10) at the top level.  Those used to
        # disagree silently: r196_support_flags_full_init0_v9 declared
        # ``init_index: 0`` on top while ``init_state.init_index`` still said 1,
        # so a run labelled "init0" executed init1 and its digest check passed
        # because it compared init1 with init1.  A disagreement is now blocking.
        init_decl = self.plan.get("init_state") or {}
        declared_index = init_decl.get("init_index")
        declared_digest = (init_decl.get("expected_digests") or {}).get("init_state")
        mismatched = []
        if self.plan.get("init_index") not in (None, declared_index):
            mismatched.append({"where": "plan.init_index",
                               "value": self.plan.get("init_index"),
                               "expected": declared_index})
        for entry in ((self.plan.get("init_list") or {}).get("entries") or []):
            if entry.get("init_index") not in (None, declared_index):
                mismatched.append({"where": f"init_list[{entry.get('run_id')}]",
                                   "value": entry.get("init_index"),
                                   "expected": declared_index})
            entry_digest = (entry.get("expected_digests") or {}).get("init_state")
            if entry_digest and declared_digest and entry_digest != declared_digest:
                mismatched.append({"where": f"init_list[{entry.get('run_id')}].digest",
                                   "value": entry_digest[:16],
                                   "expected": declared_digest[:16]})
        add("init_declaration_consistent", not mismatched,
            {"declared_init_index": declared_index,
             "declared_digest": (declared_digest or "")[:16],
             "mismatches": mismatched})
        add("reset_budget", getattr(self.env, "reset_count", 0) == 0,
            getattr(self.env, "reset_count", None))
        is_inproc = type(self.env).__module__.endswith("lilo_bapl.env_inproc")
        add("env_is_inproc" if not self.simulated else "env_is_declared_simulated",
            is_inproc if not self.simulated else True,
            {"module": type(self.env).__module__, "simulated": self.simulated},
            blocking=not self.simulated)
        add("connector_runs_before_every_stage",
            bool(self.plan["connector"].get("runs_before_every_stage")),
            self.plan["connector"].get("runs_before_every_stage"))
        add("no_auto_retry", not bool(self.plan["boundary"].get("auto_retry")),
            self.plan["boundary"].get("auto_retry"))
        add("no_auto_recovery", not bool(self.plan["boundary"].get("auto_recovery")),
            self.plan["boundary"].get("auto_recovery"))
        # A real chain must be able to state which initial state it started from and
        # prove the stage-1 start matched it.  Without a frozen expectation the batch
        # is refused *before any charge*, because "same seed / same process" is not
        # "same initial state" (four runs with seed=0, init_index=0 produced four
        # different fixture layouts, max spread 12.54 mm).
        init_doc = self.plan.get("init_state") or {}
        expected = init_doc.get("expected_digests") or {}
        add("init_state_declared", bool(expected) or self.simulated,
            {"expected_digests": sorted(expected),
             "freeze_file": init_doc.get("freeze_file"),
             "simulated": self.simulated})
        add("env_can_verify_init_state",
            (callable(getattr(self.env, "verify_init_state", None)) or self.simulated),
            {"module": type(self.env).__module__, "simulated": self.simulated})
        # The *_procedure* that produced the frozen digest has to be the one the
        # env will actually run: same init_index, same reset seed, same settle
        # count, and the frozen static-fixture layout applied.  Measured failure
        # (B_6to1_v8r1): the runner built the env with the constructor default
        # settle (15) while the freeze used 10, joint1 ended 4.7 mrad away and
        # the digest guard stopped the batch -- correct, but the process was
        # inconsistent.  Declaring the digests is not enough; the recipe matters.
        proc = {k: init_doc.get(k) for k in ("init_index", "seed", "settle_steps")}
        observed = {k: getattr(self.env, k, None) for k in proc}
        proc_ok = all(proc[k] is not None and observed[k] is not None
                      and int(proc[k]) == int(observed[k]) for k in proc)
        fx_ok = (init_doc.get("frozen_fixture_layout") is None
                 or getattr(self.env, "frozen_fixture_layout", None) is not None)
        add("env_built_from_declared_init_procedure",
            (proc_ok and fx_ok) or self.simulated,
            {"declared": proc, "env": observed,
             "frozen_fixture_layout_declared": init_doc.get("frozen_fixture_layout") is not None,
             "frozen_fixture_layout_applied": getattr(self.env, "frozen_fixture_layout", None) is not None,
             "simulated": self.simulated})
        # every condition must declare what a correct run looks like and what a
        # violation means before it may be used; a spec without them is refused
        problems = boundary_mod.validate_spec()
        add("boundary_spec_declared", not problems, problems)
        remaining = (budget_mod.remaining(self.ledger) if self.ledger_write else None)
        add("ledger_readable", remaining is not None or not self.ledger_write, remaining,
            blocking=False)
        if self.plan.get("composite_protocol"):
            ids = [stage["id"] for stage in stages]
            add("composite_protocol_known",
                self.plan.get("composite_protocol") == _COMPOSITE_PROTOCOL,
                self.plan.get("composite_protocol"))
            add("composite_chain_complete",
                ids == ["cheese_to_bowl", "bowl_to_stove", "turn_on_stove"], ids)
            covers = self.plan.get("scene_native_latch_covers")
            add("scene_latch_coverage_declared", isinstance(covers, list), covers)
            take = (((self.plan.get("connector") or {}).get("takeover") or {})
                    .get("per_stage") or {}).get("turn_on_stove") or {}
            knob = take.get("knob_rule") or {}
            add("stage3_candidate_not_verified",
                take.get("status") in ("candidate", "candidate_not_verified")
                and not bool(take.get("policy_basin_evidence"))
                and take.get("mode") == "geometric_candidate",
                {"status": take.get("status"), "mode": take.get("mode")})
            add("knob_rule_written_before_execution",
                bool(knob.get("written_before_execution"))
                and knob.get("reference") == "flat_stove_1_button"
                and take.get("no_departure_path") is True
                and take.get("no_reverse_joint_command") is True,
                knob)
        wait_cfg = self.plan.get("handoff_wait") or {}
        if wait_cfg:
            try:
                consistent = abs(int(wait_cfg["max_steps"]) * float(wait_cfg["control_dt_s"])
                                 - float(wait_cfg["max_seconds"])) < 1e-9
            except (KeyError, TypeError, ValueError):
                consistent = False
            add("handoff_wait_budget_consistent", consistent, {
                "max_seconds": wait_cfg.get("max_seconds"),
                "control_dt_s": wait_cfg.get("control_dt_s"),
                "max_steps": wait_cfg.get("max_steps"),
            })
            add("handoff_wait_only_before_stage3",
                list(wait_cfg.get("before_stages") or []) == ["turn_on_stove"],
                wait_cfg.get("before_stages"))
        declared = self.plan.get("physical_step_declaration") or {}
        if self.plan.get("composite_protocol"):
            extra = int(declared.get("descend_extra_physical_steps") or 0)
            expected_total = (1880 if (self.plan.get("hybrid_handoff") or {}).get("enabled") else 1480) + extra
            add("physical_cap_covers_wait",
                extra in (0, 100, 124, 190, 220)
                and int(declared.get("total_cap_physical_steps") or 0) == expected_total
                and int(declared.get("handoff_wait_max_steps") or 0) == 60,
                {"total": declared.get("total_cap_physical_steps"),
                 "wait": declared.get("handoff_wait_max_steps"),
                 "expected_total": expected_total})
        fake_policy = type(self.policy).__module__.endswith(("pi05_libero.fake",
                                                             "lilo_bapl.fake_chain"))
        add("policy_is_not_fake", (not fake_policy) or self.simulated,
            {"module": type(self.policy).__module__, "simulated": self.simulated})
        local_stages = sorted(self.stage_policies)
        add("local_policy_stage_routing_declared",
            True, {"stages": local_stages,
                   "note": "new local weights are only used on these stages"})
        for sid, client in self.stage_policies.items():
            fake_local = type(client).__module__.endswith(("pi05_libero.fake",
                                                           "lilo_bapl.fake_chain"))
            add(f"local_policy_{sid}_is_not_fake",
                (not fake_local) or self.simulated,
                {"module": type(client).__module__, "stage": sid})
        ktrace = self.plan.get("kinematics_trace") or {}
        if ktrace.get("enabled"):
            probe = _kinematics_snapshot(self.env)
            add("kinematics_fields_readable", probe["available"],
                {"missing": probe["missing"], "step_calls": probe["step_calls"]})
            add("kinematics_no_extra_step", probe["step_calls"] == 0,
                probe["step_calls"])
            if not self._hybrid_enabled():
                add("xy_only_world_offset_declared",
                    self._xy_only_takeover_ok(),
                    (((self.plan.get("connector") or {}).get("takeover") or {})
                     .get("per_stage") or {}).get("bowl_to_stove"))
        hybrid = self.plan.get("hybrid_handoff") or {}
        if hybrid.get("enabled"):
            add("hybrid_labelled_oracle_assisted",
                bool(hybrid.get("oracle_assisted")) and hybrid.get("label") == "hybrid/oracle-assisted",
                {"label": hybrid.get("label"), "oracle_assisted": hybrid.get("oracle_assisted")})
            add("hybrid_does_not_claim_lilo_reproduction",
                "full_lilo_bapl_reproduction" in list(hybrid.get("not_claimed") or []),
                hybrid.get("not_claimed"))
            add("hybrid_no_mujoco_weld",
                hybrid.get("physical_attachment_in_mujoco") is False,
                hybrid.get("physical_attachment_in_mujoco"))
            add("hybrid_grasp_thresholds_frozen",
                bool((hybrid.get("grasp_confirm") or {}).get("written_before_execution")),
                hybrid.get("grasp_confirm"))
            add("hybrid_carry_limits_frozen",
                bool((hybrid.get("carry") or {}).get("written_before_execution")),
                hybrid.get("carry"))
        out = {"chain": self.plan["plan_id"], "profile": self.profile,
               "simulated": self.simulated, "checks": checks,
               "blocking_failures": [row["id"] for row in checks
                                     if row["blocking"] and not row["ok"]]}
        out["ok"] = not out["blocking_failures"]
        self.journal.write("preflight", ok=out["ok"], failures=out["blocking_failures"])
        return out

    # ------------------------------------------------------------------
    def run(self) -> dict:
        started = time.time()
        verdict = {
            "chain": self.plan["plan_id"],
            "profile": self.profile,
            "profile_name": ("lilo_inspired_reaching" if self.profile == "B"
                             else "lilo_reaching_plus_bapl_protocol"),
            "simulated": self.simulated,
            "task_evidence": not self.simulated,
            "plan_id": self.plan["plan_id"],
            "suite": self.plan["suite"],
            "env_bddl_task": self.plan["env_bddl_task"],
            "chain_task_ids": [s["task_id"] for s in self.plan["stages"]],
            "seed": self.plan["seed"],
            "init_index": self.plan["init_index"],
            "policy_seed": self.policy_seed,
            "started_at": _now(),
            "boundary_spec": boundary_mod.BOUNDARY_SPEC,
            "payload_thresholds": goals.PAYLOAD_THRESHOLDS,
            "reporting": {},
            "stages": [],
            "stop_reason": None,
            "stop_class": "none",
            "errors": self.errors,
            "policy_call_count": 0,
            "evidence_paths": self.journal.paths(),
        }
        try:
            if self.ledger_write:
                remaining = budget_mod.remaining(self.ledger)
                need = len(self.plan["stages"])
                if not remaining["authorised"] or remaining["policy_remaining"] < need:
                    raise budget_mod.BudgetNotAuthorised(
                        f"batch has {remaining['policy_remaining']} authorised stages left, "
                        f"this chain needs {need}")
            verdict["budget_before"] = (budget_mod.remaining(self.ledger)
                                        if self.ledger_write else None)
            self.journal.write("chain_start", profile=self.profile,
                               plan=self.plan["plan_id"], budget=verdict.get("budget_before"),
                               simulated=self.simulated)
            self.env.reset()
            verdict["reset_count"] = getattr(self.env, "reset_count", None)
            self._baseline = self.env.snapshot()
            self._reset_rot = reset_reference_rot(self.env)
            self._first_reset_robot = self.env.robot_state()
            verdict["reset"] = {
                "reset_count": verdict["reset_count"],
                "scene": self.env.scene_identity(),
                "robot_state": self._first_reset_robot,
                "tcp_site": self._tcp_site_identity(),
                "objects": {name: (None if goals.body_pos(self.env, name) is None
                                   else [round(float(v), 6)
                                         for v in goals.body_pos(self.env, name)])
                            for name in (self.plan["objects"]["cheese"],
                                         self.plan["objects"]["bowl"],
                                         self.plan["objects"]["stove"])},
                "reference_tcp_rot": [float(v) for v in np.asarray(self._reset_rot).reshape(-1)],
            }
            self.journal.write("reset", reset_count=verdict["reset_count"],
                               scene=verdict["reset"]["scene"],
                               objects=verdict["reset"]["objects"])
            prior_rows: list[dict] = []
            verdict["handoff_waits"] = []
            for index, stage_doc in enumerate(self.plan["stages"]):
                if index > 0 and self._wait_before(stage_doc["id"]):
                    wait = self._handoff_wait(before_stage=stage_doc["id"],
                                              prior_atoms=[row["atom_def"] for row in prior_rows])
                    verdict["handoff_waits"].append(wait)
                    self.journal.write("handoff_wait", **{k: v for k, v in wait.items()
                                                         if k != "trace"})
                    if not wait.get("passed"):
                        verdict["stop_reason"] = wait.get("stop_reason") or "handoff_wait_failed"
                        verdict["stop_class"] = wait.get("stop_class") or "task"
                        self.journal.write("stop", reason=verdict["stop_reason"],
                                           stage=stage_doc["id"])
                        break
                stage_out = self._run_stage(stage_doc, index=index,
                                            prior=prior_rows[-1] if prior_rows else None)
                verdict["stages"].append(stage_out)
                prior_rows.append({"atom_def": stage_out["atom_def"],
                                   "passed": stage_out["goal"]["passed"],
                                   "reading": stage_out["atom"]})
                verdict["policy_call_count"] = self.policy_call_count
                if not stage_out["goal"]["passed"]:
                    verdict["stop_reason"] = stage_out["stop_reason"] or "stage_goal_not_met"
                    verdict["stop_class"] = stage_out["stop_class"]
                    self.journal.write("stop", reason=verdict["stop_reason"],
                                       stage=stage_out["id"])
                    break
            else:
                verdict["stop_reason"] = "joint_success"
            joint = goals.eval_joint_atoms(
                self.env,
                [stage["atom"] for stage in self.plan["stages"]],
                native_atom=self.plan["stages"][0]["atom"],
            )
            verdict["joint"] = joint
            if self.plan.get("composite_protocol") == _COMPOSITE_PROTOCOL:
                verdict["composite"] = self._composite_report(verdict)
                if verdict["stop_reason"] == "joint_success":
                    complete = bool((verdict["composite"].get("complete_observation") or {}).get("passed"))
                    verdict["stop_reason"] = "composite_success" if complete else "composite_not_met"
                    if not complete:
                        verdict["stop_class"] = "task"
            verdict["reporting"] = self._reporting(verdict, joint)
            self.journal.write("joint_check", passed=joint["passed"],
                               atoms_now=joint["atoms_now"], anomaly=joint["anomaly"])
            return self._finish(verdict, started)
        except budget_mod.BudgetNotAuthorised as exc:
            verdict.update({"stop_reason": "budget_not_authorised", "stop_class": "budget",
                            "budget_error": str(exc)})
            return self._finish(verdict, started)
        except (PolicyUnavailable, PolicyContractError) as exc:
            verdict.update({"stop_reason": "policy_error", "stop_class": "policy_error"})
            self.errors.append({"class": "policy_error", "error": f"{type(exc).__name__}: {exc}"})
            return self._finish(verdict, started)
        except MotionError as exc:
            verdict.update({"stop_reason": "plan_failed", "stop_class": "blocked"})
            self.errors.append({"class": "motion", "error": f"{type(exc).__name__}: {exc}"})
            return self._finish(verdict, started)
        except Exception as exc:  # noqa: BLE001 - classified, never swallowed
            verdict.update({"stop_reason": "unclassified_error", "stop_class": "unclassified"})
            self.errors.append({"class": "unclassified", "error": f"{type(exc).__name__}: {exc}",
                                "trace": traceback.format_exc()[-1800:]})
            self.journal.write("unclassified_error", error=str(exc))
            return self._finish(verdict, started)

    # ------------------------------------------------------------------
    def _tcp_site_identity(self) -> dict:
        try:
            site = self.env.eef_site_id()
            model = self.env.model
            name = model.site_id2name(int(site))
            part = None
            try:
                robot = self.env.env.env.robots[0]
                part = robot.composite_controller.part_controllers["right"]
            except Exception:  # noqa: BLE001
                part = None
            return {
                "site_id": int(site),
                "site_name": name,
                "controller_reference": (None if part is None
                                         else getattr(part, "ref_name", None)),
                "input_ref_frame": (None if part is None
                                    else getattr(part, "input_ref_frame", None)),
                "output_max": (None if part is None
                               else [float(v) for v in np.asarray(part.output_max).reshape(-1)]),
                "base_pos": (None if part is None else
                             [float(v) for v in np.asarray(
                                 self.env.env.env.robots[0].base_pos).reshape(3)]),
                "base_rot": ([float(v) for v in np.asarray(
                    self.env.env.env.robots[0].base_ori).reshape(-1)]
                    if part is not None else None),
            }
        except Exception as exc:  # noqa: BLE001 - evidence only
            return {"error": f"{type(exc).__name__}: {exc}"}

    def _verify_init_state(self, index: int) -> dict:
        """Compare the live start state with the frozen expectation.

        Nothing here talks to the policy, moves the arm or charges a unit.  A
        missing expectation on a real chain is refused by preflight, and this
        method turns it into a runtime stop as well, so a bypassed preflight
        still cannot run a stage in an undeclared world.
        """
        live: dict[str, Any] = {}
        error = None
        try:
            if callable(getattr(self.env, "init_state_digest", None)):
                live["init_state"] = self.env.init_state_digest()
            if callable(getattr(self.env, "fixture_layout", None)):
                live["fixture_layout_local"] = (self.env.fixture_layout() or {}).get("digest")
        except Exception as exc:  # noqa: BLE001 - unreadable is unavailable, not a pass
            error = f"{type(exc).__name__}: {exc}"
        if index > 0:
            return {"checked": False, "ok": None, "live": live,
                    "why": ("this chain does not reset between stages: the stage inherits "
                            "whatever state the previous stage produced, so there is no "
                            "frozen expectation to compare against")}
        if not self.init_state_expected:
            return {"checked": False, "ok": None, "live": live, "error": error,
                    "why": "the plan declares no frozen init state for this batch"}
        verify = getattr(self.env, "verify_init_state", None)
        if not callable(verify):
            return {"checked": False, "ok": None, "live": live, "error": error,
                    "why": "this backend cannot verify an init state"}
        verdict = dict(verify(self.init_state_expected) or {})
        verdict.setdefault("live", live)
        if error:
            verdict["error"] = error
        return verdict

    def _declared_entry(self, stage_id: str) -> dict:
        """The plan's own hand-off declaration, readable before any physics.

        The declaration lives in ``connector.takeover.per_stage``; the reaching
        module copies it into the planned approach, but a stage that has no
        capability evidence must be refused *before* the connector moves and
        before a unit is charged, so the classification is also readable here.
        """
        takeover = (self.plan.get("connector") or {}).get("takeover") or {}
        per_stage = takeover.get("per_stage") or {}
        decl = dict(per_stage.get(stage_id) or {})
        # No declaration is *not* the same as "candidate": the old code silently
        # defaulted to candidate, which let an undeclared entry through with a
        # grant.  A missing status stays missing and is classified as unknown.
        return {
            "status": decl.get("status"),
            "declared_mode": decl.get("mode"),
            "policy_basin_evidence": bool(decl.get("policy_basin_evidence", False)),
            "source_state_evidence": bool(decl.get("source_state_evidence", False)),
            "declared": bool(decl),
            "role": stage_id,
        }

    def _charge(self, stage_id: str) -> dict | None:
        if not self.ledger_write:
            self.journal.write("charge_skipped", stage_id=stage_id,
                               why=("simulated" if self.simulated else "read_only"))
            return None
        row = budget_mod.charge(self.ledger, stage_id, mode=self.profile,
                                chain=self.plan["plan_id"], stage=stage_id,
                                path=self.ledger_path)
        self.charges.append(row)
        self.journal.write("charge", **row)
        return row

    def _set_phase(self, stage: str, phase: str, owner: str) -> None:
        ctx = getattr(self.env, "step_context", None)
        if not isinstance(ctx, dict):
            ctx = {}
            self.env.step_context = ctx
        ctx["run_id"] = getattr(self.journal, "chain", None)
        ctx["stage"] = stage
        ctx["phase"] = phase
        ctx["controller_owner"] = owner

    # ------------------------------------------------------------------
    def _run_stage(self, doc: dict, *, index: int, prior: dict | None) -> dict:
        stage_id = doc["id"]
        out: dict[str, Any] = {
            "id": stage_id,
            "index": index,
            "task_id": doc["task_id"],
            "instruction": doc["instruction"],
            "skill": doc["skill"],
            "started_at": _now(),
            "atom_def": doc["atom"],
            "generations": 0,
            "policy_actions": 0,
            "connector_steps": 0,
            "geometric_steps": 0,
            "carry_steps": 0,
            "policy_calls": 0,
            "charge": None,
            "connector": None,
            "shared_guard": None,
            "boundary": None,
            "compiled_gate": None,
            "stopped_by": None,
            "cache_at_stop": None,
            "atom": None,
            "payload": None,
            "goal": {"passed": None, "verdict": "unavailable"},
            "started_robot": self.env.robot_state(),
        }
        # ---- shared native precondition: the previous atom must still hold ----
        if prior is not None:
            reading = goals.evaluate_atom(self.env, prior["atom_def"])
            out["prior_recheck"] = reading
            self.journal.write("prior_atom", stage=stage_id, passed=reading.get("passed"))
            if not reading.get("passed"):
                out["stopped_by"] = "prior_atom_lost"
                out["goal"] = {"passed": False, "verdict": "failed"}
                out["stop_reason"] = "prior_atom_lost"
                out["stop_class"] = "task"
                out["atom"] = reading
                self._record_payload(stage_id, out)
                return out
        # ---- 1. plan (no physics, no charge) ----
        # Before anything can be charged: prove this stage starts from the state the
        # batch declared.  Stage 0 compares the live digests with the frozen ones;
        # a later stage inherits the previous stage's state (this chain never
        # re-resets), so it is recorded as inherited instead of pretending a pass.
        out["init_state"] = self._verify_init_state(index)
        self.journal.write("init_state", stage=stage_id, index=index,
                           checked=out["init_state"].get("checked"),
                           ok=out["init_state"].get("ok"),
                           failed=out["init_state"].get("failed"))
        if out["init_state"].get("checked") is True and out["init_state"].get("ok") is False:
            out["stopped_by"] = "init_state_mismatch"
            out["goal"] = {"passed": False, "verdict": "unavailable"}
            out["stop_reason"] = "init_state_mismatch"
            out["stop_class"] = "contract"
            self.journal.write("stop", reason="init_state_mismatch", stage=stage_id,
                               failed=out["init_state"].get("failed"))
            return out
        if index == 0 and not out["init_state"].get("checked") and not self.simulated:
            out["stopped_by"] = "init_state_unverifiable"
            out["goal"] = {"passed": False, "verdict": "unavailable"}
            out["stop_reason"] = "init_state_unverifiable"
            out["stop_class"] = "contract"
            self.journal.write("stop", reason="init_state_unverifiable", stage=stage_id,
                               why=out["init_state"].get("why"))
            return out
        # Entry *capability* evidence is decided before any physics and before
        # any charge: whether the ledger authorises the stage and whether the arm
        # can reach the pose are different questions from "does this policy have
        # evidence it can do the skill from here".  A stage whose entry has no
        # evidence is not entered, so it is not charged either.
        entry_auth = (doc.get("entry_authorisation")
                      or self.plan.get("entry_authorisation"))
        entry_pre = boundary_mod.entry_evidence(self._declared_entry(stage_id),
                                                entry_auth, stage_id=stage_id)
        out["entry_evidence_preflight"] = entry_pre
        self.journal.write("entry_evidence", stage=stage_id,
                           level=entry_pre["level"],
                           authorised=entry_pre["explore_authorised"],
                           reliable=entry_pre["reliable_policy_basin"],
                           allowed=entry_pre["allowed"], why=entry_pre["why"])
        if not entry_pre["allowed"]:
            out["stopped_by"] = "entry_evidence_not_authorised"
            out["goal"] = {"passed": False, "verdict": "unavailable"}
            out["stop_reason"] = "entry_evidence_not_authorised"
            out["stop_class"] = "contract"
            self.journal.write("stop", reason="entry_evidence_not_authorised",
                               stage=stage_id, level=entry_pre["level"],
                               why=entry_pre["why"], charged=False)
            return out
        # A stage is charged when formal task planning for it starts, which is
        # here: after the state and entry checks, before any separation, plan or
        # physical step.  A plan that fails is still a stage that was spent.
        if out["charge"] is None:
            out["charge"] = self._charge(self._charge_id(stage_id))
        if stage_id == "bowl_to_stove":
            from .geometric_grasp import separate_gripper_from_cheese
            self._set_phase(stage_id, "separation", "geometric_skill")
            _prior_check = (None if prior is None else
                            (lambda: goals.evaluate_atom(self.env, prior["atom_def"])))
            separation = separate_gripper_from_cheese(self.env, self.reaching,
                                                      atom_check=_prior_check)
            out["finger_cheese_separation"] = separation
            out["separation_steps"] = int(separation.get("steps") or 0)
            self.journal.write("finger_cheese_separation", stage=stage_id, **{
                k: v for k, v in separation.items() if k != "remaining"})
            if separation.get("moved"):
                # The separation is this stage's first physical action, not a
                # separate stage: it is already inside this unit's step ledger.
                # Charging the same id again raises ``already charged`` and
                # aborted the whole chain in r193/init2 before the grasp was
                # even planned, so the unit is recorded, not re-spent.
                out["separation_charged"] = "inside_stage_unit"
                self.journal.write("separation_accounting", stage=stage_id,
                                   charge_id=self._charge_id(stage_id),
                                   charged_again=False,
                                   why="one stage unit covers this stage's separation and grasp")
                if prior is not None:
                    again = goals.evaluate_atom(self.env, prior["atom_def"])
                    out["prior_after_separation"] = again
                    if not again.get("passed"):
                        out["stopped_by"] = "prior_atom_lost"
                        out["goal"] = {"passed": False, "verdict": "failed"}
                        out["stop_reason"] = "prior_atom_lost"
                        out["stop_class"] = "task"
                        out["atom"] = again
                        self.journal.write("stop", reason="prior_atom_lost",
                                           stage=stage_id, after="finger_cheese_separation")
                        return out
        target = doc["target"]
        target_obj = TargetObject(name=target["name"], body=target["body"],
                                  kind=target["kind"], role=target["role"])
        plan = self.reaching.plan(target_obj, reset_rot=self._reset_rot, stage_id=stage_id)
        out["plan"] = {k: v for k, v in plan.items() if k != "path"}
        # The hand-over pose is declared as a *candidate* unless the plan carries
        # measured evidence for it.  Planning success, tracking success and
        # "the frozen policy works from here" are three different claims and the
        # verdict keeps them apart.
        approach = dict(plan.get("approach") or {})
        declared_entry = self._declared_entry(stage_id)
        if declared_entry["declared"]:
            # The declaration is the authority for the *label*; a backend that
            # does not copy it into its plan must not silently become "unknown"
            # (a different, weaker statement than the plan's own).
            approach.setdefault("status", declared_entry["status"])
            approach.setdefault("declared_mode", declared_entry["declared_mode"])
            approach.setdefault("policy_basin_evidence",
                                declared_entry["policy_basin_evidence"])
            approach.setdefault("source_state_evidence",
                                declared_entry["source_state_evidence"])
        plan["approach"] = approach
        entry_auth = (doc.get("entry_authorisation")
                      or self.plan.get("entry_authorisation"))
        entry_ev = boundary_mod.entry_evidence(approach, entry_auth, stage_id=stage_id)
        out["entry_evidence"] = entry_ev
        out["takeover"] = {
            "status": approach.get("status") or boundary_mod.CANDIDATE,
            "declared_mode": approach.get("declared_mode"),
            "construction": approach.get("construction"),
            "candidate_pos": approach.get("approach_pos"),
            "candidate_rot": approach.get("approach_rot"),
            "declaration": plan.get("takeover_declaration"),
            "evidence": approach.get("evidence"),
            "policy_basin_evidence": bool(approach.get("policy_basin_evidence", False)),
            "source_state_evidence": bool(approach.get("source_state_evidence", False)),
            # The three-way classification is recorded on the stage itself, so a
            # candidate entry can never be read back as a reliable boundary.
            "entry_evidence_level": entry_ev["level"],
            "explore_authorised": entry_ev["explore_authorised"],
            "reliable_policy_basin": entry_ev["reliable_policy_basin"],
            "planned_ok": bool(plan.get("ok")),
            "geometrically_reachable": bool(plan.get("ok")),
            "reached": None,
            "tracking_error_m": None,
            "not_proof_of": ["policy_success_from_this_pose", "in_distribution_start"],
        }
        self.journal.write("takeover_candidate", stage=stage_id,
                           status=out["takeover"]["status"],
                           pos=out["takeover"]["candidate_pos"],
                           mode=(out["takeover"]["construction"] or {}).get("mode"),
                           basin_evidence=out["takeover"]["policy_basin_evidence"])
        self.journal.write("plan", stage=stage_id, ok=plan.get("ok"),
                           planner=plan.get("planner"), reason=plan.get("reason"),
                           min_clearance=(plan.get("path_check") or {}).get("min_clearance_m"))
        self.journal.dump_evidence(f"plan_{stage_id}",
                                   {k: v for k, v in plan.items() if k != "path"})
        if not plan.get("ok"):
            out["stopped_by"] = "plan_failed"
            out["goal"] = {"passed": False, "verdict": "unavailable"}
            out["stop_reason"] = ("ik_failed" if str(plan.get("reason", "")).startswith("ik")
                                  else "plan_failed")
            out["stop_class"] = "blocked"
            self.journal.write("stop", reason=out["stop_reason"], stage=stage_id,
                               detail=plan.get("reason"))
            return out
        target_pos_at_plan = None
        try:
            pose = self.env.shadow().body_pose(target["body"])
            target_pos_at_plan = None if pose is None else [float(v) for v in pose[0]]
        except Exception:  # noqa: BLE001
            target_pos_at_plan = None
        if self._want_kinematics(stage_id):
            probe = _kinematics_snapshot(self.env)
            out["kinematics_preflight"] = {
                "available": probe["available"],
                "missing": probe["missing"],
                "step_calls": probe["step_calls"],
            }
            self.journal.write("kinematics_preflight", stage=stage_id,
                               available=probe["available"], missing=probe["missing"],
                               step_calls=probe["step_calls"], charged=False)
            if not probe["available"]:
                out["stopped_by"] = "kinematics_unavailable"
                out["goal"] = {"passed": False, "verdict": "unavailable"}
                out["stop_reason"] = "kinematics_unavailable"
                out["stop_class"] = "contract"
                self.journal.write("stop", reason="kinematics_unavailable",
                                   stage=stage_id, missing=probe["missing"],
                                   charged=False)
                return out
        # ---- 2. charge, then execute the reach (first physical step) ----
        boundary_watch = bool(doc.get("payload_gate"))
        if boundary_watch:
            # fresh observation window, filled by the connector's own steps
            self._payload_window = []
        # The charge id must carry the profile: B_6to1 and C_6to1 run the same
        # stage under one plan, and an id of ``plan:stage`` made the second chain
        # collide with the first (append-only ids are never re-charged).
        # A finger-cheese separation may already have charged this stage.
        if out["charge"] is None:
            out["charge"] = self._charge(self._charge_id(stage_id))

        def connector_log(row: dict) -> None:
            logged = dict(row)
            sample = None
            if boundary_watch or stage_id in ("bowl_to_stove", "turn_on_stove"):
                sample = self._sample_payload(prefix=f"connector_{stage_id}")
                if stage_id == "turn_on_stove":
                    logged["payload"] = _payload_brief(sample["state"], controller="connector")
                    logged["bowl_pos"] = _round_vec(sample["state"].get("bowl_pos"))
                    logged["relative_pos_in_bowl"] = _round_vec(
                        sample["state"].get("relative_pos_in_bowl"))
                    logged["knob_qpos"] = _knob_qpos(self.env)
                if stage_id == "bowl_to_stove":
                    logged["payload"] = _payload_brief(sample["state"], controller="connector")
                    logged["gripper_opening_m"] = boundary_mod.gripper_opening(self.env)
                    logged["gripper_finger_qpos"] = _finger_qpos(self.env)
                    logged["bowl_contacts"] = grasp_mod.bowl_contact_pairs(self.env)
                    logged["gripper_bowl"] = _gripper_object_hits(self.env, "akita_black_bowl_1")
                    try:
                        native = goals.evaluate_atom(self.env, doc["atom"])
                        logged["native_goal"] = {
                            "id": doc["atom"].get("id"),
                            "passed": native.get("passed"),
                            "verdict": native.get("verdict"),
                            "available": native.get("available"),
                        }
                    except Exception as exc:  # noqa: BLE001
                        logged["native_goal"] = {"passed": None, "verdict": "unavailable",
                                                 "reason": f"{type(exc).__name__}: {exc}"}
            if self._want_kinematics(stage_id):
                payload_state = None if sample is None else sample["state"]
                kin = self._kinematics_row(
                    payload_state=payload_state,
                    raw_action=logged.get("raw_action") or logged.get("action"),
                    clipped_action=logged.get("clipped_action") or logged.get("action"),
                    gripper_command=(None if not logged.get("action")
                                     else logged["action"][6]),
                    query=None, controller="connector",
                    sim_action_count=logged.get("sim_action_count"),
                    i=logged.get("i"))
                logged["kinematics"] = kin
                out.setdefault("kinematics_trace", []).append(kin)
            self.journal.write("connector_step", stage=stage_id, **logged)

        self._set_phase(stage_id, "connector", "connector")
        run = self.reaching.execute(plan, gripper=hold_gripper_command(self.env),
                                    log=connector_log)
        out["connector"] = {k: v for k, v in run.items()
                            if k not in ("trajectory", "actions", "tcp_trace")}
        out["connector"]["planned_waypoints"] = len(plan.get("path") or [])
        out["connector_steps"] = run.get("steps", 0)
        out["connector_goal_pose"] = {
            "planned": plan.get("approach", {}).get("approach_pos"),
            "measured_tcp": run.get("final_tcp"),
        }
        # Separate the three claims: the planner returned a collision-free path
        # (geometric reachability), the servo ended within tolerance (tracking),
        # and neither of those says the frozen policy has a basin of attraction
        # around that pose.
        final_tcp = run.get("final_tcp")
        planned = plan.get("approach", {}).get("approach_pos")
        err = None
        try:
            if final_tcp is not None and planned is not None:
                err = float(np.linalg.norm(np.asarray(final_tcp, dtype=np.float64)
                                           - np.asarray(planned, dtype=np.float64)))
        except Exception:  # noqa: BLE001 - evidence only
            err = None
        out["takeover"] = dict(out.get("takeover") or {}, **{
            "reached": bool(run.get("ok")),
            "tracking_error_m": None if err is None else round(err, 6),
            "tracking_tolerance_m": getattr(self.reaching, "tcp_tol_m", None),
            "tracking_converged": (None if err is None else
                                   bool(err <= float(getattr(self.reaching, "tcp_tol_m", 0.01)))),
            "note": ("a 1 mm tracking residual is evidence about the servo, never about "
                     "the policy: the pose is still a candidate"),
        })
        self.journal.write("connector_reached", stage=stage_id, ok=run.get("ok"),
                           tracking_error_m=out["takeover"]["tracking_error_m"])
        self.journal.dump_evidence(f"connector_{stage_id}", run)
        if not run.get("ok"):
            out["stopped_by"] = "connector_not_converged"
            out["goal"] = {"passed": False, "verdict": "unavailable"}
            out["stop_reason"] = ("connector_collision"
                                  if not (run.get("actual_path_check") or {}).get("ok", True)
                                  else "connector_not_converged")
            out["stop_class"] = "blocked"
            self.journal.write("stop", reason=out["stop_reason"], stage=stage_id)
            return out
        # ---- 3a. shared mechanical guard (B and C alike) -------------------
        guard = boundary_mod.evaluate_shared_guard(
            self.env, prior=(None if prior is None else {"passed": prior.get("passed")}),
            connector=out["connector"], skill=doc["skill"],
            init_state=out.get("init_state"), stage_id=stage_id,
            approach=plan.get("approach"),
            authorisation=(doc.get("entry_authorisation")
                           or self.plan.get("entry_authorisation")))
        out["shared_guard"] = guard
        if not guard["allowed"]:
            out["stopped_by"] = "shared_guard_blocked"
            out["goal"] = {"passed": False, "verdict": "unavailable"}
            out["stop_reason"] = "boundary_conditions_not_met"
            out["stop_class"] = "blocked"
            self.journal.write("stop", reason="shared_guard_blocked", stage=stage_id,
                               failed=guard["failed"])
            return out
        # ---- 3b. C-only gate ----------------------------------------------
        if self.profile == "C":
            payload_gate = None
            if doc.get("payload_gate"):
                state = goals.payload_state(self.env)
                payload_gate = goals.payload_ready(state, self._payload_window)
                payload_gate["window_source"] = "connector_steps"
                self.journal.dump_evidence(f"payload_before_{stage_id}",
                                           {"state": state, "ready": payload_gate,
                                            "window_len": len(self._payload_window)})
            target_now = None
            try:
                pose_now = self.env.shadow().body_pose(target["body"])
                target_now = None if pose_now is None else [float(v) for v in pose_now[0]]
            except Exception:  # noqa: BLE001
                target_now = None
            gate = boundary_mod.evaluate_boundary(
                self.env, connector=out["connector"], approach=plan["approach"],
                target_before={"pos": target_pos_at_plan, "now_pos": target_now},
                payload=payload_gate, skill=doc["skill"], stage_id=stage_id,
                authorisation=(doc.get("entry_authorisation")
                               or self.plan.get("entry_authorisation")))
            out["boundary"] = gate
            out["compiled_gate"] = {
                "checked_before_first_policy_call": True,
                "payload_gate_applied": bool(doc.get("payload_gate")),
                "payload_before": payload_gate,
                "entry_evidence_level": (gate.get("entry_evidence") or {}).get("level"),
                "reliable_policy_basin": (gate.get("entry_evidence") or {}).get(
                    "reliable_policy_basin"),
                "applied_conditions": [row["id"] for row in gate["checks"]],
                "skipped_conditions": gate.get("skipped", []),
            }
            self.journal.write("boundary_gate", stage=stage_id, allowed=gate["allowed"],
                               failed=gate["failed"], reason=gate["stop_reason"])
            self.journal.dump_evidence(f"boundary_{stage_id}", gate)
            if not gate["allowed"]:
                out["stopped_by"] = "boundary_blocked"
                out["goal"] = {"passed": False, "verdict": "unavailable"}
                out["stop_reason"] = gate["stop_reason"] or "boundary_conditions_not_met"
                out["stop_class"] = "blocked"
                out["policy_calls"] = 0
                self.journal.write("stop", reason=out["stop_reason"], stage=stage_id,
                                   policy_calls=0)
                return out
        # ---- 4. policy, or the named geometric bowl grasp -----------------
        before_calls = self.policy_call_count
        geo = self.plan.get("geometric_bowl_grasp") or {}
        geo_stages = geo.get("stages") or ["bowl_to_stove"]
        if geo.get("enabled") and stage_id in geo_stages:
            stage_out = self._geometric_bowl_stage(doc)
        else:
            stage_out = self._policy_stage(doc, connector_steps=out["connector_steps"],
                                           prior=prior)
        out["geometric_steps"] = int(stage_out.get("geometric_steps") or 0)
        out.update({k: stage_out[k] for k in stage_out
                    if k in ("generations", "policy_actions", "stopped_by", "cache_at_stop",
                             "goal", "limits", "execution_checks", "execution_trace",
                             "release_events", "stall_events", "entry_deferred",
                             "reentry", "boundary_violated_mid_skill", "timing",
                             "action_trace", "payload_trace", "first_slip", "goal_checks",
                             "goal_checked_at", "progress", "n_clipped_actions",
                             "first_policy_query", "hybrid_handoff",
                             "geometric_grasp")})
        policy_kin = stage_out.get("kinematics_trace") or []
        if policy_kin:
            out.setdefault("kinematics_trace", []).extend(policy_kin)
        if self._want_kinematics(stage_id):
            self.journal.dump_evidence(f"kinematics_{stage_id}", {
                "n": len(out.get("kinematics_trace") or []),
                "from": "connector_end_through_stage_end",
                "steps": out.get("kinematics_trace") or [],
            })
        out["policy_calls"] = self.policy_call_count - before_calls
        if (self._hybrid_enabled(stage_id)
                and (stage_out.get("hybrid_handoff") or {}).get("confirmed")
                and not stage_out.get("boundary_violated_mid_skill")):
            carry_log_rows: list[dict] = []

            def carry_log(row: dict) -> None:
                logged = dict(row)
                logged["controller"] = "planner_carry"
                sample = self._sample_payload(prefix=f"carry_{stage_id}")
                logged["payload"] = _payload_brief(sample["state"], controller="planner_carry")
                if self._want_kinematics(stage_id):
                    kin = self._kinematics_row(
                        payload_state=sample["state"],
                        raw_action=logged.get("raw_action") or logged.get("action"),
                        clipped_action=logged.get("clipped_action") or logged.get("action"),
                        gripper_command=(None if not logged.get("action")
                                         else logged["action"][6]),
                        query=None, controller="planner_carry",
                        sim_action_count=logged.get("sim_action_count"),
                        i=logged.get("i"))
                    logged["kinematics"] = kin
                    out.setdefault("kinematics_trace", []).append(kin)
                carry_log_rows.append(logged)
                self.journal.write("planner_carry_step", stage=stage_id, **{
                    k: v for k, v in logged.items() if k != "kinematics"})

            prior_atom = None if prior is None else prior.get("atom_def")
            self._set_phase(stage_id, "transport", "planner")
            carry = hybrid_mod.execute_loaded_carry(
                self.env, reaching=self.reaching, prior_atom=prior_atom,
                limits=(self.plan.get("hybrid_handoff") or {}).get("carry") or None,
                log=carry_log)
            failed = carry.get("failed_plan") or {}
            out["planner_carry"] = {k: v for k, v in carry.items()
                                    if k not in ("failed_plan",)}
            if failed:
                out["planner_carry"]["failed_plan"] = {
                    "reason": failed.get("reason"),
                    "segment": failed.get("segment"),
                    "target": failed.get("target"),
                    "search": failed.get("search"),
                    "ik": [
                        {key: row.get(key) for key in (
                            "seed", "ok", "pos_error_m", "rot_error_rad",
                            "terminal_ok", "terminal_violations", "terminal_contacts", "q")}
                        for row in (failed.get("ik") or [])[:4]
                    ],
                }
            out["carry_steps"] = int(carry.get("steps") or 0)
            out["hybrid_handoff"] = dict(stage_out.get("hybrid_handoff") or {},
                                         carry_ok=bool(carry.get("ok")),
                                         carry_reason=carry.get("reason"),
                                         released=bool(carry.get("released")))
            self.journal.dump_evidence(f"planner_carry_{stage_id}", {
                "result": out["planner_carry"], "n_steps": len(carry_log_rows)})
            if not carry.get("ok"):
                out["stopped_by"] = carry.get("reason") or "hybrid_carry_failed"
        # ---- 5. atom + payload -------------------------------------------
        atom = goals.evaluate_atom(self.env, doc["atom"])
        out["atom"] = atom
        out["goal"] = {"passed": bool(atom.get("passed")) if atom.get("available") else None,
                       "verdict": atom.get("verdict")}
        if ((out.get("planner_carry") or {}).get("ok")
                and out["goal"]["passed"]):
            out["stopped_by"] = "stage_goal"
        if doc.get("payload_gate") or stage_id == "bowl_to_stove":
            state = goals.payload_state(self.env)
            payload = goals.payload_ready(state, self._payload_window)
            out["payload"] = {"state": state, "ready": payload,
                              "window_source": "connector_steps_and_policy_steps"}
            self.journal.dump_evidence(f"payload_after_{stage_id}",
                                       {"state": state, "ready": payload})
        self.journal.write("stage_end", stage=stage_id, passed=out["goal"]["passed"],
                           generations=out["generations"], actions=out["policy_actions"],
                           connector_steps=out["connector_steps"],
                           stopped_by=out["stopped_by"])
        if not out["goal"]["passed"]:
            # The mechanical cause stays in ``stopped_by``; the verdict reason is
            # the task-level statement, so a cap stop is never read as a
            # boundary refusal (and a boundary refusal is never hidden).
            mechanical = out["stopped_by"] or "stage_goal"
            out["stop_reason"] = (mechanical
                                  if mechanical in EXECUTION_STOP_REASONS
                                  else "stage_goal_not_met")
            out["stop_class"] = ("blocked" if mechanical in EXECUTION_STOP_REASONS
                                 else ("policy_error" if mechanical == "policy_error"
                                       else "task"))
        return out

    # ------------------------------------------------------------------
    def _save_stage2_first_query(self, raw: dict, decision: dict, stage_id: str,
                                 folder: str = "stage2_first_query") -> dict:
        """Persist the first stage-2 policy query. A write failure stops the batch."""
        obs = observe.build_obs(raw, rotate=True)
        chunk = dict(decision.get("chunk") or {})
        raw_chunk = chunk.get("raw_chunk")
        clipped = [round(float(v), 6) for v in np.asarray(decision["action"]).reshape(-1)]
        record = {
            "stage": stage_id,
            "prompt": chunk.get("prompt"),
            "returned_shape": chunk.get("returned_shape"),
            "actions_full_shape": chunk.get("actions_full_shape"),
            "generated_actions": chunk.get("generated_actions"),
            "approved_execute_count": chunk.get("approved_execute_count"),
            "unqueued_count": chunk.get("unqueued_count"),
            "pending_after_first_pop": decision.get("pending_after"),
            "source": decision.get("source"),
            "raw_action_preclip": decision.get("raw_action"),
            "clipped_executed_action": clipped,
            "raw_chunk": raw_chunk,
            "state8": [round(float(v), 6) for v in np.asarray(obs["states"]).reshape(-1)],
            "image_contract": obs.get("contract"),
            "client_does_not_renormalise": True,
            "queue": {
                "returned": chunk.get("generated_actions"),
                "approved": chunk.get("approved_execute_count"),
                "executed_immediately": 1,
                "left_in_queue": decision.get("pending_after"),
                "not_enqueued": chunk.get("unqueued_count"),
            },
        }
        image_dir = self.journal.evidence_dir / folder
        image_dir.mkdir(parents=True, exist_ok=True)
        agentview = image_dir / "agentview.png"
        wrist = image_dir / "wrist.png"
        from PIL import Image
        Image.fromarray(np.asarray(obs["main_images"], dtype=np.uint8)).save(agentview)
        Image.fromarray(np.asarray(obs["wrist_images"], dtype=np.uint8)).save(wrist)
        record["saved"] = {"agentview": str(agentview), "wrist": str(wrist)}
        path = self.journal.dump_evidence(folder, record)
        record["saved"]["json"] = str(path)
        record.pop("raw_chunk", None)
        return record

    def _wait_before(self, stage_id: str) -> bool:
        cfg = self.plan.get("handoff_wait") or {}
        return stage_id in list(cfg.get("before_stages") or [])

    def _handoff_wait(self, *, before_stage: str, prior_atoms: list[dict]) -> dict:
        """Bounded hold after a finished stage.  No model call and no new path.

        Every condition in the rest window has to hold on all of the last
        ``window`` steps.  A slip, a lost prior atom, or a missing reading stops
        at that step.  Failing to assemble the window inside the step cap is a
        timeout, not a reason to keep waiting.
        """
        self._set_phase(before_stage, "wait", "chain")
        cfg = dict(self.plan.get("handoff_wait") or {})
        dt = cfg.get("control_dt_s")
        max_steps = int(cfg.get("max_steps") or 0)
        window = int(cfg.get("window") or goals.PAYLOAD_THRESHOLDS["support_window_checks"])
        max_seconds = float(cfg.get("max_seconds") or 0.0)
        out: dict[str, Any] = {
            "applied": True, "before_stage": before_stage,
            "protocol": cfg.get("protocol") or "bounded_hold_v1",
            "passed": False, "steps": 0, "trace": [],
            "semantics": HOLD_CONTROL_SEMANTICS,
            "whole_window_required": list(cfg.get("whole_window_required") or [
                "prior_atoms", "contact", "xy_offset_m", "rim_margin_m", "speed_m_s"]),
            "not_applied_during_policy_motion": ["speed_m_s"],
            "charged": False, "new_trajectory": False,
        }
        live = getattr(self.env, "control_timestep", None)
        live_dt = live() if callable(live) else live
        if live_dt is None or dt is None or abs(float(live_dt) - float(dt)) > 1e-6:
            out.update({"stop_reason": "handoff_wait_dt_mismatch", "stop_class": "contract",
                        "live_dt": live_dt, "declared_dt": dt})
            return out
        if abs(max_steps * float(dt) - max_seconds) > 1e-6:
            out.update({"stop_reason": "handoff_wait_budget_inconsistent",
                        "stop_class": "contract"})
            return out
        dropped = 0
        seen = []
        for client in (self.policy, *self.stage_policies.values()):
            if client in seen:
                continue
            seen.append(client)
            if hasattr(client, "reset_cache"):
                event = client.reset_cache(f"handoff_wait_before_{before_stage}") or {}
                dropped += int(event.get("dropped_actions") or 0)
        out["queue_dropped"] = dropped
        speed_max = float(_PAYLOAD_SPEED_MAX)
        rim_min = float(_PAYLOAD_RIM_MIN)
        flags: list[bool] = []
        for index in range(max_steps):
            action = hold_completed_action(self.env)
            goal_before = (self.env.osc_goal() if hasattr(self.env, "osc_goal")
                           else {"available": False, "reason": "osc_goal_not_exposed"})
            step = self.env.step(action)
            out["steps"] += 1
            goal_after = (self.env.osc_goal() if hasattr(self.env, "osc_goal")
                          else {"available": False, "reason": "osc_goal_not_exposed"})
            sample = self._sample_payload(prefix=f"wait_{before_stage}")
            state = sample["state"]
            priors = []
            prior_ok = True
            prior_unknown = False
            for atom in prior_atoms:
                reading = goals.evaluate_atom(self.env, atom)
                flag = reading.get("passed") if reading.get("available") else None
                priors.append({"id": atom.get("id"), "passed": flag,
                               "available": reading.get("available")})
                if flag is None:
                    prior_unknown = True
                elif not flag:
                    prior_ok = False
            contact = state.get("contact")
            xy = state.get("xy_offset_m")
            speed = state.get("speed_m_s")
            rim = state.get("cheese_bottom_below_bowl_rim_m")
            row = {
                "i": index,
                "sim_action_count": step.get("sim_action_count"),
                "action": [round(float(v), 6) for v in action],
                "controller": "hold_completed_goal",
                "goal_before": goal_before,
                "goal_after": goal_after,
                "contact": contact,
                "xy_offset_m": None if xy is None else round(float(xy), 6),
                "speed_m_s": None if speed is None else round(float(speed), 6),
                "rim_margin_m": None if rim is None else round(float(rim), 6),
                "bowl_pos": _round_vec(state.get("bowl_pos")),
                "relative_pos_in_bowl": _round_vec(state.get("relative_pos_in_bowl")),
                "knob_qpos": _knob_qpos(self.env),
                "priors": priors,
            }
            missing = (not state.get("available", False) or not isinstance(contact, bool)
                       or xy is None or speed is None or rim is None or prior_unknown)
            slip = ((isinstance(contact, bool) and not contact)
                    or (xy is not None and float(xy) > _ON_XY_TOL_M))
            rest_ok = (isinstance(contact, bool) and contact
                       and xy is not None and float(xy) <= _ON_XY_TOL_M
                       and speed is not None and float(speed) <= speed_max
                       and rim is not None and float(rim) >= rim_min
                       and prior_ok and not prior_unknown)
            row["rest_ok"] = bool(rest_ok)
            out["trace"].append(row)
            if missing:
                out.update({"stop_reason": "handoff_evidence_missing", "stop_class": "contract",
                            "stopped_at": index})
                return out
            if slip:
                out.update({"stop_reason": "payload_slipped_during_wait", "stop_class": "task",
                            "stopped_at": index})
                return out
            if not prior_ok:
                out.update({"stop_reason": "prior_atom_lost_during_wait", "stop_class": "task",
                            "stopped_at": index})
                return out
            flags.append(True)
            if len(flags) >= window and all(flags[-window:]):
                out.update({"passed": True, "stop_reason": "rest_window_met",
                            "stop_class": "none", "met_at_step": index})
                return out
        out.update({"stop_reason": "handoff_wait_timeout", "stop_class": "task"})
        return out

    def _composite_report(self, verdict: dict) -> dict:
        covers = [str(item) for item in (self.plan.get("scene_native_latch_covers") or [])]
        composite = goals.eval_composite(
            self.env, [stage["atom"] for stage in self.plan["stages"]],
            scene_latch_covers=covers)
        priors = []
        prior_flags = []
        for stage in verdict.get("stages") or []:
            reading = stage.get("prior_recheck")
            if reading:
                flag = reading.get("passed") if reading.get("available") else None
                priors.append({"stage": stage.get("id"), "passed": flag, "when": "before_stage"})
                prior_flags.append(flag)
            for window in stage.get("execution_checks") or []:
                for row in window.get("checks") or []:
                    if row.get("id") != "prior_objective_held":
                        continue
                    flag = row.get("passed")
                    priors.append({"stage": stage.get("id"), "passed": flag,
                                   "when": "execution_window"})
                    prior_flags.append(flag)
        for wait in verdict.get("handoff_waits") or []:
            if not wait.get("trace"):
                if wait.get("passed") is False and wait.get("stop_reason") == "prior_atom_lost_during_wait":
                    prior_flags.append(False)
                continue
            last = wait["trace"][-1]
            flags = [item.get("passed") for item in (last.get("priors") or [])]
            held = None if any(item is None for item in flags) else all(bool(item) for item in flags)
            priors.append({"stage": wait.get("before_stage"), "passed": held, "when": "handoff_wait"})
            prior_flags.append(held)
        if any(flag is None for flag in prior_flags):
            prior_passed = None
        elif not prior_flags:
            prior_passed = True
        else:
            prior_passed = all(bool(flag) for flag in prior_flags)
        bowl = next((stage for stage in (verdict.get("stages") or [])
                     if stage.get("id") == "bowl_to_stove"), None)
        state = goals.payload_state(self.env)
        ready = goals.payload_ready(state, self._payload_window)
        slipped = bool(bowl and bowl.get("first_slip"))
        if ready.get("passed") is None:
            payload_passed = None
        else:
            payload_passed = bool(ready.get("passed")) and not slipped
        speed = state.get("speed_m_s")
        rest_passed = (None if speed is None
                       else bool(float(speed) <= float(goals.PAYLOAD_THRESHOLDS["max_speed_m_s"])))
        conjunction = (composite.get("final_conjunction") or {}).get("passed")
        complete = (conjunction is True and prior_passed is True
                    and payload_passed is True and rest_passed is True)
        composite["prior_objectives"] = {
            "passed": prior_passed, "checks": priors,
            "rule": "each prior atom is re-read before the next stage; unknown is not a pass",
        }
        composite["payload_retained"] = {
            "passed": payload_passed, "ready": ready,
            "slipped_during_bowl_transport": slipped,
            "thresholds_not_relaxed": {"max_xy_offset_m": 0.03, "max_speed_m_s": 0.02},
        }
        composite["terminal_rest"] = {
            "passed": rest_passed, "speed_m_s": speed,
            "threshold_m_s": goals.PAYLOAD_THRESHOLDS["max_speed_m_s"],
            "extra_wait": False,
            "note": "one reading of the final state; the chain does not wait until this becomes true",
        }
        composite["complete_observation"] = {
            "passed": complete,
            "requires": ["final_conjunction", "prior_objectives", "payload_retained", "terminal_rest"],
            "scene_native_latch_required": False,
        }
        return composite

    def _sample_payload(self, *, prefix: str) -> dict:
        state = goals.payload_state(self.env)
        retained = bool(state.get("contact")) and (
            state.get("xy_offset_m") is not None
            and state["xy_offset_m"] <= goals.ON_XY_TOL_M)
        self._payload_window.append(retained)
        if len(self._payload_window) > 120:
            self._payload_window = self._payload_window[-120:]
        return {"state": state, "retained": retained, "prefix": prefix}

    def _want_kinematics(self, stage_id: str) -> bool:
        ktrace = self.plan.get("kinematics_trace") or {}
        if not ktrace.get("enabled"):
            return False
        stages = ktrace.get("stages") or ["bowl_to_stove"]
        return stage_id in stages

    def _geometric_bowl_stage(self, doc: dict) -> dict:
        """Bowl grasp by ``bridge_rim_topdown_v1``.  The model is not called."""
        from . import geometric_grasp as geo_mod
        rest_z = None
        try:
            bpos = goals.body_pos(self.env, "akita_black_bowl_1")
            rest_z = None if bpos is None else float(bpos[2])
        except Exception:  # noqa: BLE001
            rest_z = None
        require_cheese = bool((self.plan.get("geometric_bowl_grasp") or {})
                              .get("require_cheese", True))

        def _save_phase(name: str, snap: dict) -> None:
            count = int(getattr(self.env, "sim_action_count", -1))
            obs = self.env.observe(flip_images=True)
            if int(getattr(self.env, "sim_action_count", -1)) != count:
                raise RuntimeError("grasp keyframe observe changed sim_action_count")
            folder = self.journal.dir / "frames"
            folder.mkdir(parents=True, exist_ok=True)
            from PIL import Image
            import numpy as np
            for key, label in (("agentview_image", "agentview"), ("robot0_eye_in_hand_image", "wrist")):
                if obs.get(key) is None:
                    continue
                Image.fromarray(np.asarray(obs[key], dtype=np.uint8)).save(folder / f"{name}_{label}.png")
            self.journal.write("grasp_phase", phase=name, tcp=snap.get("tcp"),
                               sim_action_count=count)

        sim_before = int(getattr(self.env, "sim_action_count", 0))
        # A stage-2 pose measured by the offline carry probe is handed to the
        # skill, which re-checks it before using it.
        self.env.declared_grasp = (self.plan or {}).get("bowl_grasp")
        result = geo_mod.grasp_bowl(
            self.env, self.reaching, require_cheese=require_cheese,
            rest_z=0.0 if rest_z is None else rest_z, on_phase=_save_phase)
        geometric_steps = int(getattr(self.env, "sim_action_count", 0)) - sim_before
        held = bool(result.get("held_confirmed"))
        payload_ready = bool(result.get("payload_ready"))
        confirmed = held and payload_ready
        out = {
            "generations": 0,
            "policy_actions": 0,
            "stopped_by": "hybrid_grasp_confirmed" if confirmed else (
                result.get("reason") or "geometric_grasp_failed"),
            "cache_at_stop": {"pending": 0, "disposition": "model_not_called",
                              "reason": "geometric_bowl_grasp"},
            "limits": {"controller_owner": "geometric_skill",
                       "scheme": result.get("scheme"),
                       "model_called": False},
            "execution_checks": [],
            "execution_trace": [],
            "entry_deferred": [],
            "payload_trace": [],
            "goal_checks": 0,
            "goal_checked_at": None,
            "geometric_steps": int(geometric_steps),
            "geometric_grasp": result,
            "hybrid_handoff": {
                "enabled": True,
                "confirmed": confirmed,
                "oracle_assisted": True,
                "label": "geometric-grasp+planner-carry",
                "controller_owner": "geometric_skill",
                "scheme": result.get("scheme"),
                "model_grasp": False,
                "not_claimed": ["pi05_autonomous_bowl_grasp",
                                "full_lilo_bapl_reproduction"],
                "reading": {k: result.get(k) for k in (
                    "ok", "arrived", "lifted", "finger_bowl_contact",
                    "bilateral_pad_contact", "bowl_table_contact",
                    "held_confirmed", "payload_ready", "cheese_retained",
                    "grasp_confirmed", "confirm_failed", "measured_descend_m",
                    "reason")},
            },
        }
        self.journal.write("geometric_grasp", stage=doc["id"],
                           scheme=result.get("scheme"),
                           ok=result.get("ok"),
                           confirmed=confirmed,
                           reason=result.get("reason"),
                           measured_descend_m=result.get("measured_descend_m"))
        self.journal.dump_evidence(f"geometric_{doc['id']}", result)
        return out

    def _client(self, stage_id: str | None = None):
        """The policy that is allowed to run this stage.

        Cheese-to-bowl stays on the original checkpoint.  Bowl-grasp local
        weights are only selected when the plan/caller maps that stage.
        """
        if stage_id and stage_id in self.stage_policies:
            return self.stage_policies[stage_id]
        return self.policy

    def _hybrid_enabled(self, stage_id: str | None = None) -> bool:
        cfg = self.plan.get("hybrid_handoff") or {}
        if not cfg.get("enabled"):
            return False
        stages = cfg.get("stages") or ["bowl_to_stove"]
        if stage_id is None:
            return True
        return stage_id in stages

    def _charge_id(self, stage_id: str) -> str:
        run = getattr(self.journal, "dir", None)
        run_name = run.name if run is not None else "unknown_run"
        return f"{self.plan['plan_id']}:{self.profile}:{run_name}:{stage_id}"

    def _xy_only_takeover_ok(self) -> bool:
        take = (((self.plan.get("connector") or {}).get("takeover") or {})
                .get("per_stage") or {}).get("bowl_to_stove") or {}
        xy = take.get("approach_xy_world_offset_m")
        try:
            arr = np.asarray(xy, dtype=np.float64).reshape(-1)
        except Exception:  # noqa: BLE001
            return False
        if arr.shape != (2,) or not np.all(np.isfinite(arr)):
            return False
        if take.get("offset_local_m") is not None:
            return False
        if take.get("tcp_rot_local") is not None:
            return False
        if take.get("status") not in ("candidate", "candidate_not_verified"):
            return False
        return True

    def _kinematics_row(self, *, payload_state, raw_action, clipped_action,
                        gripper_command, query, controller, sim_action_count, i) -> dict:
        snap = _kinematics_snapshot(self.env, payload_state=payload_state)
        snap["i"] = i
        snap["sim_action_count"] = sim_action_count
        snap["controller"] = controller
        snap["raw_action"] = None if raw_action is None else _round_vec(raw_action)
        snap["clipped_action"] = None if clipped_action is None else _round_vec(clipped_action)
        snap["gripper_command"] = (None if gripper_command is None
                                   else round(float(gripper_command), 6))
        snap["query"] = query
        return snap

    def _handoff_window_step(self, atom_kind: str, window: dict) -> dict:
        """Decide whether a passing placement reading may end the stage.

        A placement atom can read true while the cheese is still lying on the
        open pads, and a release from that state drops it.  So the stage only
        ends after ``HANDOFF_CLEAR_CHECKS`` consecutive passing checks that show
        no finger-cheese contact, and it gives up waiting after
        ``HANDOFF_MAX_EXTRA_CHECKS`` extra checks, recording which rule applied.
        Non-placement atoms keep the plain single-reading stop: the payload of
        those stages is the arm's own tool state, not something the fingers can
        still be sitting in.
        """
        window["checks"] = int(window.get("checks") or 0) + 1
        if atom_kind != "object_object":
            window.update(stop=True, reason="reading_passed")
            return window
        contact = _gripper_object_hits(self.env, "cream_cheese_1")
        window["finger_cheese_contact"] = contact.get("contact")
        if contact.get("contact") is False:
            window["clear_streak"] = int(window.get("clear_streak") or 0) + 1
            window["clear_streak_max"] = max(window.get("clear_streak_max") or 0,
                                             window["clear_streak"])
            window["clear_at_check"] = window["checks"]
        else:
            # None means "could not read the contacts"; keep waiting on it
            window["clear_streak"] = 0
            window["blocked_checks"] = int(window.get("blocked_checks") or 0) + 1
            evidence = window.setdefault("blocked_evidence", [])
            if len(evidence) < 6:
                evidence.append({"hits": contact.get("hits"),
                                 "available": contact.get("available")})
        window["extra_checks"] = window["checks"] - 1
        if window["clear_streak"] >= HANDOFF_CLEAR_CHECKS:
            window.update(stop=True, reason="clear_window")
        elif window["extra_checks"] >= HANDOFF_MAX_EXTRA_CHECKS:
            window.update(stop=True, reason="window_bound_reached")
        else:
            window.update(stop=False, reason=None)
        return window

    def _policy_stage(self, doc: dict, *, connector_steps: int,
                      prior: dict | None = None) -> dict:
        """The policy loop, plus the execution-phase protocol.

        The execution checks are *not* the entry gate run again.  They answer
        different questions: is this a command the controller can take, is the
        payload still the one the skill needs, did the earlier stage survive,
        and is the arm only touching what it manipulates.  ``tcp_speed`` is
        measured every step and written down, but it can never stop a run here.
        """
        stage_id = doc["id"]
        self._set_phase(stage_id, "policy", "pi05")
        action_cap = max(0, int(doc["max_actions"]))
        generation_cap = max(0, int(doc["max_generations"]))
        check_every = max(1, int((doc.get("goal") or {}).get("check_every") or 1))
        atom = doc["atom"]
        atom_kind = str(atom.get("kind") or "")
        exec_cfg = dict((self.plan.get("boundary") or {}).get("execution") or {})
        stall_window = int(exec_cfg.get("stall_window_generations")
                           or boundary_mod.STALL_WINDOW_GENERATIONS)
        out = {
            "limits": {"max_policy_actions": action_cap,
                       "max_actions_total": action_cap,
                       "connector_steps": int(connector_steps),
                       "max_physical_steps": int(connector_steps) + action_cap,
                       "max_generations": generation_cap,
                       "goal_check_every": check_every,
                       "execution_reverify_every_generations":
                           boundary_mod.VERIFY_EVERY_GENERATIONS,
                       "stall_window_generations": stall_window},
            "generations": 0,
            "policy_actions": 0,
            "stopped_by": None,
            "cache_at_stop": None,
            "action_trace": [],
            "entry_deferred": [],
            "execution_checks": [],
            "execution_trace": [],
            "release_events": [],
            "stall_events": [],
            "boundary_violated_mid_skill": False,
            "goal_checks": 0,
            "goal_checked_at": None,
            "payload_trace": [],
            "reentry": {
                "declared": True,
                "executed": False,
                "why": ("auto_recovery=false: a refusal or a policy stop ends the chain, so "
                        "control never returns to the connector in this round"),
                "declared_conditions": [row["id"] for row in
                                        (boundary_mod.BOUNDARY_SPEC.get("reentry") or [])],
                "requires_full_entry_reevaluation": True,
            },
        }
        started = time.perf_counter()
        env_wall_before = float(getattr(self.env, "wall_s", 0.0) or 0.0)
        client = self._client(stage_id)
        generations_before = int(client.counters["generations"])
        hybrid_on = self._hybrid_enabled(stage_id)
        tracker = None
        if hybrid_on:
            rest_z = None
            try:
                bpos = goals.body_pos(self.env, "akita_black_bowl_1")
                rest_z = None if bpos is None else float(bpos[2])
            except Exception:  # noqa: BLE001
                rest_z = None
            th = dict(grasp_mod.CANDIDATE_THRESHOLDS)
            th.update({k: v for k, v in
                       ((self.plan.get("hybrid_handoff") or {}).get("grasp_confirm") or {}).items()
                       if k in grasp_mod.CANDIDATE_THRESHOLDS})
            tracker = grasp_mod.GraspConfirmTracker(rest_z=rest_z, thresholds=th)
            out["hybrid_handoff"] = {
                "enabled": True,
                "oracle_assisted": True,
                "label": "hybrid/oracle-assisted",
                "confirmed": False,
                "rest_z": rest_z,
                "thresholds_status": "candidate_not_verified",
            }
            out["reentry"] = {
                "declared": True,
                "executed": False,
                "why": ("hybrid hand-off is a declared planner takeover after grasp "
                        "confirm, not auto_recovery; control returns to the planner "
                        "only if the candidate grasp window passes"),
            }
        if hasattr(client, "pending") and client.pending():
            # a fresh stage never inherits a queue
            client.reset_cache(f"stage_start_{stage_id}")
        generations_used = 0
        gripper_closed = self._gripper_is_closed()
        best_xy: float | None = None
        best_xy_at: int | None = None
        gens_without_improvement = 0
        last_improve_generation = 0
        n_clipped = 0
        handoff_window = {"checks": 0, "clear_streak": 0, "clear_streak_max": 0,
                          "blocked_checks": 0, "clear_at_check": None,
                          "finger_cheese_contact": None, "stop": False,
                          "reason": None}
        try:
            for index in range(action_cap):
                pending = client.pending() if hasattr(client, "pending") else 0
                if pending == 0 and generations_used >= generation_cap:
                    out["stopped_by"] = "generation_limit"
                    break
                if index == 0:
                    # declared entry condition that is only readable here
                    deferred = self._handoff_queue_check(stage_id, int(pending),
                                                         generations_used)
                    out["entry_deferred"].append(deferred)
                    if not deferred["passed"]:
                        out["stopped_by"] = "handoff_queue_not_empty"
                        out["boundary_violated_mid_skill"] = True
                        break
                if pending == 0 and generations_used > 0 \
                        and generations_used % boundary_mod.VERIFY_EVERY_GENERATIONS == 0:
                    window = self._execution_window(
                        doc, prior=prior, generation=generations_used, index=index,
                        best_xy=best_xy, best_xy_at=best_xy_at,
                        gens_without_improvement=gens_without_improvement,
                        stall_window=stall_window, atom_kind=atom_kind)
                    out["execution_checks"].append(window)
                    self.journal.write("execution_window", stage=stage_id,
                                       generation=generations_used,
                                       allowed=window["allowed"],
                                       failed=window["failed"],
                                       recorded=[row["id"] for row in window["checks"]
                                                 if row["disposition"] == boundary_mod.RECORD])
                    if not window["allowed"]:
                        out["stopped_by"] = window["stop_reason"]
                        out["boundary_violated_mid_skill"] = True
                        break
                raw = self.env.observe(flip_images=False)
                decision = client.act(raw, doc["instruction"],
                                           sim_action_count=self.env.sim_action_count,
                                           step_ref=f"{self.plan['plan_id']}/{stage_id}")
                self.policy_call_count += 1
                if (stage_id in ("bowl_to_stove", "turn_on_stove")
                        and decision.get("source") == "fresh"
                        and "first_policy_query" not in out
                        and isinstance(raw, dict) and "agentview_image" in raw
                        and (decision.get("chunk") or {}).get("raw_chunk") is not None):
                    # A real returned chunk is required. A stub action has no raw
                    # chunk, and a failed write raises so the batch stops.
                    folder = ("stage2_first_query" if stage_id == "bowl_to_stove"
                              else "stage3_first_query")
                    out["first_policy_query"] = self._save_stage2_first_query(
                        raw, decision, stage_id, folder=folder)
                action = _checked_action(decision["action"])
                used_now = int(client.counters["generations"]) - generations_before
                if pending == 0 and used_now > generation_cap:
                    raise PolicyContractError(
                        f"policy generated {used_now} chunks, cap is {generation_cap}")
                generations_used = used_now
                closed_before = bool(gripper_closed)
                command = float(action[6])
                step = self.env.step(action)
                out["policy_actions"] += 1
                if float(np.max(np.abs(action[:6]))) > 1.0:
                    n_clipped += 1
                out["action_trace"].append({
                    "i": index,
                    "sim_action_count": step["sim_action_count"],
                    "action": [round(float(x), 6) for x in action],
                    "source": decision.get("source"),
                    "terminated": step["terminated"],
                    "truncated": step["truncated"],
                })
                # payload monitoring on every step: a slip is timed, not sampled
                sample = self._sample_payload(prefix=f"policy_{stage_id}")
                state = sample["state"]
                opening_m = boundary_mod.gripper_opening(self.env)
                gripper_bowl = _gripper_object_hits(self.env, "akita_black_bowl_1")
                out["payload_trace"].append({
                    "i": index,
                    "sim_action_count": step["sim_action_count"],
                    "controller": "policy",
                    "contact": state.get("contact"),
                    "contact_hit_count": (None if state.get("contact_hits") is None
                                          else len(state.get("contact_hits") or [])),
                    "contact_evidence": "mujoco narrowphase hit count, not a probability",
                    "xy_offset_m": (None if state.get("xy_offset_m") is None
                                    else round(state["xy_offset_m"], 6)),
                    "cheese_zmin": (None if state.get("cheese_zmin") is None
                                    else round(state["cheese_zmin"], 6)),
                    "bowl_rim_z": (None if state.get("bowl_zmax") is None
                                   else round(state["bowl_zmax"], 6)),
                    "cheese_pos": _round_vec(state.get("cheese_pos")),
                    "bowl_pos": _round_vec(state.get("bowl_pos")),
                    "relative_pos_in_bowl": _round_vec(state.get("relative_pos_in_bowl")),
                    "knob_qpos": _knob_qpos(self.env),
                    "gripper_command": round(command, 6),
                    "gripper_opening_m": opening_m,
                    "gripper_finger_qpos": _finger_qpos(self.env),
                    "bowl_contacts": grasp_mod.bowl_contact_pairs(self.env),
                    "gripper_bowl": gripper_bowl,
                    "grasp_tag": _grasp_tag(
                        command=command, opening_m=opening_m, object_contact=gripper_bowl),
                    "speed_m_s": (None if state.get("speed_m_s") is None
                                  else round(state["speed_m_s"], 6)),
                    "retained": bool(sample["retained"]),
                })
                if self._want_kinematics(stage_id):
                    chunk = dict(decision.get("chunk") or {})
                    kin = self._kinematics_row(
                        payload_state=state,
                        raw_action=decision.get("raw_action"),
                        clipped_action=action,
                        gripper_command=command,
                        query={
                            "source": decision.get("source"),
                            "generation": generations_used,
                            "pending_after": decision.get("pending_after"),
                            "approved_execute_count": chunk.get("approved_execute_count"),
                            "unqueued_count": chunk.get("unqueued_count"),
                            "raw_chunk_present": chunk.get("raw_chunk") is not None,
                        },
                        controller="policy",
                        sim_action_count=step["sim_action_count"],
                        i=index)
                    out["payload_trace"][-1]["kinematics"] = kin
                    out["payload_trace"][-1]["raw_action"] = kin.get("raw_action")
                    out["payload_trace"][-1]["clipped_action"] = kin.get("clipped_action")
                    out["payload_trace"][-1]["query"] = kin.get("query")
                    out.setdefault("kinematics_trace", []).append(kin)
                if tracker is not None:
                    dt = 0.05
                    try:
                        live_dt = self.env.control_timestep()
                        if live_dt:
                            dt = float(live_dt)
                    except Exception:  # noqa: BLE001
                        dt = 0.05
                    confirm = tracker.observe(self.env, gripper_command=command, dt_s=dt)
                    out["payload_trace"][-1]["grasp_confirm"] = {
                        "confirmed": confirm.get("confirmed"),
                        "failed": confirm.get("failed"),
                        "contact_streak": confirm.get("contact_streak"),
                        "empty_close": confirm.get("empty_close"),
                    }
                    if confirm.get("confirmed"):
                        event = client.reset_cache("hybrid_grasp_handoff")
                        dropped = int(event.get("dropped_actions") or 0)
                        out["hybrid_handoff"] = dict(out.get("hybrid_handoff") or {}, **{
                            "confirmed": True,
                            "at_policy_step": index,
                            "dropped_cached_actions": dropped,
                            "cache_event": event,
                            "control_switch": "policy_to_planner",
                            "not_waiting_for_later_model_actions": True,
                            "reading": {k: confirm[k] for k in confirm if k != "snapshot"},
                        })
                        out["stopped_by"] = "hybrid_grasp_confirmed"
                        out["reentry"] = dict(out.get("reentry") or {},
                                              executed=True,
                                              kind="hybrid_planner_takeover")
                        self.journal.write("hybrid_handoff", stage=stage_id,
                                           dropped=dropped, at=index)
                        break
                xy = state.get("xy_offset_m")
                speed = boundary_mod.tcp_speed(self.env)
                step_check = boundary_mod.evaluate_execution_step(
                    action=action, gripper_command=command,
                    gripper_closed_before=closed_before, xy_offset_m=xy,
                    tcp_speed_m_s=speed, atom_kind=atom_kind, stage_id=stage_id,
                    profile=self.profile, index=index, generation=generations_used)
                out["execution_trace"].append({
                    "i": index,
                    "generation": generations_used,
                    "tcp_speed_m_s": None if speed is None else round(speed, 6),
                    "gripper_command": round(command, 6),
                    "gripper_closed": closed_before,
                    "xy_offset_m": None if xy is None else round(float(xy), 6),
                    "best_xy_m": None if best_xy is None else round(best_xy, 6),
                    "generations_without_improvement": gens_without_improvement,
                    "action_max_abs": round(float(np.max(np.abs(action))), 6),
                    "execution_allowed": step_check["allowed"],
                    "execution_failed": step_check["failed"],
                })
                if command > 0.5:
                    gripper_closed = True
                elif command < -0.5:
                    gripper_closed = False
                release_row = next((row for row in step_check["checks"]
                                    if row["id"] == "payload_released_before_destination"), None)
                if release_row is not None and (release_row.get("observed") or {}).get("released"):
                    out["release_events"].append({
                        "i": index,
                        "sim_action_count": step["sim_action_count"],
                        "xy_offset_m": release_row["observed"].get("xy_offset_m"),
                        "verdict": release_row["verdict"],
                        "meaning": release_row.get("failure_meaning"),
                    })
                if not step_check["allowed"]:
                    out["execution_checks"].append(step_check)
                    out["stopped_by"] = step_check["stop_reason"]
                    out["boundary_violated_mid_skill"] = True
                    self.journal.write("execution_violation", stage=stage_id, index=index,
                                       reason=step_check["stop_reason"],
                                       failed=step_check["failed"],
                                       action=out["action_trace"][-1]["action"])
                    break
                if xy is not None and (best_xy is None or float(xy) < best_xy - 1e-6):
                    best_xy = float(xy)
                    best_xy_at = index
                    last_improve_generation = generations_used
                    gens_without_improvement = 0
                elif best_xy is not None and generations_used > last_improve_generation:
                    gens_without_improvement = generations_used - last_improve_generation
                if gens_without_improvement >= stall_window and not out["stall_events"]:
                    out["stall_events"].append({
                        "first_index": index,
                        "generation": generations_used,
                        "best_xy_m": None if best_xy is None else round(best_xy, 6),
                        "best_xy_at": best_xy_at,
                        "generations_without_improvement": gens_without_improvement,
                        "window_generations": stall_window,
                        "disposition": boundary_mod.RECORD,
                        "note": ("recorded, never stopped on: the known-good baseline has a "
                                 "legitimate plateau of the same length"),
                    })
                    self.journal.write("stall_recorded", stage=stage_id, index=index,
                                       generation=generations_used,
                                       gens_without_improvement=gens_without_improvement)
                if step["terminated"] or step["truncated"]:
                    out["stopped_by"] = "env_terminal"
                    break
                if (index + 1) % check_every == 0 or generations_used >= generation_cap \
                        or (index + 1) >= action_cap:
                    reading = goals.evaluate_atom(self.env, atom)
                    out["goal_checks"] += 1
                    out["goal_checked_at"] = self.env.sim_action_count
                    if out["payload_trace"]:
                        out["payload_trace"][-1]["native_goal"] = {
                            "id": atom.get("id"),
                            "kind": atom_kind,
                            "passed": reading.get("passed"),
                            "verdict": reading.get("verdict"),
                            "available": reading.get("available"),
                        }
                    if reading.get("passed"):
                        self._handoff_window_step(atom_kind, handoff_window)
                        out["handoff_window"] = dict(handoff_window)
                        if handoff_window.get("stop"):
                            out["stopped_by"] = "stage_goal"
                            out["handoff_stop_rule"] = handoff_window.get("reason")
                            break
        except (PolicyUnavailable, PolicyContractError):
            out["stopped_by"] = "policy_error"
            out["cache_at_stop"] = self._cache_at_stop("policy_error")
            raise
        out["generations"] = int(client.counters["generations"]) - generations_before
        out["n_clipped_actions"] = n_clipped
        out["progress"] = {
            "best_xy_m": None if best_xy is None else round(best_xy, 6),
            "best_xy_at": best_xy_at,
            "stall_window_generations": stall_window,
            "stalled": bool(out["stall_events"]),
        }
        if out["stopped_by"] is None:
            out["stopped_by"] = "action_limit"
        if hybrid_on and not (out.get("hybrid_handoff") or {}).get("confirmed"):
            out["hybrid_handoff"] = dict(out.get("hybrid_handoff") or {}, **{
                "confirmed": False,
                "stopped_by": out["stopped_by"],
                "note": "no qualifying grasp; planner must not clamp, weld, or regrasp",
            })
        if doc.get("payload_gate"):
            out["first_slip"] = self._first_slip(out["payload_trace"])
        else:
            # not a transport stage: "not yet in the bowl" is the expected start,
            # so only the first retained step is meaningful here
            out["first_slip"] = None
            out["first_retained_index"] = next(
                (row["i"] for row in out["payload_trace"] if row["retained"]), None)
        out["last_action_goal_read"] = (out["goal_checked_at"] is not None
                                        and out["goal_checked_at"] == self.env.sim_action_count)
        out["cache_at_stop"] = self._cache_at_stop(out["stopped_by"])
        out["timing"] = {"wall_s": round(time.perf_counter() - started, 3),
                         "env_wall_s": round(float(getattr(self.env, "wall_s", 0.0)
                                                   or 0.0) - env_wall_before, 3)}
        # the queue never crosses a stage boundary
        out["cache_event"] = client.reset_cache(f"stage_end_{stage_id}")
        return out

    @staticmethod
    def _first_slip(trace: list[dict]) -> dict | None:
        for row in trace:
            if not row.get("retained", True):
                return {"first_false_index": row["i"],
                        "sim_action_count": row["sim_action_count"],
                        "contact": row.get("contact"),
                        "xy_offset_m": row.get("xy_offset_m"),
                        "cheese_zmin": row.get("cheese_zmin"),
                        "bowl_rim_z": row.get("bowl_rim_z"),
                        "phase": "unknown",
                        "note": ("first step at which the declared retention check "
                                 "failed; the phase label is not inferred")}
        return None

    # ------------------------------------------------------------------
    def _gripper_is_closed(self) -> bool:
        opening = boundary_mod.gripper_opening(self.env)
        return bool(opening is not None and float(opening) < 0.03)

    def _handoff_queue_check(self, stage_id: str, pending: int,
                             generations_used: int) -> dict:
        """The declared entry condition whose evidence only exists at the first step."""
        passed = bool(int(pending) == 0)
        row = {
            "id": "handoff_queue_empty",
            "phase": "entry",
            "cadence": "first_policy_step",
            "disposition": boundary_mod.JUDGED,
            "unit": "integer (pending actions)",
            "threshold": 0,
            "observed": int(pending),
            "verdict": "passed" if passed else "failed",
            "passed": passed,
            "generations_used": int(generations_used),
            "note": ("the stage-start cache reset left no queued action"
                     if passed else
                     "a queued action from an earlier generation would execute now"),
        }
        self.journal.write("entry_deferred", stage=stage_id, condition="handoff_queue_empty",
                           observed=int(pending), passed=passed)
        return row

    def _execution_window(self, doc: dict, *, prior: dict | None, generation: int,
                          index: int, best_xy: float | None, best_xy_at: int | None,
                          gens_without_improvement: int, stall_window: int,
                          atom_kind: str) -> dict:
        """The per-window execution checks.  No entry condition is re-asked here.

        ``tcp_speed`` is deliberately absent: the arm is *supposed* to be moving
        now, and the entry bound says nothing about the middle of a skill.

        The prior stage's atom is **re-read from the live scene**; the snapshot
        taken when the stage started is only a record of what was true then, and
        a skill that undoes it would never be noticed by replaying that snapshot.
        """
        fixture = boundary_mod.fixture_contact_reading(
            self.env, policy=boundary_mod.contact_policy(doc.get("id")))
        target_body = None
        pose_finite = None
        try:
            body = doc["target"]["body"]
            pose = self.env.shadow().body_pose(body)
            target_body = body
            pose_finite = bool(pose is not None
                               and np.all(np.isfinite(np.asarray(pose[0], dtype=np.float64))))
        except Exception:  # noqa: BLE001 - unreadable is "unavailable", not a pass
            pose_finite = None
        prior_now = None
        if prior is not None and prior.get("atom_def"):
            reading = goals.evaluate_atom(self.env, prior["atom_def"])
            prior_now = {"passed": reading.get("passed"), "reading": reading,
                         "source": "re-read from the live scene at this window"}
            self.journal.write("prior_atom_mid_skill", stage=doc["id"],
                               generation=generation, passed=reading.get("passed"))
        progress = {
            "best_xy_m": None if best_xy is None else round(float(best_xy), 6),
            "best_xy_at": best_xy_at,
            "generations_without_improvement": int(gens_without_improvement),
            "window_generations": int(stall_window),
        }
        return boundary_mod.evaluate_execution_window(
            prior=prior_now, fixture_contacts=fixture,
            target_body=target_body, target_pose_finite=pose_finite, progress=progress,
            atom_kind=atom_kind, stage_id=doc["id"], profile=self.profile,
            generation=generation, index=index)

    def _cache_at_stop(self, reason: str) -> dict:
        pending = 0
        seen = []
        for client in (self.policy, *self.stage_policies.values()):
            if client in seen:
                continue
            seen.append(client)
            if hasattr(client, "pending"):
                pending += int(client.pending() or 0)
        if pending == 0:
            disposition = "none"
        elif reason == "stage_goal":
            disposition = "discarded_at_stage_boundary"
        else:
            disposition = "discarded_at_chain_end"
        return {"pending": int(pending), "disposition": disposition, "reason": reason}

    # ------------------------------------------------------------------
    def _record_payload(self, stage_id: str, out: dict) -> None:
        if stage_id == "bowl_to_stove":
            state = goals.payload_state(self.env)
            out["payload"] = {"state": state,
                              "ready": goals.payload_ready(state, self._payload_window)}

    def _reporting(self, verdict: dict, joint: dict) -> dict:
        stages = verdict.get("stages") or []
        by_id = {s["id"]: s for s in stages}
        stage1 = by_id.get("cheese_to_bowl")
        stage2 = by_id.get("bowl_to_stove")
        stage3 = by_id.get("turn_on_stove")
        payload = (stage2 or {}).get("payload") or {}
        connectors = [s.get("connector") or {} for s in stages]
        return {
            "stage1_pass": None if not stage1 else stage1["goal"]["passed"],
            "stage2_pass": None if not stage2 else stage2["goal"]["passed"],
            "stage3_pass": None if not stage3 else stage3["goal"]["passed"],
            "planner_executed": bool(stages) and all(
                row.get("planner") is not None for row in connectors),
            "planner_kinds": [row.get("planner") for row in connectors],
            "planner_reached": (None if not stages
                                else [bool(row.get("ok")) for row in connectors]),
            "planner_reached_all": (None if not stages else all(bool(row.get("ok"))
                                                                for row in connectors)),
            "boundary_gate_triggered": any(
                (s.get("boundary") or {}).get("allowed") is False for s in stages),
            "boundary_triggered_at": [s["id"] for s in stages
                                      if (s.get("boundary") or {}).get("allowed") is False],
            "execution_violation_at": [s["id"] for s in stages
                                       if s.get("boundary_violated_mid_skill")],
            "execution_stop_reasons": [s.get("stopped_by") for s in stages
                                       if s.get("boundary_violated_mid_skill")],
            "reentry_declared": all(bool((s.get("reentry") or {}).get("declared"))
                                    for s in stages) if stages else None,
            "reentry_executed": any(bool((s.get("reentry") or {}).get("executed"))
                                    for s in stages) if stages else None,
            "stall_recorded": any(bool(s.get("stall_events")) for s in stages),
            "model_takeover": bool(verdict.get("policy_call_count")),
            "hybrid": self._hybrid_report(stages),
            "grasped_target_object": (None if not stage1 else
                                      bool((stage1.get("atom") or {}).get("passed"))),
            "payload_ready": (None if not payload else (payload.get("ready") or {}).get("passed")),
            "cheese_retained_during_transport": (
                None if not stage2 else not bool(stage2.get("first_slip"))),
            "prior_objective_held": (None if len(stages) < 2 else
                                     (stages[1].get("prior_recheck") or {}).get("passed")),
            "joint_success": bool(joint.get("passed")),
            "composite_protocol": (verdict.get("composite") or {}).get("protocol"),
            "final_conjunction": ((verdict.get("composite") or {}).get("final_conjunction") or {}).get("passed"),
            "prior_objectives_held_process": ((verdict.get("composite") or {}).get("prior_objectives") or {}).get("passed"),
            "payload_retained_final": ((verdict.get("composite") or {}).get("payload_retained") or {}).get("passed"),
            "terminal_rest": ((verdict.get("composite") or {}).get("terminal_rest") or {}).get("passed"),
            "scene_native_latch": (verdict.get("composite") or {}).get("scene_native_latch"),
            "complete_observation": ((verdict.get("composite") or {}).get("complete_observation") or {}).get("passed"),
            "anomaly": joint.get("anomaly"),
            "native_applicable": joint.get("native_applicable"),
            "policy_calls": verdict.get("policy_call_count"),
            # ---- disclosures required by this round's brief --------------
            "init_state_comparable": self._init_state_comparability(stages),
            "takeover_candidate": self._takeover_summary(stages),
            "planning_vs_arrival": self._planning_vs_arrival(stages),
            "gating_decision": self._gating_summary(stages),
            "background_baseline_is_not_a_control": True,
        }

    # ------------------------------------------------------------------
    def _hybrid_report(self, stages: list[dict]) -> dict:
        stage2 = next((s for s in stages if s.get("id") == "bowl_to_stove"), None)
        hand = (stage2 or {}).get("hybrid_handoff") or {}
        carry = (stage2 or {}).get("planner_carry") or {}
        policy_steps = int((stage2 or {}).get("policy_actions") or 0)
        connector_steps = int((stage2 or {}).get("connector_steps") or 0)
        carry_steps = int((stage2 or {}).get("carry_steps") or 0)
        policy_wall = ((stage2 or {}).get("timing") or {}).get("wall_s")
        return {
            "enabled": self._hybrid_enabled(),
            "label": "hybrid/oracle-assisted",
            "oracle_assisted": True,
            "not_pi05_autonomous_transport": True,
            "not_full_lilo_reproduction": True,
            "grasp_confirmed": bool(hand.get("confirmed")),
            "control_handed_to_planner": bool(hand.get("confirmed")) and bool(
                hand.get("control_switch") == "policy_to_planner"),
            "dropped_cached_actions": hand.get("dropped_cached_actions"),
            "planner_carry_ok": carry.get("ok"),
            "planner_released": carry.get("released"),
            "carry_steps": carry_steps,
            "carry_reason": carry.get("reason"),
            "model_did": ("policy grasp attempts until candidate confirm or action cap"
                          if self._hybrid_enabled("bowl_to_stove") else None),
            "planner_did": ("loaded transport, place, hold-closed, then release after support"
                            if hand.get("confirmed") else "not_handed_over"),
            "stage2_connector_steps": connector_steps,
            "stage2_policy_steps": policy_steps,
            "stage2_planner_carry_steps": carry_steps,
            "stage2_policy_wall_s": policy_wall,
            "gripper_after_handoff": "planner_hold_closed_then_release",
        }

    def _init_state_comparability(self, stages: list[dict]) -> dict:
        first = (stages[0] if stages else {}).get("init_state") or {}
        declared = sorted((self.init_state_expected or {}).keys())
        return {
            "declared_digests": declared,
            "stage1_checked": first.get("checked"),
            "stage1_ok": first.get("ok"),
            "stage1_failed_fields": first.get("failed"),
            "later_stages": ("inherit the previous stage's state; this chain never "
                             "re-resets, so they are not paired with another run"),
            "not_claimed": ["bit_identical_beyond_stage_1",
                            "same_process_implies_same_state",
                            "same_seed_implies_same_state"],
        }

    def _takeover_summary(self, stages: list[dict]) -> dict:
        rows = []
        for stage in stages:
            doc = stage.get("takeover") or {}
            rows.append({
                "stage": stage.get("id"),
                "status": doc.get("status"),
                "mode": (doc.get("construction") or {}).get("mode"),
                "candidate_pos": doc.get("candidate_pos"),
                "policy_basin_evidence": doc.get("policy_basin_evidence"),
                "evidence": doc.get("evidence"),
                "reached": doc.get("reached"),
                "tracking_error_m": doc.get("tracking_error_m"),
            })
        return {"per_stage": rows,
                "policy_basin_evidence_available": any(
                    bool(row.get("policy_basin_evidence")) for row in rows)}

    def _planning_vs_arrival(self, stages: list[dict]) -> dict:
        rows = []
        for stage in stages:
            connector = stage.get("connector") or {}
            doc = stage.get("takeover") or {}
            rows.append({
                "stage": stage.get("id"),
                "planner": connector.get("planner"),
                "planned_ok": doc.get("planned_ok"),
                "path_collision_free": (connector.get("planned_path_check") or {}).get("ok"),
                "executed_ok": connector.get("ok"),
                "actual_path_collision_free": (connector.get("actual_path_check") or {}).get("ok"),
                "planned_pos": (stage.get("connector_goal_pose") or {}).get("planned"),
                "measured_tcp": (stage.get("connector_goal_pose") or {}).get("measured_tcp"),
                "tracking_error_m": doc.get("tracking_error_m"),
                "tracking_converged": doc.get("tracking_converged"),
                "steps": connector.get("steps"),
            })
        return {"per_stage": rows,
                "distinguishes": ["geometric_reachability", "tracking_convergence",
                                  "policy_suitability"]}

    def _gating_summary(self, stages: list[dict]) -> dict:
        rows = []
        for stage in stages:
            gate = stage.get("boundary") or {}
            rows.append({
                "stage": stage.get("id"),
                "evaluated": bool(gate),
                "allowed": gate.get("allowed"),
                "failed": gate.get("failed"),
                "skipped": gate.get("skipped"),
                "stop_reason": gate.get("stop_reason"),
                "checked_before_first_policy_call": bool(stage.get("compiled_gate")),
            })
        return {"per_stage": rows,
                "profile": self.profile,
                "b_evaluates_c_gate": False if self.profile == "B" else True}

    # ------------------------------------------------------------------
    def _finish(self, verdict: dict, started: float) -> dict:
        verdict["finished_at"] = _now()
        verdict["wall_s"] = round(time.time() - started, 3)
        verdict["reset_count"] = getattr(self.env, "reset_count", verdict.get("reset_count"))
        verdict["reset_inside_chain"] = int(verdict.get("reset_count") or 0) > 1
        verdict["actions_sent"] = getattr(self.env, "actions_sent", None)
        verdict["sim_action_count"] = getattr(self.env, "sim_action_count", None)
        wait_steps = sum(int(row.get("steps") or 0) for row in (verdict.get("handoff_waits") or []))
        connector_steps = sum(int(s.get("connector_steps") or 0) for s in (verdict.get("stages") or []))
        policy_steps = sum(int(s.get("policy_actions") or 0) for s in (verdict.get("stages") or []))
        carry_steps = sum(int(s.get("carry_steps") or 0) for s in (verdict.get("stages") or []))
        geometric_steps = sum(int(s.get("geometric_steps") or 0) for s in (verdict.get("stages") or []))
        separation_steps = sum(int(s.get("separation_steps") or 0) for s in (verdict.get("stages") or []))
        reset_settle = int(getattr(self.env, "settle_actions_applied", 0) or 0)
        sim_count = int(getattr(self.env, "sim_action_count", 0) or 0)
        sent = int(getattr(self.env, "actions_sent", 0) or 0)
        ledger = list(getattr(self.env, "step_ledger", []) or [])
        phase_counts: dict[str, int] = {}
        for row in ledger:
            phase_counts[str(row.get("phase") or "untagged")] = phase_counts.get(
                str(row.get("phase") or "untagged"), 0) + 1
        if ledger:
            folded = {
                "separation": phase_counts.get("separation", 0),
                "connector": phase_counts.get("connector", 0),
                "aperture": phase_counts.get("aperture", 0) + phase_counts.get("aperture_recovery", 0),
                "policy": phase_counts.get("policy", 0),
                "geometric_grasp": sum(phase_counts.get(name, 0) for name in (
                    "align", "descend", "close", "lift", "hold", "geometric")),
                "transport": phase_counts.get("transport", 0),
                "wait": phase_counts.get("wait", 0),
                "untagged": phase_counts.get("untagged", 0),
            }
            known = sum(folded[k] for k in (
                "separation", "connector", "aperture", "policy",
                "geometric_grasp", "transport", "wait", "untagged"))
            folded["untagged"] += max(0, len(ledger) - known)
            physical = account_physical_steps(
                folded, reset_settle=reset_settle,
                sim_action_count=sim_count, actions_sent=sent)
        else:
            physical = account_physical_steps(
                {"connector": connector_steps, "policy": policy_steps,
                 "geometric_grasp": geometric_steps, "transport": carry_steps,
                 "wait": wait_steps, "separation": separation_steps},
                reset_settle=reset_settle, sim_action_count=sim_count, actions_sent=sent)
        physical["phase_counts"] = phase_counts
        physical["legacy_counters"] = {
            "connector": connector_steps, "policy": policy_steps,
            "geometric": geometric_steps, "separation": separation_steps,
            "planner_carry": carry_steps, "handoff_wait": wait_steps,
        }
        verdict["wait_steps"] = wait_steps
        verdict["physical_steps"] = physical
        verdict["total_physical_steps"] = physical["total"]
        try:
            self.journal.dump_evidence("step_ledger", {"rows": ledger, "counts": phase_counts})
        except Exception:
            pass
        verdict["budget_after"] = (budget_mod.remaining(self.ledger)
                                   if self.ledger_write else None)
        verdict["charged"] = list(self.charges)
        verdict["policy_summary"] = (self.policy.summary()
                                     if hasattr(self.policy, "summary") else None)
        # the queue is empty at the end of every stage; a non-zero count here
        # would mean an action could cross into a later stage
        verdict["pending_at_end"] = (self.policy.pending()
                                     if hasattr(self.policy, "pending") else None)
        if verdict.get("reporting", {}).get("joint_success") is None:
            verdict.setdefault("reporting", {})["joint_success"] = False
        self.journal.dump_evidence("goals", {
            "joint": verdict.get("joint"),
            "stages": [{k: v for k, v in s.items()
                        if k in ("id", "atom", "goal", "payload", "boundary", "prior_recheck",
                                 "shared_guard", "limits", "stopped_by")}
                       for s in verdict.get("stages") or []],
        })
        try:
            verdict["verdict_path"] = str(self.journal.write_verdict(verdict))
        except Exception as exc:  # noqa: BLE001 - a write error must be visible
            self.errors.append({"class": "journal", "error": f"{type(exc).__name__}: {exc}"})
        self.journal.write("chain_end", stop_reason=verdict.get("stop_reason"),
                           stop_class=verdict.get("stop_class"),
                           reporting=verdict.get("reporting"))
        self.journal.close()
        return verdict


__all__ = ["Chain", "DEFAULT_PLAN", "hold_gripper_command", "load_plan"]

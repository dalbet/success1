"""BAPL-inspired takeover protocol, split by *when* a condition is meaningful.

BAPL (arXiv 2611.32238v1, ``kaipengfang.github.io/bapl-agentic-manip``) trains a
policy to *know its boundary* and an agent that hands control over only inside
that boundary.  This round borrows the **protocol**, not the training: there is
no boundary-explicit training, no boundary-expanding self-improvement, and no
claim that the frozen pi0.5 has learned a boundary.

Why the phases
--------------
Round 7 evaluated one flat list of "boundary conditions" twice: once before the
hand-over, and again in the middle of the policy's own skill.  The second call
reused ``tcp_speed <= 0.05 m/s``, which is a statement about the arm *at the
instant of hand-off* ("quiescent, so the policy does not inherit a motion it did
not command").  A policy that is working normally moves at ~0.19 m/s, so the
rule fired on ordinary execution and stopped a run that had done nothing wrong
(``C_6to1_v6b``: gate passed at 3.7 mm/s, then refused at 193 mm/s ten actions
later).  That is a category error, not a threshold that needs loosening.

The three phases are therefore declared separately, and a condition may only
appear in the phase where its statement is true:

``entry``      checked **before** the policy owns control.  "Is it safe and
               well-posed to hand over *now*?"  ``tcp_speed`` lives here and
               only here.
``execution``  checked **while** the policy owns control.  Safety (the action
               contract, fixture contact), object identity, the previous
               stage's goal, and progress.  Nothing here asks for quiescence.
``reentry``    checked **before** the connector moves the arm again after the
               policy stopped.  A re-entry re-evaluates the *whole* entry set
               from scratch; a cached pass is not a pass.

Every condition must declare ``expected_behaviour`` (what a correct run looks
like) and ``failure_meaning`` (what an observed violation actually says) before
it can be used, and ``validate_spec`` refuses a spec that omits either.  A
condition may also be ``record`` instead of ``stop``: the quantity is measured
and written into the verdict but never ends a run.

The split that matters for an honest comparison:
    ``SHARED``  mechanical safety + native preconditions.  Both B and C evaluate
                these; they are not a C advantage.
    ``C_ONLY``  the candidate takeover gate.  B records the numbers but never
                stops on them, so a B success or failure is never explained by a
                condition B did not act on.

Nothing here uses BAPL's reported 8-12 cm or four-chunk window: those numbers
belong to their policy and their data, and copying them would be a made-up
threshold.  Every number below is either LIBERO's own (0.03 m ``On`` xy
tolerance) or the controller's own (the OSC ``output_max`` clip).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

SPEC_VERSION = 3

CANDIDATE = "candidate_not_verified"
MEASURED = "measured_this_run"
GUARD = "shared_mechanical_guard"
CONTRACT = "measured_contract_only"

#: Three *different* questions about a hand-off pose, kept apart on purpose:
#:
#: ``verified_entry``      the plan carries evidence that the policy it will hand
#:                         control to can do this skill from this pose (a policy
#:                         basin measured over more than one start).
#: ``candidate_diagnostic_entry``  the pose is a state a recorded successful run
#:                         passed through, but a fresh policy call does not
#:                         inherit that rollout.  Diagnostics only.
#: ``no_evidence_entry``   geometry, or nothing at all.  Never executable.
#:
#: The round-10 defect this vocabulary fixes: a plan could declare
#: ``not_authorised_no_evidence`` (its own words: "an invented bowl approach
#: pose is exactly the unsupported entry this round forbids") and the chain would
#: still execute it, because the C gate only checked *mechanical* conditions.
ENTRY_VERIFIED = "verified_entry"
ENTRY_CANDIDATE = "candidate_diagnostic_entry"
ENTRY_NO_EVIDENCE = "no_evidence_entry"

_ENTRY_VERIFIED_STATUS = {"verified", "verified_entry", "verified_policy_basin"}
_ENTRY_CANDIDATE_STATUS = {"candidate", "candidate_not_verified", "evidence_grasp_entry"}
_ENTRY_NO_EVIDENCE_STATUS = {"not_authorised_no_evidence", "no_evidence", "none", "unknown"}

PHASES = ("entry", "execution", "reentry")

#: ``judged`` rows decide; ``record`` rows are evidence only and can never stop a
#: run.  A recorded number keeps its value but loses its authority -- this is how
#: ``tcp_speed`` survives into execution without forbidding normal motion.
JUDGED = "judged"
RECORD = "record"

#: A gross anomaly bound, not a saturation bound: the OSC clips its input to
#: ``output_max`` anyway, so a value just above 1.0 is ordinary saturation.  Five
#: times the clip means the action is not a command any controller could intend.
ACTION_ABS_MAX = 5.0

#: LIBERO's own ``ObjectState.check_ontop`` xy tolerance.  Used to decide whether
#: a release happened *over the destination* (successful placement) or away from
#: it (the payload was dropped before the skill was finished).
DESTINATION_XY_TOL_M = 0.030

#: Bounded calling: the execution window is re-evaluated after this many new
#: generations.  Per-step conditions are checked on every step regardless.
VERIFY_EVERY_GENERATIONS = 2

#: A stall is recorded, never stopped on.  The only known successful baseline
#: (``A_baseline_6_v1``) has a legitimate 3-generation plateau after its first
#: gripper close, so any *stop* window small enough to be useful would have
#: rejected a known-good run.  A window that only records carries no such risk.
STALL_WINDOW_GENERATIONS = 4

#: What each layer of the action path can and cannot show.  Written down because
#: ``action_contract_ok`` used to be read as "the action is in the training
#: distribution", which no layer of this pipeline can establish.
ACTION_LAYERS: dict[str, Any] = {
    "layers": [
        {"name": "raw_model_output", "where": "policy server (openpi PI0Pytorch)",
         "range": "unnormalised 7-D action, no external denormalisation step",
         "observed_by_chain": False,
         "note": ("the server returns the raw chunk; the client records the raw "
                  "absolute maximum and the count outside [-1, 1] *before* clipping "
                  "(policy_client.generation_rows[*].raw)")},
        {"name": "clip", "where": "pi05_libero.observe.action7",
         "range": "np.clip(v[:7], -1.0, 1.0)",
         "observed_by_chain": True,
         "note": ("this is the declared LIBERO action box; it is the only clipping "
                  "in the pipeline and it happens before the chain sees the value")},
        {"name": "chain_contract", "where": "lilo_bapl.chain._checked_action",
         "range": "shape (7,), finite; NO clipping",
         "observed_by_chain": True,
         "note": ("a wrong shape or a NaN is refused, never repaired; the value the "
                  "env.step sees is the value the policy produced after the box clip")},
        {"name": "controller", "where": "robosuite OSC_POSE",
         "range": "delta in base frame, scaled by output_max = [0.05,0.05,0.05,"
                  "0.5,0.5,0.5]; the controller saturates its own goal",
         "observed_by_chain": True,
         "note": "read from the live controller (env.osc_scales) and recorded"},
    ],
    "action_contract_ok_checks": "post-clip shape/finite/|v|",
    "action_contract_ok_cannot_show": [
        "whether the raw action was inside the training distribution",
        "whether the policy is confident",
        "whether the resulting motion is safe",
    ],
    "why_max_abs_5_is_dead_code_by_construction": (
        "the chain only ever sees |v| <= 1.0 because observe.action7 already "
        "clipped; a 5.0 bound therefore cannot fire and is kept only as a belt-"
        "and-braces guard against a future non-clipping caller"),
    "raw_evidence_field": "policy.generation_rows[*].raw.max_abs_preclip",
}

#: Per-condition evidence declaration.  ``validate_spec`` refuses a condition that
#: is missing from this table, so every condition states what it needs, what
#: happens when that is missing, and how strong the evidence is.
DECLARED_EVIDENCE: dict[str, dict[str, Any]] = {
    "entry_evidence_authorised": {
        "required_fields": ["approach.status", "approach.declared_mode",
                            "approach.policy_basin_evidence",
                            "approach.source_state_evidence",
                            "plan.entry_authorisation.explore"],
        "missing_policy": ("missing or unrecognised status -> no_evidence_entry -> judged "
                           "failure; candidate without an explicit diagnostic grant -> "
                           "judged failure; no_evidence_entry is never executable, grant "
                           "or not"),
        "evidence_credibility": GUARD,
    },
    "prior_atom_held": {
        "required_fields": ["stage.prior_recheck.passed"],
        "missing_policy": "unavailable -> judged failure (never a pass)",
        "evidence_credibility": MEASURED,
    },
    "no_fixture_contact_at_handoff": {
        "required_fields": ["contacts.n_contacts", "contacts.pairs[*].other_body",
                            "contacts.policy"],
        "missing_policy": "unavailable -> judged failure; an unclassifiable pair is "
                          "'unknown', not 'allowed'",
        "evidence_credibility": MEASURED,
    },
    "connector_actual_path_clear": {
        "required_fields": ["connector.actual_path_check.ok",
                            "connector.actual_path_check.n_points"],
        "missing_policy": "unavailable -> judged failure",
        "evidence_credibility": MEASURED,
    },
    "tcp_at_approach": {
        "required_fields": ["env.tcp_pose()", "plan.approach.approach_pos"],
        "missing_policy": "unavailable -> judged failure",
        "evidence_credibility": CANDIDATE,
    },
    "tcp_orientation_aligned": {
        "required_fields": ["env.tcp_pose()[1]", "plan.approach.approach_rot"],
        "missing_policy": "unavailable -> judged failure",
        "evidence_credibility": CANDIDATE,
    },
    "tcp_speed": {
        "required_fields": ["env.arm_joint_ids()", "env.data.qvel", "shadow.jacobian()"],
        "missing_policy": "unavailable -> judged failure at entry; 'recorded: null' "
                          "during execution (never a stop)",
        "evidence_credibility": CANDIDATE,
    },
    "target_pose_unchanged": {
        "required_fields": ["target_before.pos", "target_before.now_pos"],
        "missing_policy": "unavailable -> judged failure",
        "evidence_credibility": CANDIDATE,
    },
    "plan_clearance": {
        "required_fields": ["connector.planned_path_check.min_clearance_m"],
        "missing_policy": "unavailable -> judged failure",
        "evidence_credibility": CANDIDATE,
    },
    "gripper_state_matches_skill": {
        "required_fields": ["env.gripper_qpos()"],
        "missing_policy": "unavailable -> judged failure",
        "evidence_credibility": CANDIDATE,
    },
    "payload_ready": {
        "required_fields": ["payload.passed", "payload.checks[*]", "payload.window_len"],
        "missing_policy": "unavailable -> judged failure on the stage it covers; "
                          "skipped (recorded as skipped, not passed) elsewhere",
        "evidence_credibility": CANDIDATE,
    },
    "handoff_queue_empty": {
        "required_fields": ["policy.pending()"],
        "missing_policy": "unavailable -> judged failure at the first policy step",
        "evidence_credibility": GUARD,
    },
    "init_state_matches_frozen": {
        "required_fields": ["env.init_state.digests.init_state",
                            "env.init_state.digests.fixture_layout_local",
                            "plan.init_state.expected_digests"],
        "missing_policy": "no declared expectation -> the batch is refused before any "
                          "charge; a declared expectation that does not match -> stop",
        "evidence_credibility": MEASURED,
    },
    "action_contract_ok": {
        "required_fields": ["action[0:7]", "controller.output_max"],
        "missing_policy": "unavailable -> judged failure (never a pass)",
        "evidence_credibility": CONTRACT,
        "not_proof_of": ["in_distribution", "training_distribution", "confidence"],
    },
    "payload_released_before_destination": {
        "required_fields": ["execution_trace.gripper_command",
                            "execution_trace.gripper_closed",
                            "payload_trace.xy_offset_m"],
        "missing_policy": "unavailable -> judged failure (a release with no readable "
                          "destination distance is not a pass)",
        "evidence_credibility": MEASURED,
    },
    "prior_objective_held": {
        "required_fields": ["prior_recheck.passed (re-read live)"],
        "missing_policy": "unavailable -> judged failure",
        "evidence_credibility": MEASURED,
    },
    "fixture_contact_clear": {
        "required_fields": ["contacts.policy", "contacts.n_expected",
                            "contacts.n_forbidden", "contacts.n_unknown"],
        "missing_policy": "unavailable -> judged failure; contacts that the stage's "
                          "declared policy cannot classify are 'unknown', not allowed",
        "evidence_credibility": MEASURED,
    },
    "target_identity_stable": {
        "required_fields": ["target.body", "target.pose_finite"],
        "missing_policy": "unavailable -> judged failure",
        "evidence_credibility": MEASURED,
    },
    "progress_not_stalled": {
        "required_fields": ["progress.best_xy_m", "progress.generations_without_improvement"],
        "missing_policy": "recorded with null fields; can never stop",
        "evidence_credibility": MEASURED,
    },
    "reentry_full_entry_reevaluation": {
        "required_fields": ["entry.checks[*]"],
        "missing_policy": "unavailable -> judged failure if re-entry were enabled",
        "evidence_credibility": GUARD,
    },
    "policy_queue_drained": {
        "required_fields": ["policy.pending()"],
        "missing_policy": "unavailable -> judged failure",
        "evidence_credibility": MEASURED,
    },
    "target_pose_replan_required": {
        "required_fields": ["reentry.replanned_from_current_pose"],
        "missing_policy": "unavailable -> judged failure",
        "evidence_credibility": GUARD,
    },
    "gripper_state_matches_next_skill": {
        "required_fields": ["env.gripper_qpos()"],
        "missing_policy": "unavailable -> judged failure",
        "evidence_credibility": MEASURED,
    },
}


def _cond(cid: str, *, phase: str, unit: str, threshold: Any, source: str,
          evidence_strength: str, status: str, cadence: str, disposition: str,
          expected_behaviour: str, failure_meaning: str,
          profiles: tuple[str, ...], enforce_profiles: tuple[str, ...],
          applies_to_stages: list[str] | None = None,
          applies_to_atom_kinds: list[str] | None = None) -> dict:
    """One declared condition.  The two meaning fields are mandatory on purpose."""
    declared = DECLARED_EVIDENCE.get(cid) or {}
    row = {
        "id": cid,
        "phase": phase,
        "unit": unit,
        "threshold": threshold,
        "source": source,
        "evidence_strength": evidence_strength,
        "status": status,
        "cadence": cadence,
        "disposition": disposition,
        "expected_behaviour": expected_behaviour,
        "failure_meaning": failure_meaning,
        "profiles": list(profiles),
        "enforce_profiles": list(enforce_profiles),
        "required_fields": list(declared.get("required_fields") or []),
        "missing_policy": str(declared.get("missing_policy") or ""),
        "evidence_credibility": str(declared.get("evidence_credibility") or ""),
    }
    if declared.get("not_proof_of"):
        row["not_proof_of"] = list(declared["not_proof_of"])
    if applies_to_stages is not None:
        row["applies_to_stages"] = list(applies_to_stages)
    if applies_to_atom_kinds is not None:
        row["applies_to_atom_kinds"] = list(applies_to_atom_kinds)
    return row


#: Declared contact pairs, per stage.  A blanket "no robot contact with anything
#: but the manipulable" rule rejects physics that both the demos and the known-good
#: baseline rely on: the fingers close on the object (a grasp), the object touches
#: the table while it is placed, the gripper may rest on the table, and a knob
#: press *must* touch the stove.  So each stage lists what is expected, what is
#: forbidden, and what is irrelevant; anything else is ``unknown`` and fails
#: closed instead of being waved through.
CONTACT_POLICY: dict[str, dict[str, Any]] = {
    "cheese_to_bowl": {
        "id": "grasp_place_into_bowl",
        "expected": [
            {"other": "cream_cheese_1_main", "why": "the grasp itself (fingers/palm)"},
            {"other": "akita_black_bowl_1_main", "why": "placement support while the payload is lowered"},
            {"other": "table", "why": "the table supports the object and may touch the gripper"},
        ],
        "ignored": [
            {"other": "flat_stove_1_main", "why": "the stove is scenery for this stage"},
        ],
        "forbidden": ["wooden_cabinet_1", "wine_rack_1", "plate_1", "wine_bottle_1",
                      "world"],
    },
    "bowl_to_stove": {
        "id": "grasp_bowl_place_on_burner",
        "expected": [
            {"other": "akita_black_bowl_1_main", "why": "the grasp and the carried bowl"},
            {"other": "flat_stove_1", "why": "the destination surface (burner contact on placement)"},
            {"other": "table", "why": "the table supports the stove and may touch the gripper"},
        ],
        "ignored": [
            {"other": "cream_cheese_1_main", "why": "a passenger inside the carried bowl"},
        ],
        "forbidden": ["wooden_cabinet_1", "wine_rack_1", "plate_1", "wine_bottle_1",
                      "world"],
    },
    "turn_on_stove": {
        "id": "press_knob",
        "expected": [
            {"other": "flat_stove_1", "why": "the knob press must contact the stove"},
            {"other": "table", "why": "the table supports the stove and may touch the gripper"},
        ],
        "ignored": [
            {"other": "akita_black_bowl_1_main", "why": "the bowl was placed on the stove"},
            {"other": "cream_cheese_1_main", "why": "the payload sits in the bowl"},
        ],
        "forbidden": ["wooden_cabinet_1", "wine_rack_1", "plate_1", "wine_bottle_1",
                      "world"],
    },
}

CONTACT_POLICY_GENERIC: dict[str, Any] = {
    "id": "generic_declared_scene",
    "expected": [{"other": "table", "why": "support surface"}],
    "ignored": [],
    "forbidden": ["wooden_cabinet_1", "wine_rack_1", "world"],
}


def contact_policy(stage_id: str | None, skill: str = "grasp") -> dict:
    return dict(CONTACT_POLICY.get(str(stage_id)) or CONTACT_POLICY_GENERIC)


# ----------------------------------------------------------------------
# Frozen before the run.  ``BOUNDARY_SPEC`` is copied verbatim into the plan
# document and into every verdict, so the conditions a run used are readable
# from the verdict itself.
BOUNDARY_SPEC: dict[str, Any] = {
    "spec_version": SPEC_VERSION,
    "phases": list(PHASES),
    "action_layers": ACTION_LAYERS,
    "contact_policies": CONTACT_POLICY,
    "phase_rules": {
        "entry_speed_is_never_an_execution_condition": True,
        "execution_records_tcp_speed_but_never_stops_on_it": True,
        "reentry_requires_full_entry_reevaluation": True,
        "reentry_enabled_this_round": False,
        "reentry_disabled_because": (
            "auto_recovery=false: a refusal stops the chain, so control never returns "
            "to the connector and the reentry set is declared but not exercised"),
        "record_conditions_can_never_stop": True,
        "thresholds_loosened_from_round_7": [],
    },
    "shared": [
        _cond("init_state_matches_frozen", phase="entry", unit="digest (sha256)",
              threshold={"init_state": "declared", "fixtures": "declared"},
              source=("the live init-state record written by the in-process backend "
                      "(robot qpos/qvel + every joint qpos + gripper qpos, and the "
                      "declared static fixtures' model.body_pos/body_quat) compared "
                      "with the frozen digests declared by the plan"),
              evidence_strength=MEASURED, status=MEASURED, cadence="entry",
              disposition=JUDGED,
              expected_behaviour=("the stage starts from the exact initial state the "
                                  "batch declared: the same restored qpos and the same "
                                  "frozen fixture layout"),
              failure_meaning=("this stage would be measured in a different physical "
                               "world than the one the batch declared; every later "
                               "comparison would silently mix two initial states, so "
                               "the batch stops instead"),
              profiles=("B", "C"), enforce_profiles=("B", "C")),
        _cond("prior_atom_held", phase="entry", unit="boolean", threshold=True,
              source="the previous stage's declared atom, re-read from the live scene",
              evidence_strength=GUARD, status=GUARD, cadence="entry", disposition=JUDGED,
              expected_behaviour="the previous stage's atom still holds when the next stage starts",
              failure_meaning=("the previous achievement was undone in the scene; a later stage "
                               "built on it would be scored against a different world"),
              profiles=("B", "C"), enforce_profiles=("B", "C")),
        _cond("no_fixture_contact_at_handoff", phase="entry", unit="count (forbidden + unclassified)",
              threshold=0,
              source=("MuJoCo narrow phase, classified against the stage's declared contact policy: "
                      "no contact with a declared-forbidden fixture and no unclassified pair "
                      "(the object itself, its support surface and the stage's declared scenery "
                      "are not failures)"),
              evidence_strength=GUARD, status=GUARD, cadence="entry", disposition=JUDGED,
              expected_behaviour=("the arm touches nothing the stage's declared contact policy "
                                  "forbids"),
              failure_meaning=("the arm is resting on or pressing into a forbidden fixture, or in "
                               "an unclassified contact; a hand-off would start already loaded"),
              profiles=("B", "C"), enforce_profiles=("B", "C")),
        _cond("connector_actual_path_clear", phase="entry", unit="boolean", threshold=True,
              source="collision re-check of the executed joint trajectory (not the plan)",
              evidence_strength=GUARD, status=GUARD, cadence="entry", disposition=JUDGED,
              expected_behaviour="the path the arm actually travelled is collision free",
              failure_meaning=("the executed path was not the checked path; the scene no longer "
                               "matches the model the policy is about to act in"),
              profiles=("B", "C"), enforce_profiles=("B", "C")),
        # The round-10 defect: the C gate checked only mechanical readiness, so a
        # plan that declared its own stage-2 entry "no evidence" was executed
        # anyway.  Capability evidence is a different question from "can the arm
        # stand here", and it is judged here, for both profiles, before any
        # policy action.  Unknown or missing labels fail closed.
        _cond("entry_evidence_authorised", phase="entry",
              unit="declared entry-evidence level",
              threshold={"allowed_levels": [ENTRY_VERIFIED,
                                            f"{ENTRY_CANDIDATE} + explicit diagnostic grant"]},
              source=("the plan's per-stage hand-off declaration: declared status, mode, "
                      "policy_basin_evidence, source_state_evidence, and any explicit "
                      "exploration grant"),
              evidence_strength=GUARD, status=GUARD, cadence="entry", disposition=JUDGED,
              expected_behaviour=("the hand-off pose is one the plan can justify for *this* "
                                  "policy: a verified entry, or a candidate entry the plan "
                                  "explicitly authorises for diagnostic exploration"),
              failure_meaning=("the stage would hand control to the frozen policy from a pose "
                               "that has no capability evidence (or an unreadable label); "
                               "geometry alone is not a policy basin, so the run stops before "
                               "spending any policy action"),
              profiles=("B", "C"), enforce_profiles=("B", "C")),
    ],
    "entry": [
        _cond("tcp_at_approach", phase="entry", unit="metre", threshold=0.020,
              source="measured connector end pose vs the planned approach pose",
              evidence_strength=CANDIDATE, status=CANDIDATE, cadence="entry", disposition=JUDGED,
              expected_behaviour="the arm stops where the connector said it would",
              failure_meaning=("the policy would be handed a pose that differs from the one the "
                               "plan reasoned about; the intended start is not the actual start"),
              profiles=("C",), enforce_profiles=("C",)),
        _cond("tcp_orientation_aligned", phase="entry", unit="radian", threshold=0.150,
              source="rotation angle between measured and planned approach orientation",
              evidence_strength=CANDIDATE, status=CANDIDATE, cadence="entry", disposition=JUDGED,
              expected_behaviour="the hand keeps the planned downward grasp orientation",
              failure_meaning="the grasp orientation is off; the fingers would close on the wrong faces",
              profiles=("C",), enforce_profiles=("C",)),
        _cond("tcp_speed", phase="entry", unit="metre/second", threshold=0.050,
              source=("grip-site linear velocity from the measured arm qvel and Jacobian, read "
                      "at the instant of hand-off"),
              evidence_strength=CANDIDATE, status=CANDIDATE, cadence="entry", disposition=JUDGED,
              expected_behaviour=("the arm is quiescent at the instant control changes hands, so "
                                  "the policy does not inherit a motion it never commanded"),
              failure_meaning=("the arm is still travelling; the first policy action would be "
                               "summed onto a motion the policy did not plan"),
              profiles=("C",), enforce_profiles=("C",)),
        _cond("target_pose_unchanged", phase="entry", unit="metre / radian",
              threshold={"position_m": 0.020, "rotation_rad": 0.200},
              source="target object pose at the gate vs the pose the connector planned from",
              evidence_strength=CANDIDATE, status=CANDIDATE, cadence="entry", disposition=JUDGED,
              expected_behaviour="the object did not move while the arm travelled to it",
              failure_meaning=("the planned approach is stale: it was computed for a pose the "
                               "object no longer has"),
              profiles=("C",), enforce_profiles=("C",)),
        _cond("plan_clearance", phase="entry", unit="metre", threshold=0.010,
              source="minimum clearance over the planned path from mj_geomDistance",
              evidence_strength=CANDIDATE, status=CANDIDATE, cadence="entry", disposition=JUDGED,
              expected_behaviour="the planned path keeps a margin from every fixture",
              failure_meaning="the plan passes too close to something; executing it risks a collision",
              profiles=("C",), enforce_profiles=("C",)),
        _cond("gripper_state_matches_skill", phase="entry", unit="metre (finger separation)",
              threshold={"grasp": 0.040, "interact": 0.000},
              source=("declared per skill: a grasp hand-off needs an open gripper; a knob press "
                      "does not.  B does not enforce this, so B and C differ only where declared."),
              evidence_strength=CANDIDATE, status=CANDIDATE, cadence="entry", disposition=JUDGED,
              expected_behaviour="the hand is in the state the declared skill starts from",
              failure_meaning=("the hand is already closed on a grasp skill (it would grab on its "
                               "own) or open on a press skill"),
              profiles=("C",), enforce_profiles=("C",)),
        _cond("payload_ready", phase="entry", unit="boolean", threshold=True,
              source="declared payload measurement (contact, xy, rim margin, speed, window)",
              evidence_strength=CANDIDATE, status=CANDIDATE, cadence="entry", disposition=JUDGED,
              expected_behaviour="the object the next skill needs is already held and seated",
              failure_meaning=("the transport stage starts without the payload it is declared to "
                               "carry; the skill would be asked to move something it does not hold"),
              profiles=("C",), enforce_profiles=("C",),
              applies_to_stages=["bowl_to_stove"]),
        _cond("handoff_queue_empty", phase="entry", unit="integer (pending actions)",
              threshold=0,
              source=("the policy client's cached chunk, read after the stage-start cache reset "
                      "and before the first control action"),
              evidence_strength=GUARD, status=GUARD, cadence="first_policy_step",
              disposition=JUDGED,
              expected_behaviour="no action generated for a previous stage can be executed now",
              failure_meaning=("a queued action crosses a stage boundary, so the new stage starts "
                               "with a command that was planned for a different instruction"),
              profiles=("B", "C"), enforce_profiles=("B", "C")),
    ],
    "execution": [
        _cond("action_contract_ok", phase="execution", unit="7-D vector",
              threshold={"dim": 7, "finite": True, "max_abs": ACTION_ABS_MAX},
              source=("the action the policy returned, before it reaches the controller: finite, "
                      "7-D, and not more than five times the OSC output_max clip"),
              evidence_strength=MEASURED, status=MEASURED, cadence="per_step",
              disposition=JUDGED,
              expected_behaviour=("a finite 7-D command inside the controller's own envelope "
                                  "(saturation at 1.0 is normal and is only counted)"),
              failure_meaning=("a NaN, a wrong-length vector or a grossly out-of-range command "
                               "would drive the simulator somewhere no controller intended"),
              profiles=("B", "C"), enforce_profiles=("B", "C")),
        _cond("payload_released_before_destination", phase="execution",
              unit="metre (xy to destination)", threshold=DESTINATION_XY_TOL_M,
              source=("the first closed-to-open gripper transition while the object is further "
                      "than LIBERO's own On xy tolerance from its destination"),
              evidence_strength=MEASURED, status=MEASURED, cadence="per_step",
              disposition=JUDGED,
              expected_behaviour=("for a grasp-then-place skill the hand stays closed until the "
                                  "object is over its destination"),
              failure_meaning=("the payload was let go away from the destination; carrying cannot "
                               "reach the atom any more, and this round does not re-grasp"),
              profiles=("C",), enforce_profiles=("C",),
              applies_to_atom_kinds=["object_object"]),
        _cond("tcp_speed", phase="execution", unit="metre/second", threshold=0.050,
              source=("grip-site speed measured every step and written into the verdict as "
                      "evidence only"),
              evidence_strength=MEASURED, status=MEASURED, cadence="per_step",
              disposition=RECORD,
              expected_behaviour=("the arm moves while the policy executes; the entry bound of "
                                  "0.05 m/s is *expected* to be exceeded here"),
              failure_meaning=("none at this phase: normal policy motion is not a boundary "
                               "violation.  The number is kept so the removal of its authority "
                               "can be audited step by step"),
              profiles=("B", "C"), enforce_profiles=()),
        _cond("prior_objective_held", phase="execution", unit="boolean", threshold=True,
              source="the previous stage's atom, re-read at each declared execution window",
              evidence_strength=MEASURED, status=MEASURED, cadence="per_generation_window",
              disposition=JUDGED,
              expected_behaviour="the earlier achievement survives the current skill",
              failure_meaning=("the current skill destroyed what the previous stage achieved; the "
                               "chain's later atoms are being scored against a broken world"),
              profiles=("C",), enforce_profiles=("C",)),
        _cond("fixture_contact_clear", phase="execution",
              unit="count (forbidden + unclassified contact pairs)", threshold=0,
              source=("MuJoCo narrow phase between robot geoms and every non-robot body, every "
                      "window, classified against the stage's declared contact policy: expected "
                      "(grasp / support / destination / knob), ignored (declared scenery), "
                      "forbidden (fixture the arm must not touch), unknown (fails closed)"),
              evidence_strength=MEASURED, status=MEASURED, cadence="per_generation_window",
              disposition=JUDGED,
              expected_behaviour=("the only contacts are the ones the skill needs: fingers on the "
                                  "object, the object on its support or destination, and for the "
                                  "knob stage the finger on the stove"),
              failure_meaning=("the arm is pressing into a declared-forbidden fixture, or touching "
                               "a body the stage's policy does not classify; continued motion risks "
                               "damage or a stuck pose, and an unclassified contact is not evidence "
                               "of a correct skill"),
              profiles=("C",), enforce_profiles=("C",)),
        _cond("target_identity_stable", phase="execution", unit="boolean", threshold=True,
              source=("the manipulated body still resolves by name and its oracle pose is finite "
                      "at every window"),
              evidence_strength=MEASURED, status=MEASURED, cadence="per_generation_window",
              disposition=JUDGED,
              expected_behaviour="the body being manipulated is still the declared body with a readable pose",
              failure_meaning=("the body was lost or its pose became unreadable; every later "
                               "measurement would be about a different object"),
              profiles=("C",), enforce_profiles=("C",)),
        _cond("progress_not_stalled", phase="execution",
              unit="integer (generations without a new best)",
              threshold={"window_generations": STALL_WINDOW_GENERATIONS},
              source=("the best destination distance reached since the first gripper close, "
                      "tracked per generation"),
              evidence_strength=MEASURED, status=MEASURED, cadence="per_generation_window",
              disposition=RECORD,
              expected_behaviour=("the destination distance keeps improving once the payload is "
                                  "held, or the skill ends before the window closes"),
              failure_meaning=("recorded, not stopped: the known-good baseline has a legitimate "
                               "3-generation plateau, so a stop window small enough to be useful "
                               "would have rejected a run that succeeded"),
              profiles=("B", "C"), enforce_profiles=()),
    ],
    "reentry": [
        _cond("reentry_full_entry_reevaluation", phase="reentry", unit="boolean", threshold=True,
              source="the whole entry set, evaluated again against the live scene",
              evidence_strength=GUARD, status=GUARD, cadence="reentry", disposition=JUDGED,
              expected_behaviour="every entry condition is re-read, not reused",
              failure_meaning=("a cached pass from the first hand-off is being reused for a "
                               "different arm pose; the second hand-off was never checked"),
              profiles=("C",), enforce_profiles=("C",)),
        _cond("policy_queue_drained", phase="reentry", unit="integer (pending actions)",
              threshold=0,
              source="the policy client's cached chunk at the moment control returns",
              evidence_strength=MEASURED, status=MEASURED, cadence="reentry",
              disposition=JUDGED, expected_behaviour="no policy action is left to execute",
              failure_meaning="a queued policy action would run while the connector owns the arm",
              profiles=("C",), enforce_profiles=("C",)),
        _cond("target_pose_replan_required", phase="reentry", unit="boolean", threshold=True,
              source="the connector must re-plan from the current object pose",
              evidence_strength=GUARD, status=GUARD, cadence="reentry", disposition=JUDGED,
              expected_behaviour="the re-entry plan is computed from where the object is now",
              failure_meaning=("a stale plan from before the policy ran would aim at a pose the "
                               "object no longer has"),
              profiles=("C",), enforce_profiles=("C",)),
        _cond("gripper_state_matches_next_skill", phase="reentry",
              unit="metre (finger separation)", threshold={"grasp": 0.040, "interact": 0.000},
              source="declared per skill, re-read at re-entry",
              evidence_strength=MEASURED, status=MEASURED, cadence="reentry", disposition=JUDGED,
              expected_behaviour="the hand is in the state the next skill starts from",
              failure_meaning="the hand state no longer matches the skill it is about to run",
              profiles=("C",), enforce_profiles=("C",)),
    ],
}


# ----------------------------------------------------------------------
# spec bookkeeping
# ----------------------------------------------------------------------
def all_conditions(spec: dict | None = None) -> list[dict]:
    spec = spec or BOUNDARY_SPEC
    rows: list[dict] = []
    for group in ("shared", "entry", "execution", "reentry"):
        rows.extend(spec.get(group) or [])
    return rows


def scenario_rows(spec: dict | None = None) -> list[dict]:
    """Every declared condition, in declared order (kept for the scenario tooling)."""
    return [dict(row) for row in all_conditions(spec)]


def validate_spec(spec: dict | None = None) -> list[str]:
    """Return the problems that make a spec unusable.  Empty means it is declared.

    This is the mechanical half of "only change a condition after its expected
    behaviour and failure meaning are written down": a spec row without either
    is rejected, and a ``tcp_speed`` row inside ``execution`` that is not
    ``record`` is rejected too, because that is the exact round-7 defect.
    """
    spec = spec or BOUNDARY_SPEC
    problems: list[str] = []
    seen: set[tuple[str, str]] = set()
    for phase in ("shared", *PHASES):
        rows = spec.get(phase)
        if not isinstance(rows, list) or not rows:
            problems.append(f"phase {phase!r} is missing or empty")
            continue
        for row in rows:
            cid = str(row.get("id"))
            for field in ("phase", "unit", "threshold", "source", "cadence",
                          "disposition", "expected_behaviour", "failure_meaning",
                          "profiles", "enforce_profiles"):
                if field not in row:
                    problems.append(f"{phase}/{cid}: missing {field!r}")
            if not str(row.get("expected_behaviour") or "").strip():
                problems.append(f"{phase}/{cid}: empty expected_behaviour")
            if not str(row.get("failure_meaning") or "").strip():
                problems.append(f"{phase}/{cid}: empty failure_meaning")
            if row.get("disposition") not in (JUDGED, RECORD):
                problems.append(f"{phase}/{cid}: disposition must be {JUDGED!r} or {RECORD!r}")
            declared_phase = row.get("phase")
            if declared_phase != phase and not (phase == "shared" and declared_phase == "entry"):
                problems.append(f"{phase}/{cid}: declared phase {declared_phase!r}")
            if row.get("disposition") == RECORD and row.get("enforce_profiles"):
                problems.append(f"{phase}/{cid}: a record condition may not be enforced")
            if cid == "tcp_speed" and phase == "execution" \
                    and row.get("disposition") != RECORD:
                problems.append("execution/tcp_speed must be record: entry quiescence is not "
                                "an execution condition")
            if (declared_phase, cid) in seen and phase != "shared":
                problems.append(f"{phase}/{cid}: duplicate id within one phase")
            seen.add((declared_phase, cid))
            # Every judged/served condition states what it needs, what happens when
            # that is missing, and how strong the evidence is.  Without it a reader
            # cannot tell a pass from an absence.
            if not row.get("required_fields"):
                problems.append(f"{phase}/{cid}: no required_fields declared")
            if not str(row.get("missing_policy") or "").strip():
                problems.append(f"{phase}/{cid}: no missing_policy declared")
            if not str(row.get("evidence_credibility") or "").strip():
                problems.append(f"{phase}/{cid}: no evidence_credibility declared")
    if not spec.get("phase_rules", {}).get("entry_speed_is_never_an_execution_condition"):
        problems.append("phase_rules must assert that entry speed is never an execution condition")
    return problems


def phase_of(condition_id: str, spec: dict | None = None) -> str | None:
    for group in ("shared", "entry", "execution", "reentry"):
        for row in (spec or BOUNDARY_SPEC).get(group) or []:
            if row.get("id") == condition_id:
                return str(row.get("phase"))
    return None


# ----------------------------------------------------------------------
# measurements
# ----------------------------------------------------------------------
def tcp_speed(env) -> float | None:
    """Grip-site linear speed from the measured arm joint velocities."""
    try:
        shadow = env.shadow()
        qvel = np.asarray([float(env.data.qvel[int(env.model.jnt_dofadr[j])])
                           for j in env.arm_joint_ids()], dtype=np.float64)
        jac = shadow.jacobian()[:3, :]
        return float(np.linalg.norm(jac @ qvel))
    except Exception:  # noqa: BLE001 - evidence, not control flow
        return None


_tcp_speed = tcp_speed  # back-compat: round-7 code and tests import the private name


def _rot_angle(a, b) -> float | None:
    try:
        ra = np.asarray(a, dtype=np.float64).reshape(3, 3)
        rb = np.asarray(b, dtype=np.float64).reshape(3, 3)
        r = rb @ ra.T
        cos = float(min(1.0, max(-1.0, (np.trace(r) - 1.0) / 2.0)))
        return float(math.acos(cos))
    except Exception:  # noqa: BLE001
        return None


def gripper_opening(env) -> float | None:
    try:
        q = np.asarray(env.gripper_qpos(), dtype=np.float64)
        if q.size < 2:
            return None
        # finger joints are prismatic; separation is the sum of the two travels
        return float(np.sum(np.abs(q[:2])))
    except Exception:  # noqa: BLE001
        return None


_gripper_opening = gripper_opening


def _pair_class(other: str, policy: dict) -> str:
    """Classify one non-robot body against a stage's declared contact policy.

    ``expected`` is what the skill needs (the grasp, the support surface, the
    knob); ``ignored`` is scenery the stage does not care about; ``forbidden``
    is a fixture the arm must not touch.  Everything else is ``unknown`` and
    fails closed -- an unclassified contact is not an allowed contact.
    """
    for entry in policy.get("expected") or []:
        if other.startswith(str(entry.get("other"))):
            return "expected"
    for entry in policy.get("forbidden") or []:
        name = entry.get("other") if isinstance(entry, dict) else entry
        if other.startswith(str(name)):
            return "forbidden"
    for entry in policy.get("ignored") or []:
        if other.startswith(str(entry.get("other"))):
            return "ignored"
    return "unknown"


def pair_class(other: str, policy: dict) -> str:
    """Public entry point to :func:`_pair_class` (the motion planner uses it too)."""
    return _pair_class(other, policy)


def fixture_contact_reading(env, *, policy: dict | None = None,
                            manipulable: tuple[str, ...] | None = None) -> dict:
    """Classify every robot-vs-non-robot contact against a declared contact policy.

    The old reading returned a single count of "robot touching anything that is
    not the manipulable", which rejects a grasp (the fingers *must* touch the
    object), a placement (the object *must* touch the support) and a knob press
    (the finger *must* touch the stove).  This returns per-class counts instead:
    ``n_forbidden`` and ``n_unknown`` are the two numbers that can stop a run;
    ``n_expected`` is what a correct skill looks like, and ``n_ignored`` is
    scenery the stage declared irrelevant.
    """
    policy = policy or CONTACT_POLICY_GENERIC
    default_manipulable = ("cream_cheese_1", "akita_black_bowl_1")
    if manipulable is None:
        # Back-compat only: with a declared policy the classification below is
        # what decides, and an undeclared manipulable counts as ``unknown``.
        generic = policy.get("id") == CONTACT_POLICY_GENERIC.get("id")
        manipulable = default_manipulable if generic else ()
    try:
        model, data = env.model, env.data
        counts = {"expected": 0, "ignored": 0, "forbidden": 0, "unknown": 0}
        pairs: list[dict] = []
        for index in range(int(data.ncon)):
            contact = data.contact[index]
            b1 = model.body_id2name(int(model.geom_bodyid[int(contact.geom1)])) or ""
            b2 = model.body_id2name(int(model.geom_bodyid[int(contact.geom2)])) or ""
            r1 = b1.startswith(("robot0_", "gripper0_", "fixed_mount0_"))
            r2 = b2.startswith(("robot0_", "gripper0_", "fixed_mount0_"))
            if r1 == r2:
                continue
            other = b2 if r1 else b1
            if manipulable and other.startswith(tuple(manipulable)):
                continue
            klass = _pair_class(other, policy)
            counts[klass] += 1
            pairs.append({"geoms": [model.geom_id2name(int(contact.geom1)),
                                    model.geom_id2name(int(contact.geom2))],
                          "other_body": other, "class": klass,
                          "dist": round(float(contact.dist), 6)})
        return {
            "policy": policy.get("id"),
            "n_contacts": counts["forbidden"] + counts["unknown"],
            "n_expected": counts["expected"],
            "n_ignored": counts["ignored"],
            "n_forbidden": counts["forbidden"],
            "n_unknown": counts["unknown"],
            "pairs": pairs[:8],
            "unknown_pairs": [p for p in pairs if p["class"] == "unknown"][:5],
            "forbidden_pairs": [p for p in pairs if p["class"] == "forbidden"][:5],
        }
    except Exception as exc:  # noqa: BLE001 - unreadable is unavailable, not a pass
        return {"policy": policy.get("id"), "n_contacts": None, "n_expected": None,
                "n_forbidden": None, "n_unknown": None, "n_ignored": None,
                "pairs": [], "error": f"{type(exc).__name__}: {exc}"}


_fixture_contact = fixture_contact_reading


# ----------------------------------------------------------------------
# phase: entry
# ----------------------------------------------------------------------
def _entry_rows(spec: dict) -> list[dict]:
    rows = spec.get("entry")
    if isinstance(rows, list):
        return rows
    # round-7 verdicts carry the flat ``c_only`` list; reading them must not crash
    return list(spec.get("c_only") or [])


def entry_evidence(approach: dict | None, authorisation: dict | None = None,
                   stage_id: str | None = None) -> dict:
    """Classify a hand-off entry and decide whether it may be executed.

    Three questions stay separate: budget authorisation is decided by the ledger,
    geometric/dynamic readiness by the mechanical conditions, and *capability*
    evidence by this function.  A pass on the first two says nothing about the
    third.

    Rules (fail closed):
      * ``verified_entry`` passes; it may be reported as a reliable policy basin.
      * ``candidate_diagnostic_entry`` passes **only** with an explicit, in-plan
        exploration grant, and even then it is reported as a diagnostic.
      * ``no_evidence_entry`` never passes, grant or not: there is no basis to
        execute it, so the correct outcome is to stop and ask for a local skill.
      * an unrecognised or missing status is treated as ``no_evidence_entry``.
    """
    approach = approach or {}
    declared_status = approach.get("status")
    construction = approach.get("construction") or {}
    declared_mode = approach.get("declared_mode") or construction.get("mode")
    basin = bool(approach.get("policy_basin_evidence", False))
    source_state = bool(approach.get("source_state_evidence", False))
    unknown = False
    if declared_status in _ENTRY_VERIFIED_STATUS and basin:
        level = ENTRY_VERIFIED
    elif declared_status in _ENTRY_CANDIDATE_STATUS and declared_status is not None:
        level = ENTRY_CANDIDATE
    elif declared_status in _ENTRY_NO_EVIDENCE_STATUS and declared_status is not None:
        level = ENTRY_NO_EVIDENCE
    else:
        # missing, empty or invented label: never a pass
        level = ENTRY_NO_EVIDENCE
        unknown = True

    grant = dict(authorisation or approach.get("entry_authorisation") or {})
    per_stage = grant.get("per_stage")
    if isinstance(per_stage, dict) and stage_id is not None:
        grant = dict(per_stage.get(stage_id) or {})
    elif isinstance(per_stage, dict) and stage_id is None:
        grant = {}
    grant_stage = grant.get("stage")
    stage_matches = (grant_stage in (None, "*", stage_id))
    granted = (bool(grant.get("explore")) and bool(str(grant.get("reason") or "").strip())
               and str(grant.get("scope") or "diagnostic") == "diagnostic"
               and stage_matches)

    if level == ENTRY_VERIFIED:
        allowed = True
        why = "verified entry: the plan carries policy-basin evidence for this pose"
    elif level == ENTRY_CANDIDATE:
        allowed = granted
        why = ("candidate entry executed under an explicit diagnostic exploration grant"
               if granted else
               "candidate entry has no policy-basin evidence and the plan did not "
               "authorise exploring it")
    else:
        allowed = False
        why = ("entry evidence is missing or unrecognised; unknown is never a pass"
               if unknown else
               "the plan itself declares this entry has no evidence; it may not be executed")
    return {
        "level": level,
        "declared_status": declared_status,
        "declared_mode": declared_mode,
        "policy_basin_evidence": basin,
        "source_state_evidence": source_state,
        "unknown_label": unknown,
        "explore_authorised": bool(granted),
        "authorisation": {k: grant.get(k) for k in ("explore", "scope", "stage", "reason")
                          if k in grant},
        "allowed": bool(allowed),
        "reliable_policy_basin": bool(level == ENTRY_VERIFIED),
        "why": why,
    }


def evaluate_boundary(env, *, connector: dict, approach: dict, spec: dict | None = None,
                      target_before: dict | None = None, payload: dict | None = None,
                      skill: str = "grasp", stage_id: str | None = None,
                      profile: str = "C",
                      authorisation: dict | None = None) -> dict:
    """Evaluate the entry gate.  Unreadable evidence is ``unavailable``, never a pass.

    A condition with ``applies_to_stages`` is skipped (and recorded as skipped,
    not passed) on stages it does not cover, so stage 3 is not blocked by a
    payload measurement that the plan only declares for the transport stage.
    """
    spec = spec or BOUNDARY_SPEC
    rows = []
    skipped: list[str] = []
    deferred: list[str] = []
    tcp_pos, tcp_rot = env.tcp_pose()
    tcp_pos = np.asarray(tcp_pos, dtype=np.float64)
    approach_pos = approach.get("approach_pos")
    approach_rot = approach.get("approach_rot")
    for cond in _entry_rows(spec):
        cid = cond["id"]
        if profile not in (cond.get("profiles") or ("C",)):
            skipped.append(cid)
            continue
        if cond.get("cadence") == "first_policy_step":
            # declared entry conditions whose evidence only exists once the policy
            # client's queue is readable; the chain evaluates them there
            deferred.append(cid)
            continue
        applies = cond.get("applies_to_stages")
        if applies is not None and stage_id is not None and stage_id not in applies:
            skipped.append(cid)
            continue
        limit = cond["threshold"]
        observed = None
        note = ""
        if cid == "tcp_at_approach":
            if approach_pos is None:
                observed, note = None, "planned approach pose unavailable"
            else:
                observed = float(np.linalg.norm(tcp_pos - np.asarray(approach_pos, dtype=np.float64)))
                note = "distance from the planned approach position"
            passed = None if observed is None else bool(observed <= float(limit))
        elif cid == "tcp_orientation_aligned":
            if approach_rot is None:
                observed, note = None, "planned approach orientation unavailable"
            else:
                observed = _rot_angle(tcp_rot, np.asarray(approach_rot).reshape(3, 3))
                note = "rotation angle against the planned approach orientation"
            passed = None if observed is None else bool(observed <= float(limit))
        elif cid == "tcp_speed":
            observed = tcp_speed(env)
            note = "grip-site speed at the instant control changes hands"
            passed = None if observed is None else bool(observed <= float(limit))
        elif cid == "target_pose_unchanged":
            if not target_before or target_before.get("pos") is None \
                    or target_before.get("now_pos") is None:
                observed, note = None, "target pose at plan time or now unavailable"
                passed = None
            else:
                dp = float(np.linalg.norm(np.asarray(target_before["now_pos"], dtype=np.float64)
                                          - np.asarray(target_before["pos"], dtype=np.float64)))
                observed = {"position_m": round(dp, 6)}
                note = "target displacement since the connector planned"
                passed = bool(dp <= float(limit["position_m"]))
        elif cid == "plan_clearance":
            observed = (connector.get("planned_path_check") or {}).get("min_clearance_m")
            note = "minimum clearance over the planned path"
            passed = None if observed is None else bool(float(observed) >= float(limit))
        elif cid == "gripper_state_matches_skill":
            observed = gripper_opening(env)
            need = float(limit.get(skill, 0.0))
            note = f"finger separation for a {skill!r} hand-off (declared requirement {need:.3f} m)"
            passed = None if observed is None else bool(observed >= need)
        elif cid == "payload_ready":
            if payload is None:
                observed, note = None, "payload measurement not taken"
                passed = None
            else:
                observed = payload.get("passed")
                note = "cheese-in-bowl readiness (contact, xy, rim margin, speed, window)"
                passed = None if observed is None else bool(observed)
        elif cid == "handoff_queue_empty":
            # deferred above: the client's queue is only readable at the first
            # policy step, where the chain evaluates it
            observed, note = None, "read at the first policy step, not at the gate"
            passed = None
        else:
            observed, passed, note = None, None, f"no implementation for {cid!r}"
        rows.append({
            "id": cid,
            "phase": "entry",
            "cadence": cond.get("cadence"),
            "disposition": cond.get("disposition", JUDGED),
            "unit": cond["unit"],
            "threshold": limit,
            "observed": observed,
            "verdict": ("unavailable" if passed is None else ("passed" if passed else "failed")),
            "passed": passed,
            "evidence_strength": cond["evidence_strength"],
            "source": cond["source"],
            "expected_behaviour": cond.get("expected_behaviour"),
            "failure_meaning": cond.get("failure_meaning"),
            "note": note,
        })
    failed = [row for row in rows if row["verdict"] != "passed"]
    evidence = entry_evidence(approach, authorisation, stage_id=stage_id)
    return {
        "gate": "entry_gate",
        "phase": "entry",
        "allowed": not failed,
        "failed": [row["id"] for row in failed],
        "skipped": skipped,
        "deferred": deferred,
        "stop_reason": (None if not failed else
                        ("boundary_evidence_unavailable"
                         if any(row["verdict"] == "unavailable" for row in failed)
                         else "boundary_conditions_not_met")),
        "checks": rows,
        "skill": skill,
        "stage_id": stage_id,
        "profile": profile,
        "entry_evidence": {
            "level": evidence["level"],
            "declared_status": evidence["declared_status"],
            "declared_mode": evidence["declared_mode"],
            "explore_authorised": evidence["explore_authorised"],
            "reliable_policy_basin": evidence["reliable_policy_basin"],
            "why": evidence["why"],
        },
        "spec_version": int(spec.get("spec_version", 1)),
        "reverify_every_generations": VERIFY_EVERY_GENERATIONS,
        "protocol_only": True,
        "not_claimed": ["boundary_explicit_training", "boundary_expanding_self_improvement",
                        "learned_boundary_for_pi05"],
    }


# ----------------------------------------------------------------------
# phase: execution
# ----------------------------------------------------------------------
def _exec_row(cond: dict, *, observed, passed, note: str, extra: dict | None = None) -> dict:
    if cond.get("disposition") == RECORD:
        verdict = "recorded"
        passed = None
    else:
        verdict = ("unavailable" if passed is None else ("passed" if passed else "failed"))
    row = {
        "id": cond["id"],
        "phase": "execution",
        "cadence": cond.get("cadence"),
        "disposition": cond.get("disposition", JUDGED),
        "enforcement": list(cond.get("enforce_profiles") or []),
        "unit": cond["unit"],
        "threshold": cond["threshold"],
        "observed": observed,
        "verdict": verdict,
        "passed": passed,
        "evidence_strength": cond["evidence_strength"],
        "source": cond["source"],
        "expected_behaviour": cond.get("expected_behaviour"),
        "failure_meaning": cond.get("failure_meaning"),
        "note": note,
    }
    if extra:
        row.update(extra)
    return row


def _applicable(cond: dict, *, stage_id: str | None, atom_kind: str | None,
                profile: str) -> bool:
    if profile not in (cond.get("profiles") or ("C",)):
        return False
    stages = cond.get("applies_to_stages")
    if stages is not None and stage_id is not None and stage_id not in stages:
        return False
    kinds = cond.get("applies_to_atom_kinds")
    if kinds is not None:
        if atom_kind is None or atom_kind not in kinds:
            return False
    return True


def evaluate_execution_step(*, action, gripper_command: float | None,
                            gripper_closed_before: bool | None, xy_offset_m: float | None,
                            tcp_speed_m_s: float | None = None, atom_kind: str | None = None,
                            stage_id: str | None = None, profile: str = "C",
                            spec: dict | None = None, index: int | None = None,
                            generation: int | None = None) -> dict:
    """Per-step execution conditions.  Never asks for quiescence.

    ``gripper_closed_before`` is the state *before* this action.  A release is the
    first closed-to-open transition, so the check needs both sides of the edge.
    """
    spec = spec or BOUNDARY_SPEC
    rows: list[dict] = []
    skipped: list[str] = []
    try:
        vec = np.asarray(action, dtype=np.float64).reshape(-1)
    except Exception:  # noqa: BLE001
        vec = np.asarray([], dtype=np.float64)
    for cond in spec.get("execution") or []:
        cid = cond["id"]
        if cond.get("cadence") != "per_step":
            continue
        if not _applicable(cond, stage_id=stage_id, atom_kind=atom_kind, profile=profile):
            skipped.append(cid)
            continue
        if cid == "action_contract_ok":
            finite = bool(vec.size and np.all(np.isfinite(vec)))
            max_abs = (float(np.max(np.abs(vec))) if finite else None)
            passed = bool(vec.size == 7 and finite and max_abs is not None
                          and max_abs <= ACTION_ABS_MAX)
            rows.append(_exec_row(
                cond,
                observed={"dim": int(vec.size), "finite": finite, "max_abs": max_abs},
                passed=passed,
                note=("finite 7-D command inside 5x the OSC clip; saturation at 1.0 is "
                      "counted separately and is not a failure")))
        elif cid == "payload_released_before_destination":
            if gripper_closed_before is None or gripper_command is None:
                rows.append(_exec_row(cond, observed=None, passed=None,
                                      note="gripper state or command unavailable"))
                continue
            released = bool(gripper_closed_before and float(gripper_command) < -0.5)
            if not released:
                rows.append(_exec_row(
                    cond, observed={"released": False, "xy_offset_m": xy_offset_m},
                    passed=True,
                    note="no closed-to-open transition on this step"))
                continue
            if xy_offset_m is None:
                rows.append(_exec_row(cond, observed={"released": True, "xy_offset_m": None},
                                      passed=None,
                                      note="a release happened but the destination distance "
                                           "could not be read"))
                continue
            inside = bool(float(xy_offset_m) <= DESTINATION_XY_TOL_M)
            rows.append(_exec_row(
                cond, observed={"released": True, "xy_offset_m": round(float(xy_offset_m), 6),
                                "destination_tolerance_m": DESTINATION_XY_TOL_M},
                passed=inside,
                note=("released over the destination" if inside else
                      "released away from the destination: carrying can no longer reach the atom")))
        elif cid == "tcp_speed":
            rows.append(_exec_row(
                cond, observed=tcp_speed_m_s, passed=None,
                note=("evidence only: normal policy motion is expected to exceed the entry "
                      "bound of 0.05 m/s, so this row can never stop a run")))
        else:
            rows.append(_exec_row(cond, observed=None, passed=None,
                                  note=f"no per-step implementation for {cid!r}"))
    failed = _judged_failures(rows, profile=profile, spec=spec)
    return {
        "gate": "execution_step",
        "phase": "execution",
        "cadence": "per_step",
        "index": index,
        "generation": generation,
        "allowed": not failed,
        "failed": [row["id"] for row in failed],
        "stop_reason": _exec_stop_reason(failed),
        "checks": rows,
        "skipped": skipped,
        "profile": profile,
    }


def _contact_verdict(reading) -> tuple[bool | None, dict]:
    """Turn a contact reading into (passed, observed) for a judged contact row.

    Accepts both the new classified reading and a bare legacy count, so an
    old evidence blob cannot be silently re-read as "no contacts".
    """
    if reading is None:
        return None, None
    if isinstance(reading, (int, np.integer)):
        n = int(reading)
        return bool(n == 0), {"legacy_n_contacts": n}
    if not isinstance(reading, dict):
        return None, None
    forbidden = reading.get("n_forbidden")
    unknown = reading.get("n_unknown")
    if forbidden is None or unknown is None:
        return None, {"policy": reading.get("policy"), "reason": "counts unavailable"}
    observed = {
        "policy": reading.get("policy"),
        "n_expected": reading.get("n_expected"),
        "n_forbidden": int(forbidden),
        "n_unknown": int(unknown),
        "n_ignored": reading.get("n_ignored"),
        "forbidden_pairs": reading.get("forbidden_pairs") or [],
        "unknown_pairs": reading.get("unknown_pairs") or [],
    }
    return bool(int(forbidden) == 0 and int(unknown) == 0), observed


def evaluate_execution_window(*, prior: dict | None, fixture_contacts,
                              target_body: str | None, target_pose_finite: bool | None,
                              progress: dict | None, atom_kind: str | None = None,
                              stage_id: str | None = None, profile: str = "C",
                              spec: dict | None = None, generation: int | None = None,
                              index: int | None = None) -> dict:
    """Per-generation-window execution conditions (identity, prior goal, safety, progress)."""
    spec = spec or BOUNDARY_SPEC
    rows: list[dict] = []
    skipped: list[str] = []
    for cond in spec.get("execution") or []:
        cid = cond["id"]
        if cond.get("cadence") != "per_generation_window":
            continue
        if not _applicable(cond, stage_id=stage_id, atom_kind=atom_kind, profile=profile):
            skipped.append(cid)
            continue
        if cid == "prior_objective_held":
            if prior is None:
                skipped.append(cid)
                continue
            passed = None if prior.get("passed") is None else bool(prior.get("passed"))
            rows.append(_exec_row(cond, observed=prior.get("passed"), passed=passed,
                                  note="previous stage's atom, re-read now"))
        elif cid == "fixture_contact_clear":
            passed, observed = _contact_verdict(fixture_contacts)
            rows.append(_exec_row(
                cond, observed=observed, passed=passed,
                note=("only forbidden fixtures or unclassified pairs stop the run; "
                      "grasp / support / placement / knob contact is expected and "
                      "counted separately")))
        elif cid == "target_identity_stable":
            passed = None if target_pose_finite is None else bool(
                target_body is not None and target_pose_finite)
            rows.append(_exec_row(cond,
                                  observed={"body": target_body,
                                            "pose_finite": target_pose_finite},
                                  passed=passed,
                                  note="the manipulated body still resolves with a finite pose"))
        elif cid == "progress_not_stalled":
            rows.append(_exec_row(cond, observed=progress, passed=None,
                                  note="evidence only: a stall is recorded, never stopped on"))
        else:
            rows.append(_exec_row(cond, observed=None, passed=None,
                                  note=f"no window implementation for {cid!r}"))
    failed = _judged_failures(rows, profile=profile, spec=spec)
    return {
        "gate": "execution_window",
        "phase": "execution",
        "cadence": "per_generation_window",
        "index": index,
        "generation": generation,
        "allowed": not failed,
        "failed": [row["id"] for row in failed],
        "stop_reason": _exec_stop_reason(failed),
        "checks": rows,
        "skipped": skipped,
        "profile": profile,
    }


def _judged_failures(rows: list[dict], *, profile: str, spec: dict) -> list[dict]:
    """Only judged rows the *running profile* is declared to enforce can stop a run."""
    enforce = {cid for cid in
               (row["id"] for row in all_conditions(spec)
                if profile in (row.get("enforce_profiles") or []))}
    return [row for row in rows
            if row["disposition"] == JUDGED and row["id"] in enforce
            and row["verdict"] != "passed"]


def _exec_stop_reason(failed: list[dict]) -> str | None:
    if not failed:
        return None
    if any(row["verdict"] == "unavailable" for row in failed):
        return "boundary_evidence_unavailable"
    return {
        "action_contract_ok": "action_contract_violated",
        "payload_released_before_destination": "payload_released_before_atom",
        "prior_objective_held": "prior_atom_lost_mid_skill",
        "fixture_contact_clear": "fixture_contact_mid_skill",
        "target_identity_stable": "target_identity_lost",
    }.get(failed[0]["id"], "execution_conditions_not_met")


# ----------------------------------------------------------------------
# phase: reentry
# ----------------------------------------------------------------------
def evaluate_reentry(env, *, connector: dict, approach: dict, target_before: dict | None,
                     payload: dict | None, skill: str = "grasp", stage_id: str | None = None,
                     queue_pending: int | None = None, replanned_from_current_pose: bool | None = None,
                     spec: dict | None = None) -> dict:
    """The gate before the connector moves the arm again.

    It **re-evaluates the whole entry set** rather than reusing the first
    hand-off's result, then adds the conditions that only exist on a second
    hand-off.  ``enabled=false`` is still returned with the checked rows so a
    reader can see what *would* have been asked.
    """
    spec = spec or BOUNDARY_SPEC
    state = spec.get("phase_rules") or {}
    entry = evaluate_boundary(env, connector=connector, approach=approach, spec=spec,
                              target_before=target_before, payload=payload,
                              skill=skill, stage_id=stage_id, profile="C")
    rows: list[dict] = []
    for cond in spec.get("reentry") or []:
        cid = cond["id"]
        if cid == "reentry_full_entry_reevaluation":
            rows.append(_exec_row(dict(cond, phase="reentry"),
                                  observed=len(entry["checks"]),
                                  passed=True,
                                  note="the entry set above was evaluated in this call"))
        elif cid == "policy_queue_drained":
            passed = None if queue_pending is None else bool(int(queue_pending) == 0)
            rows.append(_exec_row(dict(cond, phase="reentry"),
                                  observed=queue_pending, passed=passed,
                                  note="no cached policy action may survive a re-entry"))
        elif cid == "target_pose_replan_required":
            passed = (None if replanned_from_current_pose is None
                      else bool(replanned_from_current_pose))
            rows.append(_exec_row(dict(cond, phase="reentry"),
                                  observed=replanned_from_current_pose, passed=passed,
                                  note="the re-entry plan must be computed from the current pose"))
        elif cid == "gripper_state_matches_next_skill":
            observed = gripper_opening(env)
            need = float((cond.get("threshold") or {}).get(skill, 0.0))
            passed = None if observed is None else bool(observed >= need)
            rows.append(_exec_row(dict(cond, phase="reentry"),
                                  observed=observed, passed=passed,
                                  note=f"finger separation for a {skill!r} re-entry"))
        else:
            rows.append(_exec_row(dict(cond, phase="reentry"), observed=None, passed=None,
                                  note=f"no reentry implementation for {cid!r}"))
    entry_failed = list(entry["failed"])
    own_failed = [row["id"] for row in rows if row["verdict"] != "passed"]
    return {
        "gate": "reentry_gate",
        "phase": "reentry",
        "enabled": bool(state.get("reentry_enabled_this_round", False)),
        "disabled_because": state.get("reentry_disabled_because"),
        "reevaluated_from_scratch": True,
        "entry_gate": entry,
        "checks": rows,
        "allowed": bool(not entry_failed and not own_failed),
        "failed": entry_failed + own_failed,
        "stop_reason": ("reentry_conditions_not_met"
                        if (entry_failed or own_failed) else None),
        "skill": skill,
        "stage_id": stage_id,
    }


# ----------------------------------------------------------------------
# phase: shared guard (B and C alike)
# ----------------------------------------------------------------------
def evaluate_shared_guard(env, *, prior: dict | None, connector: dict, skill: str = "grasp",
                          spec: dict | None = None,
                          init_state: dict | None = None,
                          stage_id: str | None = None,
                          approach: dict | None = None,
                          authorisation: dict | None = None) -> dict:
    """The guard both B and C evaluate; nothing here is a C advantage."""
    spec = spec or BOUNDARY_SPEC
    rows = []
    skipped: list[str] = []
    for cond in spec.get("shared", []):
        cid = cond["id"]
        observed = None
        passed = None
        note = ""
        if cid == "init_state_matches_frozen":
            if init_state is None:
                observed, note = None, "no init-state evidence was supplied"
            elif not init_state.get("checked"):
                # An inherited state (stage > 1) is not a pass and not a failure:
                # this chain never re-resets, so the frozen expectation only
                # describes the chain's first stage.  Recorded as skipped.
                rows.append({
                    "id": cid, "phase": "entry", "unit": cond["unit"],
                    "threshold": cond["threshold"],
                    "observed": {"live_digest": (init_state.get("live") or {}).get(
                        "init_state"), "why": init_state.get("why")},
                    "verdict": "skipped", "passed": None,
                    "evidence_strength": cond["evidence_strength"],
                    "source": cond["source"],
                    "expected_behaviour": cond.get("expected_behaviour"),
                    "failure_meaning": cond.get("failure_meaning"),
                    "note": "stage inherits the previous stage's state; nothing to compare",
                })
                skipped.append(cid)
                continue
            observed = {"rows": init_state.get("rows"), "failed": init_state.get("failed")}
            passed = init_state.get("ok")
            note = ("live init state equals the frozen digests" if passed
                    else "live init state differs from the frozen digests")
        elif cid == "prior_atom_held":
            if prior is None:
                observed, note = None, "no previous stage in this chain"
                passed = True
            else:
                observed = prior.get("passed")
                passed = None if observed is None else bool(observed)
                note = "previous stage's atom re-read now"
        elif cid == "no_fixture_contact_at_handoff":
            reading = fixture_contact_reading(env, policy=contact_policy(stage_id))
            passed, observed = _contact_verdict(reading)
            note = ("robot contacts classified against the stage's declared contact policy; "
                    "forbidden fixtures and unclassified pairs fail")
        elif cid == "connector_actual_path_clear":
            observed = (connector.get("actual_path_check") or {}).get("ok")
            passed = None if observed is None else bool(observed)
            note = "collision re-check of the executed trajectory"
        elif cid == "entry_evidence_authorised":
            # Capability evidence, not geometry.  ``approach is None`` means the
            # chain could not even state which pose it would hand over from, and
            # that is a failure, never an "unknown so let it run".
            evidence = entry_evidence(approach, authorisation, stage_id=stage_id)
            observed = {
                "level": evidence["level"],
                "declared_status": evidence["declared_status"],
                "declared_mode": evidence["declared_mode"],
                "policy_basin_evidence": evidence["policy_basin_evidence"],
                "source_state_evidence": evidence["source_state_evidence"],
                "unknown_label": evidence["unknown_label"],
                "explore_authorised": evidence["explore_authorised"],
                "authorisation": evidence["authorisation"],
                "reliable_policy_basin": evidence["reliable_policy_basin"],
                "why": evidence["why"],
            }
            passed = bool(evidence["allowed"])
            note = evidence["why"]
        elif cid == "gripper_state_matches_skill":
            opening = gripper_opening(env)
            need = float(cond["threshold"].get(skill, 0.0))
            observed = opening
            passed = None if opening is None else bool(opening >= need)
            note = f"finger separation for a {skill!r} skill"
        rows.append({
            "id": cid, "phase": "entry", "unit": cond["unit"], "threshold": cond["threshold"],
            "observed": observed,
            "verdict": ("unavailable" if passed is None else ("passed" if passed else "failed")),
            "passed": passed, "evidence_strength": cond["evidence_strength"],
            "source": cond["source"],
            "expected_behaviour": cond.get("expected_behaviour"),
            "failure_meaning": cond.get("failure_meaning"),
            "note": note,
        })
    failed = [row for row in rows
              if row["verdict"] in ("failed", "unavailable")]
    return {"gate": "shared_guard", "phase": "entry", "allowed": not failed,
            "failed": [row["id"] for row in failed], "checks": rows,
            "skipped": skipped}


__all__ = [
    "ACTION_ABS_MAX", "ACTION_LAYERS", "BOUNDARY_SPEC", "CANDIDATE", "CONTACT_POLICY",
    "CONTACT_POLICY_GENERIC", "DECLARED_EVIDENCE", "DESTINATION_XY_TOL_M", "GUARD",
    "JUDGED", "MEASURED", "PHASES", "RECORD", "SPEC_VERSION", "STALL_WINDOW_GENERATIONS",
    "all_conditions", "contact_policy", "evaluate_boundary", "evaluate_execution_step",
    "evaluate_execution_window", "evaluate_reentry", "evaluate_shared_guard",
    "fixture_contact_reading", "gripper_opening", "phase_of", "scenario_rows",
    "tcp_speed", "validate_spec",
]

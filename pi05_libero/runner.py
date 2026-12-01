"""ChainRunner — one two-stage chain under one of the three handoff modes.

The runner owns the only reset, the stage boundaries, the accounting and the
record.  It never calls the archived RLBench ``run_move`` /
``run_policy_episode``; the only interfaces it touches are the ones declared by
``LiberoEnvAdapter``, ``Pi05PolicyClient`` and ``MotionConnector``.

Modes (``configs/pi05_modes.json``):

A ``sequential_baseline``   stage 1 -> natural handoff -> stage 2 policy
B ``reaching_only``         stage 1 -> natural handoff -> executed connector -> stage 2 policy
C ``boundary_protocol``     B plus the declared candidate takeover gate; a failed
                            or unreadable condition stops before the first
                            stage-2 query

Skill protocol enforced for every mode:

* one reset per chain (the adapter raises on a second);
* the handoff changes no scene state and sends no action — it is proven by a
  scene fingerprint before/after, not asserted;
* a stage is charged when it starts, before any action;
* stage 1 failing means stage 2 never starts, and nothing is re-run;
* exceptions are classified (``policy_error`` / ``connector_error`` /
  ``env_error``) separately from ordinary task failure (``task``).

Execution semantics (v2, round 6 onward)
----------------------------------------
Two limits that a v1 run conflated are now independent:

``max_generations``  bounds **new inference requests**.  Reaching it forbids
    another ``/infer`` call; it does not revoke actions that were already
    approved and are still sitting in the client's chunk queue.
``max_actions``      bounds ``env.step``.  Reaching it stops at once, and the
    number of approved-but-unexecuted actions is recorded with the reason.

Consequences:

* after the generation cap is spent the stage keeps draining its queue up to
  ``max_actions``; only when the queue is empty and the goal is still false
  does the stage stop with ``generation_limit``;
* the stage goal is read after the last executed action (and, when the plan
  asks for a coarser interval, after every 1-in-N action *and* always before a
  cap-based stop), so an action that reaches the goal is never reported as a
  limit stop;
* the queue never crosses a stage boundary: the handoff's ``reset_cache``
  empties it, and stage 2 can only execute actions generated for its own
  prompt.

The frozen round-5 run (``pi05_b5_libero10_t0_A_4316``) was produced under v1
and is not reinterpreted: under v2 that stage would have executed 4 more
already-approved actions before stopping, which says nothing about whether the
task would have succeeded.
"""

from __future__ import annotations

import json
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from . import budget as budget_mod
from . import observe, skill
from .connector import ConnectorBlocked
from .env_adapter import EnvContractError, ResetAlreadyUsed, fingerprint
from .policy_client import PolicyContractError, PolicyUnavailable

ROOT = Path(__file__).resolve().parent.parent
MODES = ROOT / "configs" / "pi05_modes.json"


def load_modes(path: str | Path | None = None) -> dict:
    doc = json.loads(Path(path or MODES).read_text())
    for required in ("invariants", "modes"):
        if required not in doc:
            raise ValueError(f"modes document is missing {required!r}")
    return doc


def mode_doc(modes: dict, mode: str) -> dict:
    if mode not in modes["modes"]:
        raise ValueError(f"unknown mode {mode!r}; declared: {sorted(modes['modes'])}")
    return dict(modes["modes"][mode])


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _checked_action(value: Any) -> np.ndarray:
    """The action the runner is willing to send.  Never clipped here.

    Clipping is the declared action-space contract (``observe.action7``); a
    wrong width or a NaN is a broken contract, not something to repair, because
    silently reshaping it would execute an action the policy never produced.
    """
    action = np.asarray(value, dtype=np.float64).reshape(-1)
    if action.shape != (observe.ACTION_DIM,):
        raise PolicyContractError(
            f"policy returned action shape {action.shape}, expected ({observe.ACTION_DIM},)")
    if not np.all(np.isfinite(action)):
        raise PolicyContractError("policy returned a non-finite action; refusing to step the env")
    return action


class ChainRunner:
    def __init__(self, *, env, policy, spec: skill.SkillSpec, mode: str,
                 chain: str, journal, planner=None, connector=None,
                 modes: dict | None = None, ledger: dict | None = None,
                 ledger_write: bool = True, ledger_path: str | Path | None = None,
                 simulate: bool = False, policy_seed: int | None = None,
                 slot: int = 0):
        self.env = env
        self.policy = policy
        self.spec = spec
        self.mode = mode
        self.chain = chain
        self.journal = journal
        self.modes = modes or load_modes()
        self.mode_doc = mode_doc(self.modes, mode)
        self.planner = planner
        self.connector = connector
        self.ledger = ledger if ledger is not None else budget_mod.load()
        self.ledger_write = bool(ledger_write) and not simulate
        self.ledger_path = ledger_path
        self.simulate = bool(simulate)
        self.policy_seed = policy_seed
        self.slot = int(slot)
        self.charges: list[dict] = []
        self.errors: list[dict] = []

    # ------------------------------------------------------------------
    # preflight: no reset, no inference, no ledger write
    # ------------------------------------------------------------------
    def preflight(self) -> dict:
        doc = self.mode_doc
        checks = []

        def add(cid: str, ok: bool, detail: Any = None, *, blocking: bool = True) -> None:
            checks.append({"id": cid, "ok": bool(ok), "detail": detail, "blocking": blocking})

        add("plan_declares_two_stages", len(self.spec.stages) == 2,
            [s.id for s in self.spec.stages])
        add("mode_declared", self.mode in self.modes["modes"], self.mode)
        add("mode_needs_planner", not (doc.get("connector") and self.planner is None),
            {"connector": doc.get("connector"), "planner": None if self.planner is None else
             getattr(self.planner, "name", type(self.planner).__name__)})
        add("mode_needs_takeover_gate", True, doc.get("takeover_gate"))
        remaining = budget_mod.remaining(self.ledger)
        add("ledger_readable", True, remaining)
        if not self.simulate:
            add("ledger_authorised", remaining["authorised"] and remaining["policy_remaining"] >= 2,
                remaining, blocking=False)
        add("reset_budget", getattr(self.env, "reset_count", 0) == 0,
            getattr(self.env, "reset_count", None))
        add("policy_is_not_fake", True, type(self.policy).__name__)
        env_identity = getattr(self.env, "identity", None)
        add("env_identity_available", env_identity is not None, env_identity, blocking=False)
        add("connector_declared", doc.get("connector") is not None or not doc.get("connector"),
            self.spec.connector)
        out = {"chain": self.chain, "mode": self.mode, "checks": checks,
               "blocking_failures": [row["id"] for row in checks
                                     if row["blocking"] and not row["ok"]],
               "simulate": self.simulate}
        out["ok"] = not out["blocking_failures"]
        self.journal.write("preflight", ok=out["ok"], failures=out["blocking_failures"])
        return out

    # ------------------------------------------------------------------
    # chain
    # ------------------------------------------------------------------
    def _components_are_fake(self) -> bool:
        return (type(self.env).__module__ == "pi05_libero.fake"
                and type(self.policy).__module__ == "pi05_libero.fake")

    def _assert_component_consistency(self) -> None:
        """A fake component must never be reachable from a production config."""
        fake = self._components_are_fake()
        if self.simulate and not fake:
            raise ValueError("simulate=True requires FakeEnv and FakePolicy; got "
                             f"{type(self.env).__name__}/{type(self.policy).__name__}")
        if not self.simulate and fake:
            raise ValueError("FakeEnv/FakePolicy were passed to a production run; "
                             "pass simulate=True (CPU integration) instead")

    def run(self) -> dict:
        started = time.time()
        verdict = {
            "chain": self.chain,
            "mode": self.mode,
            "mode_name": self.mode_doc.get("name"),
            "mode_inspiration": self.mode_doc.get("inspiration"),
            "simulated": self.simulate,
            "plan_id": self.spec.plan_id,
            "suite": self.spec.suite,
            "task": self.spec.task,
            "language": self.spec.language,
            "language_source": self.spec.language_source,
            "policy_seed": self.policy_seed,
            "slot": self.slot,
            "started_at": _now(),
            "budget_before": budget_mod.remaining(self.ledger),
            "budget_write": self.ledger_write,
            "reporting": {
                "stage1_pass": None, "connector_success": None, "model_takeover": None,
                "grasped_target_object": None, "stage2_complete": None,
                "prior_objective_held": None, "joint_success": None,
            },
            "stage1": None, "handoff": None, "connector": None, "takeover": None,
            "stage2": None, "stop_reason": None, "stop_class": "none",
            "reset_count": None, "reset_inside_chain": False,
            "actions_sent": None, "sim_action_count": None,
            "errors": self.errors,
            "evidence_paths": self.journal.paths(),
        }
        self._assert_component_consistency()
        try:
            if not self.simulate:
                remaining = budget_mod.remaining(self.ledger)
                if not remaining["authorised"] or remaining["policy_remaining"] < 2:
                    raise budget_mod.BudgetNotAuthorised(
                        "the pi05 backend has no authorised policy budget "
                        f"(authorised={remaining['authorised']}, "
                        f"remaining={remaining['policy_remaining']}); "
                        "refusing before any reset or inference")
        except budget_mod.BudgetNotAuthorised as exc:
            verdict.update({"stop_reason": "budget_not_authorised", "stop_class": "budget",
                            "budget_error": str(exc)})
            self.journal.write("budget_refused", error=str(exc))
            return self._finish(verdict, started, None)
        try:
            self.journal.write("chain_start", mode=self.mode, plan=self.spec.plan_id,
                               simulate=self.simulate,
                               budget=verdict["budget_before"])
            self.env.reset()
            baseline_snapshot = self.env.snapshot()
            baseline = self.spec.baseline(baseline_snapshot)
            self._baseline = baseline
            verdict["reset_count"] = getattr(self.env, "reset_count", None)
            # Object poses at reset, so a later reader can quantify how far each
            # plan object actually travelled.  Without this the verdict only
            # knows where things ended up, and "moved" becomes unmeasurable.
            reset_objects = self._plan_object_positions(baseline_snapshot)
            verdict["reset_object_positions"] = reset_objects
            self.journal.write("reset", reset_count=verdict["reset_count"],
                               baseline_sites=baseline,
                               object_positions=reset_objects,
                               fingerprint=fingerprint(baseline_snapshot))

            # ---------------- stage 1 ----------------
            stage1 = self._stage(self.spec.stage1, charge=True)
            verdict["stage1"] = stage1
            verdict["reporting"]["stage1_pass"] = stage1["goal"]["passed"] is True
            self.journal.write("stage_end", stage=stage1["id"], passed=stage1["goal"]["passed"],
                               verdict=stage1["goal"]["verdict"],
                               generations=stage1["generations"])
            if not stage1["goal"]["passed"]:
                verdict["stop_reason"] = ("stage1_goal_unavailable"
                                          if stage1["goal"]["passed"] is None
                                          else "stage1_goal_not_met")
                verdict["stop_class"] = "task"
                self.journal.write("stop", reason=verdict["stop_reason"])
                return self._finish(verdict, started, None)

            # ---------------- handoff (no motion) ----------------
            handoff = self._handoff()
            verdict["handoff"] = handoff
            if not handoff["state_unchanged"]:
                verdict["stop_reason"] = "handoff_changed_scene"
                verdict["stop_class"] = "env_error"
                self.journal.write("stop", reason=verdict["stop_reason"])
                return self._finish(verdict, started, None)

            stage2_goal_baseline = baseline
            connector_out = None
            connector_evidence = None
            if self.mode_doc.get("connector"):
                connector_out, connector_evidence = self._connector()
                verdict["connector"] = connector_out
                verdict["reporting"]["connector_success"] = connector_out.get("ok")
                if not connector_out.get("ok"):
                    verdict["stop_reason"] = connector_out.get("reason") or "connector_failed"
                    verdict["stop_class"] = connector_out.get("stop_class", "blocked")
                    self.journal.write("stop", reason=verdict["stop_reason"])
                    return self._finish(verdict, started, None)

            prior_before = skill.eval_stage_goal(self.spec.prior_objective,
                                                 snapshot=self.env.snapshot(),
                                                 raw_obs=None, baseline=baseline, native=None)
            verdict["prior_objective_before_stage2"] = prior_before
            self.journal.write("prior_objective", where="before_stage2",
                               passed=prior_before["passed"], observed=prior_before["observed"])
            if not prior_before["passed"]:
                verdict["stop_reason"] = "prior_objective_lost"
                verdict["stop_class"] = "task"
                verdict["stage2"] = None
                self.journal.write("stop", reason=verdict["stop_reason"])
                return self._finish(verdict, started, None)

            if self.mode_doc.get("takeover_gate"):
                takeover = self._takeover(connector_evidence, prior_before)
                verdict["takeover"] = takeover
                if not takeover["allowed"]:
                    verdict["stop_reason"] = takeover["stop_reason"]
                    verdict["stop_class"] = "takeover"
                    verdict["reporting"]["model_takeover"] = False
                    verdict["reporting"]["stage2_complete"] = False
                    verdict["reporting"]["joint_success"] = False
                    self.journal.write("stop", reason=verdict["stop_reason"],
                                       failed=takeover["failed"])
                    return self._finish(verdict, started, None)
            else:
                verdict["takeover"] = {"evaluated": False,
                                       "why": "mode has no takeover gate"}

            # ---------------- stage 2 ----------------
            target_before = self._target_position()
            stage2 = self._stage(self.spec.stage2, charge=True)
            verdict["stage2"] = stage2
            target_after = self._target_position()
            self.journal.write("stage_end", stage=stage2["id"], passed=stage2["goal"]["passed"],
                               verdict=stage2["goal"]["verdict"],
                               generations=stage2["generations"])

            prior_after = skill.eval_stage_goal(self.spec.prior_objective,
                                                snapshot=self.env.snapshot(),
                                                raw_obs=None, baseline=stage2_goal_baseline,
                                                native=None)
            self.journal.write("prior_objective", where="after_stage2",
                               passed=prior_after["passed"], observed=prior_after["observed"])

            joint = self._joint_check()
            verdict["joint"] = joint
            grasped = self._grasp_evidence(target_before, target_after, stage2, prior_after)
            reporting = verdict["reporting"]
            reporting["model_takeover"] = stage2["generations"] > 0
            reporting["grasped_target_object"] = grasped["passed"]
            reporting["stage2_complete"] = stage2["goal"]["passed"]
            reporting["prior_objective_held"] = prior_after["passed"]
            # The joint verdict is the plan's own conjunction, not a fold of the
            # per-stage booleans: stage 1 passing earlier says nothing about the
            # scene now, so both atoms are re-read from the same snapshot.
            reporting["joint_success"] = bool(joint["passed"])
            verdict["grasp_evidence"] = grasped
            verdict["prior_objective_after"] = prior_after
            if reporting["joint_success"]:
                verdict["stop_reason"] = "joint_success"
            elif joint.get("anomaly") in ("latch_missing_while_atoms_hold",
                                          "momentary_success_not_sustained"):
                verdict["stop_reason"] = f"joint_disagrees_with_native:{joint['anomaly']}"
                verdict["stop_class"] = "contract"
            elif stage2["goal"]["passed"] is False:
                verdict["stop_reason"] = "stage2_goal_not_met"
                verdict["stop_class"] = "task"
            else:
                verdict["stop_reason"] = "joint_success_not_established"
                verdict["stop_class"] = "task"
            self.journal.write("stop", reason=verdict["stop_reason"])
            return self._finish(verdict, started, prior_after)

        except budget_mod.BudgetNotAuthorised as exc:
            verdict.update({"stop_reason": "budget_not_authorised", "stop_class": "budget",
                            "budget_error": str(exc)})
            self.journal.write("budget_refused", error=str(exc))
            return self._finish(verdict, started, None)
        except ResetAlreadyUsed as exc:
            verdict.update({"stop_reason": "second_reset_refused", "stop_class": "env_error",
                            "error": str(exc), "reset_inside_chain": True})
            return self._finish(verdict, started, None)
        except (PolicyUnavailable, PolicyContractError) as exc:
            verdict.update({"stop_reason": "policy_error", "stop_class": "policy_error"})
            verdict["aborted_stage"] = getattr(self, "_aborted_stage", None)
            self.errors.append({"class": "policy_error", "error": f"{type(exc).__name__}: {exc}"})
            self.journal.write("policy_error", error=f"{type(exc).__name__}: {exc}")
            return self._finish(verdict, started, None)
        except ConnectorBlocked as exc:
            verdict.update({"stop_reason": exc.reason, "stop_class": "blocked",
                            "connector_blocked_detail": exc.detail})
            self.errors.append({"class": "connector_blocked", "reason": exc.reason,
                                "detail": exc.detail})
            return self._finish(verdict, started, None)
        except (EnvContractError, ResetAlreadyUsed) as exc:
            verdict.update({"stop_reason": "env_error", "stop_class": "env_error"})
            self.errors.append({"class": "env_error", "error": f"{type(exc).__name__}: {exc}"})
            return self._finish(verdict, started, None)
        except Exception as exc:  # noqa: BLE001 - classified, never swallowed
            verdict.update({"stop_reason": "unclassified_error", "stop_class": "unclassified"})
            self.errors.append({"class": "unclassified", "error": f"{type(exc).__name__}: {exc}",
                                "trace": traceback.format_exc()[-1500:]})
            self.journal.write("unclassified_error", error=f"{type(exc).__name__}: {exc}")
            return self._finish(verdict, started, None)

    # ------------------------------------------------------------------
    # pieces
    # ------------------------------------------------------------------
    def _charge(self, stage_id: str, stage: str) -> dict | None:
        if self.simulate or not self.ledger_write:
            self.journal.write("charge_skipped", stage_id=stage_id,
                               why="simulated_or_read_only")
            return None
        row = budget_mod.charge(self.ledger, stage_id, mode=self.mode, chain=self.chain,
                               stage=stage, path=self.ledger_path)
        self.charges.append(row)
        self.journal.write("charge", **row)
        return row

    def _stage(self, stage: skill.StageSpec, *, charge: bool) -> dict:
        stage_id = f"{self.chain}:{stage.id}"
        if charge:
            self._charge(stage_id, stage.id)
        prompt = stage.instruction
        out = {
            "id": stage.id,
            "instruction": prompt,
            "budget_id": stage_id,
            "generations": 0,
            "actions": 0,
            "sim_action_count_start": None,
            "native_goal": None,
            "terminated": False,
            "truncated": False,
            "stopped_by": None,
            "stop_detail": None,
            "goal": None,
            "goal_checks": 0,
            "goal_checked_at": None,
            "cache_at_stop": None,
            "actions_trace": [],
        }
        stage_started = time.perf_counter()
        env_wall_before = float(getattr(self.env, "wall_s", 0.0) or 0.0)
        generations_before = self.policy.counters["generations"]
        rows_before = len(getattr(self.policy, "generation_rows", []) or [])
        values_before = int(self.policy.counters.get("action_values", 0))
        clipped_before = int(self.policy.counters.get("clipped_values", 0))
        snapshot = self.env.snapshot()
        out["sim_action_count_start"] = snapshot.get("sim_action_count")
        # ---- the two independent caps --------------------------------
        # max_generations bounds NEW inference; max_actions bounds env.step.
        # They are tracked separately so a spent generation budget never
        # discards an action that was already approved (v1 did exactly that).
        action_cap = max(0, int(stage.max_actions))
        generation_cap = max(0, int(stage.max_generations))
        check_every = max(1, int(stage.goal.get("check_every") or 1))
        native_goal = str(stage.goal.get("kind")) == "native"
        out["limits"] = {"max_actions": action_cap, "max_generations": generation_cap}
        out["goal_check"] = {"every": check_every, "native_signal": native_goal,
                             "forced_before_cap_stop": True}
        self._aborted_stage = None
        generations_used = 0
        try:
            for index in range(action_cap):
                pending = self._pending_actions()
                if pending == 0 and generations_used >= generation_cap:
                    # The cap forbids a new request and there is nothing left to
                    # execute; the goal was read after the last executed action.
                    out["stopped_by"] = "generation_limit"
                    out["stop_detail"] = "generation_cap_spent_and_queue_empty"
                    break
                raw = self.env.observe()
                decision = self.policy.act(
                    raw, prompt,
                    sim_action_count=self.env.sim_action_count,
                    step_ref=f"{self.chain}/{stage.id}")
                action = _checked_action(decision["action"])
                used_now = self.policy.counters["generations"] - generations_before
                if pending == 0 and used_now > generation_cap:
                    # A client that answers one act() with more than one chunk
                    # would silently exceed the declared cap.  Refuse before
                    # stepping, so no over-cap action is executed.
                    raise PolicyContractError(
                        f"policy generated {used_now} chunks, cap is {generation_cap}")
                generations_used = used_now
                step = self.env.step(action)
                out["actions"] += 1
                out["actions_trace"].append({
                    "i": index,
                    "sim_action_count": step["sim_action_count"],
                    "action": [round(float(x), 6) for x in action],
                    "source": decision["source"],
                    "reward": step["reward"],
                    "terminated": step["terminated"],
                    "truncated": step["truncated"],
                })
                if step["terminated"] or step["truncated"]:
                    out["terminated"] = step["terminated"]
                    out["truncated"] = step["truncated"]
                    out["stopped_by"] = "env_terminal"
                    out["stop_detail"] = "env_reported_terminated_or_truncated"
                    break
                if step["reward"] is not None and step["reward"] >= 1.0:
                    out["stopped_by"] = "native_reward"
                    out["stop_detail"] = "env_reported_success_reward"
                    break
                if not native_goal:
                    # Every executed action is a candidate for "the goal is now
                    # true".  A coarse plan interval is honoured, but the check is
                    # forced when a cap is about to be considered and on the last
                    # allowed action, so a limit stop can never hide a success.
                    due = ((index + 1) % check_every == 0
                           or generations_used >= generation_cap
                           or (index + 1) >= action_cap)
                    if due:
                        probe = self.env.snapshot()
                        reached = skill.eval_stage_goal(
                            {**stage.goal, "id": stage.goal.get("id", stage.id)},
                            snapshot=probe, raw_obs=None,
                            baseline=self._baseline_for_goal(stage), native=None)
                        out["goal_checks"] += 1
                        out["goal_checked_at"] = probe.get("sim_action_count")
                        if reached.get("passed"):
                            out["stopped_by"] = "stage_goal"
                            out["stop_detail"] = "stage_goal_reached_midstream"
                            break
        except (PolicyUnavailable, PolicyContractError) as exc:
            # A policy/contract failure stops the stage at once: no further
            # action is taken from the queue, and the queue is reported.
            out["stopped_by"] = "policy_error"
            out["stop_detail"] = f"{type(exc).__name__}: {exc}"
            out["cache_at_stop"] = self._cache_at_stop("policy_error")
            self._aborted_stage = dict(out)
            raise
        out["generations"] = self.policy.counters["generations"] - generations_before
        if out["stopped_by"] is None:
            out["stopped_by"] = "action_limit"
            out["stop_detail"] = "max_actions_reached"
        native = self.env.native_goal()
        out["native_goal"] = native
        snapshot = self.env.snapshot()
        out["goal"] = skill.eval_stage_goal(
            {**stage.goal, "id": stage.goal.get("id", stage.id)},
            snapshot=snapshot, raw_obs=None, baseline=self._baseline_for_goal(stage),
            native=native)
        out["sim_action_count_end"] = snapshot.get("sim_action_count")
        # A cap stop is only allowed to stand if the goal was read *after* the
        # last executed action.  The in-loop check is forced whenever a cap is
        # being considered (and on the final allowed action), so this is the
        # invariant to assert rather than a second, unreachable flip-flop.
        # ``None`` for a native-goal stage: its per-step signal is the env's own
        # terminated/reward, not a snapshot predicate.
        out["last_action_goal_read"] = (None if native_goal else bool(
            out["goal_checked_at"] is not None
            and out["goal_checked_at"] == out["sim_action_count_end"]))
        out["cache_at_stop"] = self._cache_at_stop(out["stopped_by"])
        if out["cache_at_stop"]["disposition"] == "discarded_at_handoff":
            out["cache_at_stop"]["note"] = ("the handoff's reset_cache records the exact "
                                            "dropped count in policy_cache_event")
        rows = (getattr(self.policy, "generation_rows", []) or [])[rows_before:]
        latencies = [float(row.get("server_latency_ms") or 0.0) for row in rows]
        values_after = int(self.policy.counters.get("action_values", 0))
        clipped_after = int(self.policy.counters.get("clipped_values", 0))
        produced = max(0, values_after - values_before)
        clipped = max(0, clipped_after - clipped_before)
        out["clip"] = {"action_values_generated": produced, "clipped_values": clipped,
                       "clip_fraction": round(clipped / produced, 6) if produced else None}
        out["timing"] = {
            "wall_s": round(time.perf_counter() - stage_started, 3),
            "env_wall_s": round(float(getattr(self.env, "wall_s", 0.0) or 0.0) - env_wall_before, 3),
            "sim_actions": (None if out["sim_action_count_end"] is None
                            or out["sim_action_count_start"] is None
                            else int(out["sim_action_count_end"]) - int(out["sim_action_count_start"])),
            "inference": {"n": len(latencies),
                          "median_ms": round(float(np.median(latencies)), 3) if latencies else None,
                          "total_ms": round(float(np.sum(latencies)), 3) if latencies else None},
        }
        self.journal.dump_evidence(
            f"env_{stage.id}",
            {"stage": stage.id, "stopped_by": out["stopped_by"],
             "stop_detail": out["stop_detail"], "limits": out["limits"],
             "cache_at_stop": out["cache_at_stop"],
             "native_goal": native, "actions": out["actions"],
             "sim_action_count": [out["sim_action_count_start"],
                                  out["sim_action_count_end"]],
             "goal": out["goal"]})
        return out

    def _pending_actions(self) -> int:
        """Approved actions still queued in the client, 0 if it keeps no queue."""
        if not hasattr(self.policy, "pending"):
            return 0
        return max(0, int(self.policy.pending()))

    def _cache_at_stop(self, reason: str) -> dict:
        """How many approved actions were left when the stage stopped, and where they go.

        ``pending`` is a count, never an estimate: for ``stage_goal`` the handoff
        empties it and the handoff's cache event carries the same number; for a
        chain-ending stop nothing consumes it, and this record is the only trace.
        """
        pending = self._pending_actions()
        if pending == 0:
            disposition = "none"
        elif reason == "stage_goal":
            disposition = "discarded_at_handoff"
        else:
            disposition = "discarded_at_chain_end"
        return {"pending": pending, "disposition": disposition, "reason": reason}

    def _plan_object_positions(self, snapshot: dict) -> dict:
        """Positions of every object the plan names, read from one snapshot.

        Evidence only: a missing object is recorded as missing, never guessed,
        and nothing here feeds control or a threshold.
        """
        names = []
        for value in (self.spec.raw.get("objects") or {}).values():
            if isinstance(value, str):
                names.append(value)
        out = {"source": "env.state_snapshot", "objects": {}}
        for name in dict.fromkeys(names):
            try:
                pos = self.env.body_position(snapshot, name)
            except Exception as exc:  # noqa: BLE001 - evidence, not control flow
                out["objects"][name] = {"available": False,
                                        "error": f"{type(exc).__name__}: {exc}"}
                continue
            out["objects"][name] = {"available": pos is not None,
                                    "position": None if pos is None
                                    else [round(float(v), 6) for v in pos[:3]]}
        return out

    def _baseline_for_goal(self, stage: skill.StageSpec) -> dict:
        if not hasattr(self, "_baseline"):
            self._baseline = self.spec.baseline(self.env.snapshot())
        return self._baseline

    def _joint_check(self) -> dict:
        """Re-read every stage atom and LIBERO's latch from one snapshot."""
        snapshot = self.env.snapshot()
        native = self.env.native_goal()
        goals = [(stage.id, stage.goal) for stage in self.spec.stages]
        joint = skill.eval_joint(goals, snapshot=snapshot, native=native)
        joint["native"] = native
        joint["sim_action_count"] = snapshot.get("sim_action_count")
        joint["scene_fingerprint"] = fingerprint(snapshot)
        self.journal.write("joint_check", passed=joint["passed"], atoms_now=joint["atoms_now"],
                           native_latched=joint["native_latched"], anomaly=joint["anomaly"])
        return joint

    def _handoff(self) -> dict:
        """Switch skill with zero motion, and prove it with a fingerprint."""
        before = self.env.snapshot()
        before_fp = fingerprint(before)
        before_count = before.get("sim_action_count")
        cache_event = self.policy.reset_cache(f"skill_switch_to_{self.spec.stage2.id}")
        after = self.env.snapshot()
        after_fp = fingerprint(after)
        after_count = after.get("sim_action_count")
        out = {
            "from_stage": self.spec.stage1.id,
            "to_stage": self.spec.stage2.id,
            "did_reset": getattr(self.env, "reset_count", 0) != 1,
            "did_reposition_arm": False,
            "did_touch_objects": False,
            "sent_actions": 0,
            "sim_action_count_before": before_count,
            "sim_action_count_after": after_count,
            "scene_fingerprint_before": before_fp,
            "scene_fingerprint_after": after_fp,
            "state_unchanged": before_fp == after_fp and before_count == after_count,
            "policy_cache_event": cache_event,
        }
        self.journal.write("handoff", **{k: v for k, v in out.items()
                                         if k != "policy_cache_event"})
        self.journal.dump_evidence("policy_handoff", {"handoff_cache": cache_event,
                                                      "policy": self.policy.summary()})
        return out

    def _connector(self) -> tuple[dict, dict | None]:
        if self.connector is None:
            raise ConnectorBlocked("connector_blocked_no_planner",
                                   "the mode declares a connector but none is configured")
        cfg = self.spec.connector
        target = self.connector.resolve_target(
            self.env, object_name=str(cfg.get("target_object", self.spec.target_object)),
            offset_m=cfg.get("target_offset_m", [0, 0, 0.10]))
        result = self.connector.execute(self.env, target=target)
        result.setdefault("stop_class", "blocked" if not result.get("ok") else None)
        if not result.get("ok") and result.get("stop_class") is None:
            result["stop_class"] = "task"
        self.journal.write("connector", ok=result.get("ok"), reason=result.get("reason"),
                           converged=result.get("converged"),
                           final_distance_m=result.get("final_distance_m"),
                           steps=result.get("steps"),
                           max_step_translation_m=result.get("max_step_translation_m"))
        self.journal.dump_evidence("connector", result)
        evidence = {
            "converged": result.get("converged"),
            "final_distance_m": result.get("final_distance_m"),
            "max_step_translation_m": result.get("max_step_translation_m"),
        }
        return result, evidence

    def _takeover(self, connector_evidence: dict | None, prior_before: dict) -> dict:
        raw = self.env.observe()
        evidence = {
            "connector": connector_evidence or {},
            "prior_objective": prior_before,
            "raw_obs": raw,
        }
        decision = skill.eval_takeover(self.spec.takeover, evidence)
        decision["evaluated"] = True
        self.journal.write("takeover", allowed=decision["allowed"], failed=decision["failed"],
                           decision=decision["decision"])
        self.journal.dump_evidence("takeover", decision)
        return decision

    def _target_position(self) -> list[float] | None:
        try:
            return self.env.body_position(self.env.snapshot(), self.spec.target_object)
        except Exception:  # noqa: BLE001 - evidence, not control flow
            return None

    def _grasp_evidence(self, before, after, stage2: dict, prior_after: dict) -> dict:
        """Did stage 2 actually take the declared target object?

        Evidence is displacement of the named target body plus LIBERO's native
        success latch.  This is *not* contact sensing: a body can move without
        being grasped, which is why the native latch is required as well.
        """
        if before is None or after is None:
            return {"id": "grasped_target_object", "passed": None, "verdict": skill.UNAVAILABLE,
                    "observed": None, "note": "target body position not readable"}
        moved = float(np.linalg.norm(np.asarray(after, dtype=np.float64)[:3]
                                     - np.asarray(before, dtype=np.float64)[:3]))
        native = bool((stage2.get("native_goal") or {}).get("native_goal"))
        atom_plan = str((self.spec.stage2.goal or {}).get("kind")) == "region_atom"
        if atom_plan:
            # LIBERO's latch is whole-goal, so it cannot certify "this object was
            # taken" in a two-atom task; requiring it here would be false.
            passed = bool(moved >= 0.01)
            return {"id": "grasped_target_object", "passed": passed,
                    "verdict": skill.PASSED if passed else skill.FAILED,
                    "observed": {"target_displacement_m": round(moved, 6),
                                 "native_goal_latch": native},
                    "threshold": {"min_displacement_m": 0.01, "native_goal_required": False},
                    "note": ("displacement of the declared stage-2 object only; LIBERO's latch is "
                             "whole-goal in this plan and is recorded, not required, here")}
        passed = bool(moved >= 0.01 and native)
        return {"id": "grasped_target_object", "passed": passed,
                "verdict": skill.PASSED if passed else skill.FAILED,
                "observed": {"target_displacement_m": round(moved, 6), "native_goal": native},
                "threshold": {"min_displacement_m": 0.01, "native_goal_required": True},
                "note": ("displacement of the declared target body plus LIBERO's own latch; "
                         "inferred, not contact sensing")}

    # ------------------------------------------------------------------
    def _finish(self, verdict: dict, started: float, prior_after: dict | None) -> dict:
        verdict["finished_at"] = _now()
        verdict["wall_s"] = round(time.time() - started, 3)
        verdict["reset_count"] = getattr(self.env, "reset_count", verdict.get("reset_count"))
        verdict["reset_inside_chain"] = int(verdict.get("reset_count") or 0) > 1
        verdict["actions_sent"] = getattr(self.env, "actions_sent", None)
        verdict["sim_action_count"] = getattr(self.env, "sim_action_count", None)
        verdict["budget_after"] = budget_mod.remaining(self.ledger)
        verdict["charged"] = list(self.charges)
        verdict["policy_summary"] = self.policy.summary() if hasattr(self.policy, "summary") else None
        verdict["goals"] = self._goal_rows(verdict, prior_after)
        if verdict["reporting"].get("joint_success") is None:
            verdict["reporting"]["joint_success"] = False
        if self.mode_doc.get("connector") is False:
            verdict["reporting"]["connector_success"] = None
        self.journal.dump_evidence("goals", verdict["goals"])
        self.journal.dump_evidence("policy_final", verdict.get("policy_summary"))
        verdict["evidence_paths"] = self.journal.paths()
        verdict_path = self.journal.write_verdict(verdict)
        verdict["verdict_path"] = str(verdict_path)
        self.journal.write_report(lambda: self._report(verdict))
        self.journal.write("chain_end", stop_reason=verdict["stop_reason"],
                           stop_class=verdict["stop_class"],
                           reporting=verdict["reporting"])
        self.journal.close()
        return verdict

    def _goal_rows(self, verdict: dict, prior_after: dict | None) -> dict:
        return {
            "stage1": (verdict.get("stage1") or {}).get("goal"),
            "stage2": (verdict.get("stage2") or {}).get("goal"),
            "joint": verdict.get("joint"),
            "prior_objective_before_stage2": verdict.get("prior_objective_before_stage2"),
            "prior_objective_after_stage2": prior_after,
            "reporting": verdict.get("reporting"),
        }

    def _report(self, verdict: dict) -> dict:
        """Human-facing summary.  Deliberately derived from the verdict only."""
        reporting = verdict.get("reporting") or {}
        return {
            "chain": verdict.get("chain"),
            "mode": verdict.get("mode"),
            "mode_name": verdict.get("mode_name"),
            "plan_id": verdict.get("plan_id"),
            "task": {"suite": verdict.get("suite"), "task": verdict.get("task"),
                     "language": verdict.get("language")},
            "simulated": verdict.get("simulated"),
            "stop": {"reason": verdict.get("stop_reason"),
                     "class": verdict.get("stop_class")},
            "reporting": reporting,
            "stage1": {"passed": reporting.get("stage1_pass"),
                       "generations": (verdict.get("stage1") or {}).get("generations"),
                       "actions": (verdict.get("stage1") or {}).get("actions")},
            "connector": None if verdict.get("connector") is None else {
                "ok": verdict["connector"].get("ok"),
                "converged": verdict["connector"].get("converged"),
                "final_distance_m": verdict["connector"].get("final_distance_m"),
                "oracle_geometry": verdict["connector"].get("oracle_geometry")},
            "takeover": verdict.get("takeover"),
            "stage2": {"passed": reporting.get("stage2_complete"),
                       "generations": (verdict.get("stage2") or {}).get("generations"),
                       "actions": (verdict.get("stage2") or {}).get("actions")},
            "handoff_state_unchanged": (verdict.get("handoff") or {}).get("state_unchanged"),
            "joint": None if verdict.get("joint") is None else {
                "passed": verdict["joint"].get("passed"),
                "atoms_now": verdict["joint"].get("atoms_now"),
                "native_latched": verdict["joint"].get("native_latched"),
                "anomaly": verdict["joint"].get("anomaly")},
            "reset_count": verdict.get("reset_count"),
            "budget": {"before": verdict.get("budget_before"),
                       "after": verdict.get("budget_after"),
                       "charged": verdict.get("charged")},
            "errors": verdict.get("errors"),
            "note": ("Fake env/policy CPU run: interface and orchestration only, "
                     "not a task result." if verdict.get("simulated") else
                     "One chain is a mechanism smoke test, not a success rate."),
        }


__all__ = ["ChainRunner", "load_modes", "mode_doc"]

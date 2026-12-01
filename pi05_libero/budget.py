"""Policy budget for the Pi0.5 + LIBERO backend — a separate ledger.

This is **not** the archived RLBench ledger (``configs/budget.json``, held at
161/163 with 30/30 expert).  That experiment is closed; this file is the only
ledger the new backend reads or writes, and it starts at
``policy_cap = 0`` because no stage has been authorised for this backend yet.

Consequences, on purpose:

* ``charge`` refuses while ``policy_authorised`` is false or the cap is reached
  — a real run cannot consume a stage by accident, and the opening commands are
  preflight by default;
* a CPU integration run (fake env / fake policy) uses ``read_only`` and never
  writes the file, so the ledger cannot move because of a test;
* nothing here reads the RLBench ledger, so a test cannot mask a change to it.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEDGER = ROOT / "configs" / "pi05_budget.json"

DEFAULT = {
    "schema": "handoff_arch_lab.pi05_budget.v1",
    "policy_used": 0,
    "policy_cap": 0,
    "policy_authorised": False,
    "expert_used": 0,
    "expert_cap": 0,
    "acceptance_pool": "unused",
    "active_batch": None,
    "batches": [],
    "rounds": [],
    "started": [],
    "completed": [],
    "note": ("Unallocated. The archived RLBench ledger configs/budget.json "
             "(161/163 policy, 30/30 expert) belongs to a different backend and is never touched."),
}


class BudgetNotAuthorised(RuntimeError):
    """A charged stage was attempted without authorisation."""


def load(path: str | Path | None = None) -> dict:
    target = Path(path) if path else LEDGER
    if not target.exists():
        return dict(DEFAULT)
    doc = json.loads(target.read_text())
    for key, value in DEFAULT.items():
        doc.setdefault(key, value)
    return doc


def save(doc: dict, path: str | Path | None = None) -> None:
    target = Path(path) if path else LEDGER
    target.parent.mkdir(parents=True, exist_ok=True)
    # Monotone usage anchor: a later load can tell that policy_used went
    # backwards even if every other field was rewritten consistently.
    doc["usage_high_water"] = max(int(doc.get("usage_high_water", 0)), int(doc["policy_used"]))
    doc["updated"] = datetime.now(timezone.utc).isoformat()
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n")
    os.replace(tmp, target)


def remaining(doc: dict) -> dict:
    batch = active_batch(doc)
    return {
        "policy_used": int(doc["policy_used"]),
        "policy_cap": int(doc["policy_cap"]),
        "policy_remaining": int(doc["policy_cap"]) - int(doc["policy_used"]),
        "authorised": bool(doc.get("policy_authorised")),
        "expert_used": int(doc["expert_used"]),
        "expert_cap": int(doc["expert_cap"]),
        "active_batch": None if batch is None else batch.get("batch_id"),
        "batch_remaining": None if batch is None or batch.get("authorised_cap") is None
        else int(batch["authorised_cap"]) - int(doc["policy_used"]),
    }


# ----------------------------------------------------------------------
# batch protocol v2
#
# ``policy_used``/``policy_cap`` are CUMULATIVE across the whole ledger; a
# batch is a fixed window on top of them.  ``used <= cap <= used + declared``
# is not a proof of anything, because both numbers move together.  A v2 batch
# therefore freezes four immutable facts when it opens:
#
#     batch_id          append-only; a used id can never be reused
#     start_used        the cumulative usage at the moment of authorisation
#     authorised_units  how many stage charges this batch grants
#     authorised_cap    start_used + authorised_units, fixed at open time
#
# Every later check is against those frozen numbers, so a restart cannot grant
# new credit (it re-reads the same start_used and cap) and usage can only move
# forward (``policy_used`` is monotone and ``usage_high_water`` records it).
# ----------------------------------------------------------------------
BATCH_PROTOCOL = "handoff_arch_lab.pi05_batch.v2"


def active_batch(doc: dict) -> dict | None:
    """The one open batch named by ``active_batch``, or None."""
    name = doc.get("active_batch")
    if not name:
        return None
    for batch in doc.get("batches", []):
        if batch.get("batch_id") == name:
            return batch
    return None


def open_batch(doc: dict, *, batch_id: str, units: int, authorised_by: str,
               scope: str, **extra) -> dict:
    """Return a *new* ledger with one v2 batch open.  Pure: never writes.

    Refuses a second open batch and a reused ``batch_id``, so authorisation is
    append-only by construction rather than by convention.
    """
    if doc.get("active_batch"):
        raise BudgetNotAuthorised(
            f"batch {doc['active_batch']!r} is still open; close it before opening another")
    if any(batch.get("batch_id") == str(batch_id) for batch in doc.get("batches", [])):
        raise BudgetNotAuthorised(f"batch_id {batch_id!r} was already used; ids are append-only")
    units = int(units)
    if units < 1:
        raise BudgetNotAuthorised("a batch must authorise at least one unit")
    out = json.loads(json.dumps(doc))
    start = int(out["policy_used"])
    cap = start + units
    batch = {
        "batch_id": str(batch_id),
        "protocol": BATCH_PROTOCOL,
        "authorised_at": datetime.now(timezone.utc).isoformat(),
        "authorised_by": str(authorised_by),
        "scope": str(scope),
        "start_used": start,
        "authorised_units": units,
        "authorised_cap": cap,
        "max_policy_stages": units,
        "max_expert_stages": 0,
        "policy_stages_started": 0,
        "expert_stages_started": 0,
        "charged_stage_ids": [],
        "status": "open",
    }
    batch.update(extra)
    out.setdefault("batches", []).append(batch)
    out["active_batch"] = batch["batch_id"]
    out["policy_authorised"] = True
    out["policy_cap"] = cap
    out.setdefault("history", []).append({
        "at": batch["authorised_at"], "event": "batch_authorised",
        "batch_id": batch["batch_id"], "start_used": start,
        "authorised_units": units, "authorised_cap": cap,
        "why": str(scope)})
    return out


def close_batch(doc: dict, *, batch_id: str, status: str, reason: str) -> dict:
    """Return a *new* ledger with the open batch closed.  Pure: never writes.

    Closing never refunds: ``policy_used`` and ``policy_cap`` are left as they
    are, and unused units are simply not carried into any later batch.
    """
    out = json.loads(json.dumps(doc))
    for batch in out.get("batches", []):
        if batch.get("batch_id") == batch_id:
            if batch.get("status") != "open":
                raise BudgetNotAuthorised(f"batch {batch_id!r} is already {batch.get('status')!r}")
            batch["status"] = str(status)
            batch["closed_at"] = datetime.now(timezone.utc).isoformat()
            batch["closed_reason"] = str(reason)
            batch["policy_used_at_close"] = int(out["policy_used"])
            break
    else:
        raise BudgetNotAuthorised(f"unknown batch_id {batch_id!r}")
    if out.get("active_batch") == batch_id:
        out["active_batch"] = None
    out["policy_authorised"] = False
    return out


def validate(doc: dict) -> dict:
    """Structural audit of the ledger.  Returns problems, never raises, never writes.

    It proves internal consistency (caps, batch windows, append-only usage) and
    names what it cannot prove: a rewritten ledger that is internally
    consistent is only detectable from outside, by comparing the sha256 of the
    file with the digest recorded when the round closed.
    """
    problems: list[dict] = []
    notes: list[str] = []

    def bad(code: str, detail) -> None:
        problems.append({"code": code, "detail": detail})

    try:
        used, cap = int(doc["policy_used"]), int(doc["policy_cap"])
        expert_used, expert_cap = int(doc["expert_used"]), int(doc["expert_cap"])
    except (KeyError, TypeError, ValueError) as exc:
        bad("ledger_unreadable", f"{type(exc).__name__}: {exc}")
        return {"ok": False, "problems": problems, "notes": notes}

    if used < 0:
        bad("policy_used_negative", used)
    if not (0 <= used <= cap):
        bad("policy_used_exceeds_cap", {"used": used, "cap": cap})
    if not (0 <= expert_used <= expert_cap):
        bad("expert_used_exceeds_cap", {"used": expert_used, "cap": expert_cap})

    started = list(doc.get("started") or [])
    if len(started) != used:
        bad("started_log_disagrees_with_used", {"started": len(started), "used": used})
    ids = [row.get("id") for row in started]
    if len(ids) != len(set(ids)):
        bad("duplicate_charge_id", [i for i in ids if ids.count(i) > 1])

    high_water = doc.get("usage_high_water")
    if high_water is None:
        notes.append("usage_high_water absent (legacy ledger): a rewind cannot be detected locally")
    elif used < int(high_water):
        bad("usage_went_backwards", {"used": used, "usage_high_water": int(high_water)})

    batches = list(doc.get("batches") or [])
    names = [batch.get("batch_id") for batch in batches]
    if len(names) != len(set(names)):
        bad("duplicate_batch_id", [n for n in names if names.count(n) > 1])
    for batch in batches:
        if batch.get("protocol") != BATCH_PROTOCOL:
            notes.append(f"batch {batch.get('batch_id')!r} predates the v2 protocol; "
                         "its cap is not reconstructible from a frozen window")
            continue
        start = int(batch.get("start_used", -1))
        units = int(batch.get("authorised_units", 0))
        auth_cap = int(batch.get("authorised_cap", -1))
        if start < 0 or units < 1 or auth_cap != start + units:
            bad("batch_window_inconsistent",
                {"batch_id": batch.get("batch_id"), "start_used": start,
                 "authorised_units": units, "authorised_cap": auth_cap})
        charged = batch.get("charged_stage_ids")
        if isinstance(charged, list) and int(batch.get("policy_stages_started", len(charged))) != len(charged):
            bad("batch_charge_count_disagrees",
                {"batch_id": batch.get("batch_id"),
                 "charged": len(charged),
                 "policy_stages_started": batch.get("policy_stages_started")})
        if used < start:
            bad("usage_below_batch_start", {"used": used, "batch_id": batch.get("batch_id"),
                                            "start_used": start})
        # A closed batch is judged by what it had consumed *when it closed*
        # (``policy_used_at_close``), never by today's global counter: a later
        # top-up raises ``policy_used`` and would otherwise make every earlier
        # batch look over-spent.  An open batch is judged by the live counter.
        if batch.get("status") == "open":
            observed_used = used
        else:
            observed_used = int(batch.get("policy_used_at_close", used))
        if observed_used > auth_cap:
            bad("usage_beyond_batch_cap", {"used": observed_used,
                                           "batch_id": batch.get("batch_id"),
                                           "authorised_cap": auth_cap,
                                           "scope": "at_close" if batch.get("status") != "open"
                                                    else "live"})

    if doc.get("policy_authorised"):
        batch = active_batch(doc)
        if batch is None:
            bad("authorised_without_open_batch", doc.get("active_batch"))
        else:
            if batch.get("protocol") != BATCH_PROTOCOL:
                bad("authorised_on_legacy_batch", batch.get("batch_id"))
            elif int(doc["policy_cap"]) != int(batch["authorised_cap"]):
                bad("cap_differs_from_authorised_cap",
                    {"policy_cap": int(doc["policy_cap"]),
                     "authorised_cap": int(batch["authorised_cap"])})
    else:
        if doc.get("active_batch"):
            bad("active_batch_while_not_authorised", doc.get("active_batch"))
        open_names = [b.get("batch_id") for b in batches if b.get("status") == "open"]
        if open_names:
            bad("open_batch_while_not_authorised", open_names)

    return {"ok": not problems, "problems": problems, "notes": notes}



def can_charge(doc: dict, stage_id: str) -> tuple[bool, str]:
    if any(item.get("id") == stage_id for item in doc.get("started", [])):
        return False, f"already charged: {stage_id}"
    if not doc.get("policy_authorised"):
        return False, "policy budget not authorised for the pi05 backend"
    if int(doc["policy_used"]) >= int(doc["policy_cap"]):
        return False, "policy cap reached"
    batch = active_batch(doc)
    if batch is not None and batch.get("protocol") == BATCH_PROTOCOL:
        # The batch window is the authority, not the cumulative cap: a cap that
        # was edited upward still cannot buy units this batch never granted.
        if int(doc["policy_used"]) >= int(batch["authorised_cap"]):
            return False, (f"batch {batch['batch_id']} authorised_cap "
                           f"{batch['authorised_cap']} reached")
        if int(doc["policy_used"]) < int(batch["start_used"]):
            return False, (f"usage {doc['policy_used']} is below batch "
                           f"{batch['batch_id']} start {batch['start_used']}")
    return True, "ok"


def charge(doc: dict, stage_id: str, *, mode: str, chain: str, stage: str,
           write: bool = True, path: str | Path | None = None) -> dict:
    ok, why = can_charge(doc, stage_id)
    if not ok:
        raise BudgetNotAuthorised(why)
    row = {"id": stage_id, "mode": mode, "chain": chain, "stage": stage,
           "charged_at": datetime.now(timezone.utc).isoformat()}
    doc["policy_used"] = int(doc["policy_used"]) + 1
    doc["started"].append(row)
    batch = active_batch(doc)
    if batch is not None and batch.get("protocol") == BATCH_PROTOCOL:
        charged = batch.setdefault("charged_stage_ids", [])
        charged.append(stage_id)
        batch["policy_stages_started"] = len(charged)
    doc["usage_high_water"] = max(int(doc.get("usage_high_water", 0)), int(doc["policy_used"]))
    if write:
        save(doc, path)
    return row


def complete(doc: dict, stage_id: str, result: str, *, write: bool = True,
             path: str | Path | None = None) -> None:
    doc.setdefault("completed", []).append({
        "id": stage_id, "result": result,
        "at": datetime.now(timezone.utc).isoformat()})
    if write:
        save(doc, path)


__all__ = ["BATCH_PROTOCOL", "BudgetNotAuthorised", "DEFAULT", "LEDGER", "active_batch",
           "can_charge", "charge", "close_batch", "complete", "load", "open_batch",
           "remaining", "save", "validate"]

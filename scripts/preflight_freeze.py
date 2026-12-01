#!/usr/bin/env python3
"""Import and config check for the frozen r186 tree. No robot motion."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

EXPECTED_PLAN = "r186_6to1to7_retreat_v1"
MODEL_SHA = "0f8c489e37b01c72251c45f2e73595894f3933fc6297f4f1cf95fc8737db4c74"
NORM_SHA = "b3a44bb2810436fb62917decaea58bd4d9110255df527dea21e8fd40c960bd84"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    from lilo_bapl.chain import load_plan
    from lilo_bapl.gripper_hold import in_nominal_band
    from lilo_bapl.hybrid_carry import leveled_bowl_rotation
    import numpy as np

    plan = load_plan(ROOT / "configs/r186_plan_6to1to7_retreat.json")
    problems = []
    if plan.get("plan_id") != EXPECTED_PLAN:
        problems.append(f"plan_id {plan.get('plan_id')}")
    if not in_nominal_band(0.014155):
        problems.append("nominal band rejected the r185 convergence sample")
    yaw = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    if abs(float(leveled_bowl_rotation(yaw)[2, 2]) - 1.0) > 1e-9:
        problems.append("leveling did not keep the bowl upright")
    model_dir = os.environ.get("SUCCESS1_MODEL_DIR", "")
    model_report = {"checked": False}
    if model_dir:
        root = Path(model_dir)
        weights = root / "model.safetensors"
        stats = root / "assets" / "physical-intelligence" / "libero" / "norm_stats.json"
        if not weights.is_file() or not stats.is_file():
            problems.append(f"model files missing under {root}")
        else:
            got_w, got_s = sha256(weights), sha256(stats)
            model_report = {"checked": True, "weights_ok": got_w == MODEL_SHA,
                            "norm_ok": got_s == NORM_SHA}
            if got_w != MODEL_SHA or got_s != NORM_SHA:
                problems.append("model hash mismatch")
    report = {
        "level": "preflight_only",
        "not": "one_command_reproduction_on_a_new_machine",
        "plan_id": plan.get("plan_id"),
        "model": model_report,
        "problems": problems,
    }
    print(json.dumps(report, indent=1))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())

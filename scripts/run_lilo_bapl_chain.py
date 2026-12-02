#!/usr/bin/env python3
"""Run one LiLo/BAPL chain (B or C) on the frozen pi0.5-LIBERO backend.

Defaults: **nothing happens** without ``--execute`` — the script builds the
components, runs the preflight and prints it.  A real chain additionally needs

* an authorised pi05 batch with at least as many stages left as the chain has;
* a reachable generation server (``--policy-url``);
* no simulated component anywhere (``--simulate`` is explicit and never writes
  the ledger).

The environment is built **in this process** (``lilo_bapl.env_inproc``) because
the planner and the OSC bridge need the MuJoCo model; the policy stays on its own
server and is only ever reached over HTTP, exactly as in the frozen rounds.

Examples
--------
    # preflight only (no reset, no inference, no charge)
    python scripts/run_lilo_bapl_chain.py --profile B --run-id B_6to1 \
        --stages cheese_to_bowl,bowl_to_stove

    # the real group-1 chain
    python scripts/run_lilo_bapl_chain.py --profile B --run-id B_6to1 \
        --stages cheese_to_bowl,bowl_to_stove --execute \
        --policy-url http://127.0.0.1:14562
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lilo_bapl.chain import Chain, load_plan                    # noqa: E402
from lilo_bapl.env_inproc import InProcessLiberoEnv            # noqa: E402
from pi05_libero import budget as budget_mod                   # noqa: E402
from pi05_libero.journal import ChainJournal                   # noqa: E402
from pi05_libero.policy_client import Pi05PolicyClient         # noqa: E402

RUNS = ROOT / "runs_lilo" / "chains"


def _attach_video(env, folder: Path, *, run_id: str = ""):
    """Record the agent view after each real step.  Rendering does not step."""
    import os
    import time
    import imageio
    import numpy as np
    frames = []
    original = env.step
    live = os.environ.get("SUCCESS1_LIVE_DIR")
    live_dir = Path(live) if live else None
    if live_dir is not None:
        live_dir.mkdir(parents=True, exist_ok=True)

    def step(action):
        result = original(action)
        count = int(env.sim_action_count)
        obs = env.observe(flip_images=True)
        if int(env.sim_action_count) != count:
            raise RuntimeError("video observe changed sim_action_count")
        image = np.asarray(obs["agentview_image"])
        frames.append(image)
        if live_dir is not None:
            ctx = getattr(env, "step_context", None) or {}
            imageio.imwrite(live_dir / "agent.jpg", image)
            wrist = obs.get("robot0_eye_in_hand_image")
            if wrist is not None:
                imageio.imwrite(live_dir / "wrist.jpg", np.asarray(wrist))
            meta = {
                "run_id": run_id,
                "seq": count,
                "stage": ctx.get("stage"),
                "phase": ctx.get("phase"),
                "owner": ctx.get("controller_owner"),
                "t": time.time(),
            }
            (live_dir / "frame.json").write_text(json.dumps(meta))
        return result

    env.step = step

    def save():
        folder.mkdir(parents=True, exist_ok=True)
        if not frames:
            return None
        path = folder / "chain.mp4"
        imageio.mimwrite(path, frames, fps=20)
        return str(path)

    return save


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", required=True, choices=["B", "C"])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--stages", default="cheese_to_bowl,bowl_to_stove",
                        help="comma separated stage ids from the plan")
    parser.add_argument("--plan", default="")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--simulate", action="store_true",
                        help="declared simulation; never writes the ledger")
    parser.add_argument("--policy-url", default="http://127.0.0.1:14562")
    parser.add_argument("--local-policy-url", default="",
                        help="optional second endpoint used only on --local-policy-stages")
    parser.add_argument("--local-policy-stages", default="",
                        help="comma-separated stage ids that must use the local policy")
    parser.add_argument("--ledger", default="",
                        help="optional independent ledger path (does not touch pi05_budget.json)")
    parser.add_argument("--transport", default="gen_server",
                        choices=["gen_server", "inference_service"])
    parser.add_argument("--policy-seed", type=int, default=None)
    parser.add_argument("--execute-horizon", type=int, default=5)
    parser.add_argument("--env-suite", default="")
    parser.add_argument("--env-task", type=int, default=0)
    parser.add_argument("--init-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--runs-root", default=str(RUNS))
    return parser.parse_args()


_OFFICIAL_CKPT = "/home/host/flashrt-store/models/pi05-libero-pytorch"


def _flashrt_contract(health: dict) -> dict:
    """The execution contract this diagnostic is allowed to call.

    A mismatch stops the process before ``chain.run()`` (and therefore before
    the single reset). The function does not edit the server or start another.
    """
    detail = dict(health.get("detail") or {})
    norm = dict(detail.get("norm_stats") or {})
    problems = []
    if health.get("mode") != "flashrt":
        problems.append(f"mode={health.get('mode')!r}")
    model_class = str(detail.get("model_class") or "")
    implementation = str(detail.get("implementation") or "")
    if model_class != "Pi05TorchFrontendRtx" and "Pi05TorchFrontendRtx" not in implementation:
        problems.append(f"class={model_class or implementation!r}")
    if model_class.endswith("FP16") or model_class.endswith("FP8"):
        problems.append(f"unexpected class {model_class}")
    if detail.get("precision") != "bf16":
        problems.append(f"precision={detail.get('precision')!r}")
    if int(detail.get("num_steps") or 0) != 10:
        problems.append(f"num_steps={detail.get('num_steps')!r}")
    if health.get("checkpoint") != _OFFICIAL_CKPT:
        problems.append(f"checkpoint={health.get('checkpoint')!r}")
    if not norm.get("loaded"):
        problems.append("norm_stats dict was not exposed by the loaded frontend")
    if norm.get("prefix_matches_official_8_7") is not True:
        problems.append("loaded norm_stats 8/7 prefix does not match the official conversion file")
    official = [row for row in (norm.get("candidate_files_present") or [])
                if row.get("official_conversion_file") and row.get("sha256")]
    if not official:
        problems.append("official norm_stats file sha256 was not reported")
    return {
        "ok": not problems,
        "problems": problems,
        "mode": health.get("mode"),
        "checkpoint": health.get("checkpoint"),
        "model_class": model_class or None,
        "implementation": implementation or None,
        "precision": detail.get("precision"),
        "num_steps": detail.get("num_steps"),
        "version": detail.get("version"),
        "flash_rt_file": detail.get("flash_rt_file"),
        "norm_stats": norm,
        "client_renormalisation": "none; observe.action7 clips to [-1, 1] only",
        "historical_episode_norm_hash": "not in the archived episode; byte identity is not claimed",
    }


def main() -> int:
    args = parse_args()
    plan = load_plan(args.plan or None)
    stage_ids = [s.strip() for s in args.stages.split(",") if s.strip()]
    suite = args.env_suite or plan["suite"]
    task = args.env_task or int(plan["env_bddl_task"])
    journal = ChainJournal(args.run_id, root=Path(args.runs_root))
    env = policy = None
    video_save = None
    try:
        # The initial state is built from the *plan's* declaration, not from the
        # CLI defaults: the plan freezes init_index, the reset seed, the settle
        # count and the static fixture layout, and the frozen digest was taken
        # with exactly those.  Using a different settle count changes robot qvel
        # (measured: 15 vs 10 settle steps moved joint1 by 4.7 mrad) and the
        # digest check then -- correctly -- refuses to run.
        init_decl = dict(plan.get("init_state") or {})
        missing = [k for k in ("init_index", "seed", "settle_steps")
                   if k not in init_decl]
        if missing:
            raise SystemExit(f"plan declares no init_state.{missing}; refusing to guess")
        env = InProcessLiberoEnv(
            suite=suite, task_id=task,
            init_index=int(init_decl["init_index"]),
            seed=int(init_decl["seed"]),
            settle_steps=int(init_decl["settle_steps"]),
            frozen_fixture_layout=init_decl.get("frozen_fixture_layout"))
        video_save = None
        if plan.get("record_video"):
            video_dir = Path(plan["record_video"])
            # The plan's folder is baked in at authoring time and, when it is
            # relative, it used to resolve against the *code* directory -- so
            # every r189b..r193 recording landed in publish/success1/runs_lilo
            # while the chain itself wrote to --runs-root.  Anchor a relative
            # path on the runs root instead.
            if not video_dir.is_absolute():
                runs_root = getattr(args, "runs_root", "") or ""
                if runs_root:
                    anchored = Path(runs_root).resolve() / video_dir.name
                    journal.write("video_dir_rebound", declared=str(video_dir),
                                  used=str(anchored), why="relative_to_runs_root",
                                  cwd=os.getcwd())
                    video_dir = anchored
            # r193/init2b reused init2's plan, and its recording was written into
            # the *other* run's folder, which breaks "one run, one directory".
            # Run ids here already carry the C_6to1to7_ prefix; prefixing again
            # created chains/C_6to1to7_C_6to1to7_r193_init2c for init2c.
            if args.run_id and args.run_id not in video_dir.name:
                folder_name = (str(args.run_id) if str(args.run_id).startswith("C_6to1to7_")
                               else f"C_6to1to7_{args.run_id}")
                rebound = video_dir.with_name(folder_name)
                journal.write("video_dir_rebound", declared=str(video_dir),
                              used=str(rebound), run_id=args.run_id)
                video_dir = rebound
            if (video_dir / "chain.mp4").exists():
                raise SystemExit(f"refusing to overwrite {video_dir / 'chain.mp4'}; "
                                 f"run id {args.run_id} already has a recording")
            video_save = _attach_video(env, video_dir, run_id=args.run_id)
        policy = Pi05PolicyClient(transport=args.transport, base_url=args.policy_url,
                                  execute_horizon=args.execute_horizon,
                                  policy_seed=args.policy_seed,
                                  own_token=(args.transport == "inference_service"),
                                  token_reason=f"handoff_arch_lab {args.run_id}")
        stage_policies = {}
        local_policy = None
        local_stages = [s.strip() for s in (args.local_policy_stages or "").split(",")
                        if s.strip()]
        if args.local_policy_url:
            local_policy = Pi05PolicyClient(
                transport=args.transport, base_url=args.local_policy_url,
                execute_horizon=args.execute_horizon,
                policy_seed=args.policy_seed,
                own_token=(args.transport == "inference_service"),
                token_reason=f"handoff_arch_lab {args.run_id} local")
            for sid in local_stages:
                stage_policies[sid] = local_policy
        ledger_path = Path(args.ledger) if args.ledger else None
        ledger = budget_mod.load(ledger_path) if ledger_path else budget_mod.load()
        chain = Chain(env=env, policy=policy, plan=plan, journal=journal,
                      profile=args.profile, ledger=ledger,
                      ledger_write=not args.simulate, ledger_path=ledger_path,
                      policy_seed=args.policy_seed,
                      simulated=args.simulate, stage_ids=stage_ids,
                      stage_policies=stage_policies or None)
        preflight = chain.preflight()
        if not args.execute:
            print(json.dumps({
                "executed": False,
                "why": "no --execute; nothing was reset, inferred or charged",
                "preflight": preflight,
                "stages": [s["id"] for s in chain.plan["stages"]],
                "budget": budget_mod.remaining(chain.ledger) if not args.simulate else None,
            }, indent=1))
            return 0 if preflight["ok"] else 2
        health = policy.health() if not args.simulate else {"status": "simulated"}
        journal.write("policy_health", health=health)
        local_health = None
        if local_policy is not None and not args.simulate:
            local_health = local_policy.health()
            journal.write("local_policy_health", health=local_health,
                          stages=local_stages)
        if not args.simulate:
            if not health.get("reachable"):
                print(json.dumps({"executed": False,
                                  "stop_reason": "policy_unreachable",
                                  "health": health}, indent=1))
                return 3
            if local_policy is not None and not local_health.get("reachable"):
                print(json.dumps({"executed": False,
                                  "stop_reason": "local_policy_unreachable",
                                  "health": local_health}, indent=1))
                return 3
            if plan.get("policy_contract") == "flashrt_official_8_7":
                contract = _flashrt_contract(health)
                journal.write("flashrt_contract", **contract)
                if not contract["ok"]:
                    print(json.dumps({
                        "executed": False,
                        "stop_reason": "flashrt_contract_mismatch",
                        "contract": contract,
                        "health_mode": health.get("mode"),
                        "checkpoint": health.get("checkpoint"),
                        "note": "stopped before reset; this process will not repair the contract or start again",
                    }, indent=1, default=str))
                    return 4
            policy.start()
            journal.write("policy_start", identity=policy.identity)
            if local_policy is not None:
                local_policy.start()
                journal.write("local_policy_start", identity=local_policy.identity,
                              stages=local_stages,
                              checkpoint=(local_health or {}).get("checkpoint"),
                              backend=(local_health or {}).get("mode"))
        verdict = chain.run()
        print(json.dumps({
            "executed": True,
            "simulated": verdict["simulated"],
            "stop_reason": verdict["stop_reason"],
            "stop_class": verdict["stop_class"],
            "reporting": verdict["reporting"],
            "stages": [{"id": s["id"], "passed": s["goal"]["passed"],
                        "stopped_by": s["stopped_by"],
                        "connector_steps": s["connector_steps"],
                        "policy_actions": s["policy_actions"],
                        "generations": s["generations"]} for s in verdict["stages"]],
            "total_physical_steps": verdict["total_physical_steps"],
            "physical_steps": verdict.get("physical_steps"),
            "handoff_waits": [
                {key: row.get(key) for key in (
                    "before_stage", "passed", "steps", "stop_reason", "met_at_step",
                    "queue_dropped")}
                for row in (verdict.get("handoff_waits") or [])
            ],
            "verdict_path": verdict.get("verdict_path"),
            "budget": {"before": verdict.get("budget_before"),
                       "after": verdict.get("budget_after")},
        }, indent=1))
        reporting = verdict["reporting"]
        if reporting.get("composite_protocol"):
            succeeded = reporting.get("complete_observation") is True
        else:
            succeeded = bool(reporting.get("joint_success"))
        return 0 if succeeded else 1
    finally:
        if video_save is not None:
            try:
                saved = video_save()
                journal.write("chain_video", path=saved)
            except Exception as exc:  # noqa: BLE001
                journal.write("chain_video_error", error=str(exc))
        close = getattr(env, "close", None)
        if callable(close):
            try:
                journal.write("env_close", **close())
            except Exception as exc:  # noqa: BLE001
                journal.write("env_close_error", error=str(exc))


if __name__ == "__main__":
    raise SystemExit(main())

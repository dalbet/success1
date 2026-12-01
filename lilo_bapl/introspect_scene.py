"""Dump the in-process scene model for libero_goal tasks 6/1/7 (zero policy budget).

Reads only: builds the env, resets once, applies the same initial state the
deployment would, and writes the MuJoCo structure (bodies, geoms, sites,
joints, object poses) to ``runs_lilo/scene_model``.  No policy query, no
stage charge, no task claim.

Usage:
    PYTHONPATH=envdeps/b5 LIBERO_CONFIG_PATH=envdeps/b5/config \
    MUJOCO_EGL_DEVICE_ID=0 PYOPENGL_PLATFORM=egl \
    /home/host/page-dmh/openwam_harness/envs/rpent/bin/python \
        lilo_bapl/introspect_scene.py --suite libero_goal --task 6 --init-index 0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lilo_bapl.env_inproc import InProcessLiberoEnv  # noqa: E402


def geom_rows(env) -> list[dict]:
    model, data = env.model, env.data
    rows = []
    for geom_id in range(int(model.ngeom)):
        name = model.geom_id2name(geom_id)
        body_id = int(model.geom_bodyid[geom_id])
        body = model.body_id2name(body_id)
        pos = np.asarray(model.geom_pos[geom_id], dtype=np.float64).reshape(-1)
        size = np.asarray(model.geom_size[geom_id], dtype=np.float64).reshape(-1)
        rows.append({
            "id": geom_id,
            "name": name or "",
            "body": body or "",
            "body_id": body_id,
            "type": int(model.geom_type[geom_id]),
            "pos": [round(float(v), 6) for v in pos],
            "size": [round(float(v), 6) for v in size],
            "contype": int(model.geom_contype[geom_id]),
            "conaffinity": int(model.geom_conaffinity[geom_id]),
            "world_pos": [round(float(v), 6) for v in np.asarray(data.geom_xpos[geom_id]).reshape(-1)],
        })
    return rows


def joint_rows(env) -> list[dict]:
    model, data = env.model, env.data
    addrs = np.asarray(model.jnt_qposadr)
    rows = []
    for index in range(int(model.njnt)):
        rows.append({
            "id": index,
            "name": model.joint_id2name(index) or "",
            "type": int(model.jnt_type[index]),
            "qposadr": int(addrs[index]),
            "qpos": round(float(data.qpos[int(addrs[index])]), 6),
            "range": [round(float(v), 6) for v in np.asarray(model.jnt_range[index]).reshape(-1)],
        })
    return rows


def site_rows(env) -> list[dict]:
    model, data = env.model, env.data
    rows = []
    for site_id in range(int(model.nsite)):
        rows.append({
            "id": site_id,
            "name": model.site_id2name(site_id) or "",
            "body": model.body_id2name(int(model.site_bodyid[site_id])) or "",
            "pos": [round(float(v), 6) for v in np.asarray(data.site_xpos[site_id]).reshape(-1)],
            "size": [round(float(v), 6) for v in np.asarray(model.site_size[site_id]).reshape(-1)],
            "mat": [round(float(v), 6) for v in np.asarray(data.site_xmat[site_id]).reshape(-1)],
        })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="libero_goal")
    parser.add_argument("--task", type=int, default=6)
    parser.add_argument("--init-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(ROOT / "runs_lilo" / "scene_model"))
    args = parser.parse_args()

    env = InProcessLiberoEnv(suite=args.suite, task_id=args.task,
                             init_index=args.init_index, seed=args.seed)
    env.reset()
    payload = {
        "suite": args.suite,
        "task": args.task,
        "init_index": args.init_index,
        "seed": args.seed,
        "language": env.language,
        "bddl": env.bddl_path,
        "settle_steps": env.settle_steps,
        "settle_actions_applied": env.settle_actions_applied,
        "sim_action_count": env.sim_action_count,
        "scene": env.scene_identity(),
        "robot_state": env.robot_state(),
        "sites": site_rows(env),
        "joints": joint_rows(env),
        "geoms": geom_rows(env),
        "nbody": int(env.model.nbody),
        "ngeom": int(env.model.ngeom),
        "nsite": int(env.model.nsite),
        "nq": int(env.model.nq),
        "nv": int(env.model.nv),
        "bodies": [env.model.body_id2name(i) or "" for i in range(int(env.model.nbody))],
    }
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{args.suite}_task{args.task}_init{args.init_index}.json"
    path.write_text(json.dumps(payload, indent=1))
    print(f"[ok] {path}")
    print(f"[ok] geoms={payload['ngeom']} sites={payload['nsite']} joints={len(payload['joints'])}")
    print(f"[ok] scene digest {payload['scene']['digest']}")
    named = [g for g in payload["geoms"] if g["name"]]
    print("[ok] first named geoms:", [f"{g['body']}:{g['name']}" for g in named[:8]])
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

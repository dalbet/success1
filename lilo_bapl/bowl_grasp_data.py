"""Bowl-grasp local-skill dataset helpers.

Splits are by independent original trajectories, never by shuffling adjacent
frames of one demo into both train and val.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

SKILL_PROMPT = "grasp the bowl and hold it"
OFFICIAL_CKPT = "/home/host/flashrt-store/models/pi05-libero-pytorch"
OFFICIAL_NORM = (
    Path(OFFICIAL_CKPT) / "assets" / "physical-intelligence" / "libero" / "norm_stats.json"
)
OFFICIAL_NORM_SHA256 = "b3a44bb2810436fb62917decaea58bd4d9110255df527dea21e8fd40c960bd84"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def split_by_trajectory(records: list[dict], *, min_train: int = 8,
                        min_val: int = 2) -> dict:
    """Assign whole original trajectories to train or val.

    Cheese-in-bowl trajectories must appear in both splits when enough exist.
    Adjacent frames of one trajectory never cross the split.
    """
    by_id = {int(row["attempt_id"]): row for row in records}
    ids = sorted(by_id)
    cheese_ids = [i for i in ids if by_id[i].get("bowl_contents") == "cheese"]
    empty_ids = [i for i in ids if by_id[i].get("bowl_contents") != "cheese"]
    val: list[int] = []
    train: list[int] = []
    if cheese_ids:
        val.append(cheese_ids[-1])
        train.extend(cheese_ids[:-1])
    if empty_ids:
        if len(val) < min_val:
            val.append(empty_ids[-1])
            train.extend(empty_ids[:-1])
        else:
            train.extend(empty_ids)
    leftover = [i for i in ids if i not in train and i not in val]
    train.extend(leftover)
    train = sorted(set(train))
    val = sorted(set(val))
    overlap = set(train) & set(val)
    if overlap:
        raise ValueError(f"train/val trajectory leak: {sorted(overlap)}")
    cheese_train = [i for i in train if by_id[i].get("bowl_contents") == "cheese"]
    cheese_val = [i for i in val if by_id[i].get("bowl_contents") == "cheese"]
    ok = (len(train) >= min_train and len(val) >= min_val
          and bool(cheese_train) and bool(cheese_val) and not overlap)
    return {
        "ok": ok,
        "train_ids": train,
        "val_ids": val,
        "n_train": len(train),
        "n_val": len(val),
        "cheese_train_ids": cheese_train,
        "cheese_val_ids": cheese_val,
        "min_train": min_train,
        "min_val": min_val,
        "leak_ids": sorted(overlap),
        "reason": None if ok else _split_gap(len(train), len(val),
                                             cheese_train, cheese_val,
                                             min_train, min_val),
    }


def _split_gap(n_train, n_val, cheese_train, cheese_val, min_train, min_val) -> str:
    if n_train < min_train or n_val < min_val:
        return (f"feasibility floor not met: train={n_train}/{min_train} "
                f"val={n_val}/{min_val}")
    if not cheese_train or not cheese_val:
        return "cheese-in-bowl missing from train or val"
    return "split rejected"


def action_chunks(actions: np.ndarray, horizon: int = 10) -> np.ndarray:
    """Pad each t with the next ``horizon`` 7-D actions; last action is held."""
    arr = np.asarray(actions, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 7:
        raise ValueError(f"actions must be Tx7, got {arr.shape}")
    n = arr.shape[0]
    out = np.zeros((n, horizon, 7), dtype=np.float32)
    for t in range(n):
        take = arr[t:t + horizon]
        out[t, :take.shape[0]] = take
        if take.shape[0] < horizon:
            out[t, take.shape[0]:] = take[-1]
    return out


def frames_from_npz(path: Path) -> dict[str, Any]:
    data = np.load(path, allow_pickle=False)
    return {key: data[key] for key in data.files}

"""Pi0.5 observation/action contract for LIBERO — a faithful re-declaration.

Every constant here is copied from the deployment that produced the archived
Pi0.5 runs (``embodied_engine/adapters/pi05_contract.py`` and
``common/policy_seed.py``) rather than guessed, because the model was trained
against exactly these conventions:

    proprio   LIBERO 8-D  [eef_pos(3), axis_angle(3), gripper_qpos(2)]
    images    agentview + eye-in-hand, rotated 180 degrees, resized to 224x224
    action    LIBERO 7-D OSC [dx, dy, dz, dax, day, daz, grip], clipped to
              [-1, 1]; +1 closes.  The model already emits this space, so the
              action is never re-scaled, re-rotated or projected.

No image is cropped, no object is masked, no normalisation is changed and no
action dimension is dropped.  ``validate`` raises instead of repairing a
mismatch, so a silent contract drift cannot turn into a task result.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

IMAGE_SIZE = 224
PROPRIO_DIM = 8
ACTION_DIM = 7
GENERATE_HORIZON = 10          # pi05_libero action_horizon
EXECUTE_HORIZON = 5            # the deployment's replanning window
REQUIRED_OBS = (
    "agentview_image",
    "robot0_eye_in_hand_image",
    "robot0_eef_pos",
    "robot0_eef_quat",
    "robot0_gripper_qpos",
)


class ContractError(ValueError):
    """An observation or action did not match the declared contract."""


def rotate_180(image: np.ndarray) -> np.ndarray:
    """LIBERO renders upside-down relative to the Pi0.5 training reader."""
    value = np.asarray(image)
    if value.ndim != 3 or value.shape[-1] != 3:
        raise ContractError(f"camera image must be HxWx3 RGB, got {value.shape}")
    return np.ascontiguousarray(value[::-1, ::-1])


def resize(image: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    """One shared bilinear resize (no-op at the target size)."""
    value = np.asarray(image, dtype=np.uint8)
    if value.shape[0] == size and value.shape[1] == size:
        return np.ascontiguousarray(value)
    from PIL import Image

    pil = Image.fromarray(np.ascontiguousarray(value))
    pil = pil.resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(pil, dtype=np.uint8)


def quat_xyzw_to_axis_angle(quat: np.ndarray) -> np.ndarray:
    """xyzw quaternion -> axis-angle rotation vector (norm <= pi)."""
    q = np.asarray(quat, dtype=np.float64).reshape(-1)
    if q.shape[0] != 4:
        raise ContractError(f"quaternion must be 4-D xyzw, got {q.shape}")
    q = q / max(float(np.linalg.norm(q)), 1e-8)
    if q[3] < 0:
        q = -q
    w = float(np.clip(q[3], -1.0, 1.0))
    den = float(np.sqrt(max(0.0, 1.0 - w * w)))
    if den < 1e-8:
        return np.zeros(3, dtype=np.float32)
    return (q[:3] / den * (2.0 * float(np.arccos(w)))).astype(np.float32)


def proprio(raw_obs: dict) -> np.ndarray:
    """8-D LIBERO proprio in the order the checkpoint's norm stats expect."""
    pos = np.asarray(raw_obs["robot0_eef_pos"], dtype=np.float64).reshape(-1)[:3]
    quat = np.asarray(raw_obs["robot0_eef_quat"], dtype=np.float64).reshape(-1)[:4]
    grip = np.asarray(raw_obs["robot0_gripper_qpos"], dtype=np.float64).reshape(-1)[:2]
    state = np.concatenate([pos, quat_xyzw_to_axis_angle(quat), grip]).astype(np.float32)
    if state.shape != (PROPRIO_DIM,):
        raise ContractError(f"proprio must be {PROPRIO_DIM}-D, got {state.shape}")
    return state


def build_obs(raw_obs: dict, *, rotate: bool = True, size: int = IMAGE_SIZE) -> dict:
    """One LIBERO raw observation -> the exact model input contract."""
    missing = [key for key in REQUIRED_OBS if key not in raw_obs]
    if missing:
        raise ContractError(f"raw LIBERO observation is missing {missing}")
    head = np.asarray(raw_obs["agentview_image"], dtype=np.uint8)
    wrist = np.asarray(raw_obs["robot0_eye_in_hand_image"], dtype=np.uint8)
    if rotate:
        head, wrist = rotate_180(head), rotate_180(wrist)
    return {
        "main_images": resize(head, size),
        "wrist_images": resize(wrist, size),
        "states": proprio(raw_obs),
        "contract": {
            "images": 2,
            "size": [size, size],
            "rotate_180": bool(rotate),
            "proprio": "libero8d",
            "resize": "PIL_BILINEAR_shared",
            "cameras": ["agentview", "eye_in_hand"],
        },
    }


def action7(raw_action: Any) -> np.ndarray:
    """The model already emits the 7-D OSC command; only clip to LIBERO's box."""
    value = np.asarray(raw_action, dtype=np.float64).reshape(-1)
    if value.shape[0] < ACTION_DIM:
        raise ContractError(f"pi05 action must have >= {ACTION_DIM} dims, got {value.shape}")
    if not np.all(np.isfinite(value[:ACTION_DIM])):
        raise ContractError("pi05 action contains non-finite values")
    return np.clip(value[:ACTION_DIM], -1.0, 1.0)


def validate(obs: dict) -> dict:
    """Check the contract a second time at the transport boundary."""
    main = np.asarray(obs["main_images"])
    wrist = np.asarray(obs["wrist_images"])
    states = np.asarray(obs["states"])
    shapes = {"main_images": list(main.shape), "wrist_images": list(wrist.shape),
              "states": list(states.shape)}
    if states.shape != (PROPRIO_DIM,):
        raise ContractError(f"pi05 proprio contract violated: {shapes}")
    if main.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE) or wrist.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE):
        raise ContractError(f"pi05 image contract violated: {shapes}")
    if main.dtype != np.uint8 or wrist.dtype != np.uint8:
        raise ContractError(f"pi05 images must be uint8: {shapes}")
    return shapes


# ---------------------------------------------------------------------------
# Sampling noise: identical integer derivation to the deployment's
# ``common/policy_seed.py`` so a seed recorded here reproduces an archived one.
# ---------------------------------------------------------------------------
MASK64 = (1 << 64) - 1
_GOLDEN = 0x9E3779B97F4A7C15
SEED_MAX = 0x7FFFFFFF


def _mix64(value: int) -> int:
    x = (int(value) + _GOLDEN) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return (x ^ (x >> 31)) & MASK64


def _mix_bytes(acc: int, blob: bytes) -> int:
    for byte in blob:
        acc = _mix64(acc ^ int(byte))
    return acc


def derive_seed(policy_seed: int, *, step_ref: str | None, sim_action_count: int | None) -> int:
    acc = _mix64(int(policy_seed) & MASK64)
    acc = _mix_bytes(acc, str(step_ref or "").encode("utf-8"))
    acc = _mix64(acc ^ (int(sim_action_count if sim_action_count is not None else -1) + 1))
    return int(acc & SEED_MAX)


def noise_for(seed: int, *, horizon: int = GENERATE_HORIZON, dim: int = 32) -> np.ndarray:
    rng = np.random.default_rng(int(seed) & MASK64)
    return np.ascontiguousarray(rng.standard_normal((int(horizon), int(dim))), dtype=np.float32)


def digest(array: Any) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(array)).tobytes()).hexdigest()


__all__ = [
    "ACTION_DIM", "ContractError", "EXECUTE_HORIZON", "GENERATE_HORIZON", "IMAGE_SIZE",
    "PROPRIO_DIM", "REQUIRED_OBS", "action7", "build_obs", "derive_seed", "digest",
    "noise_for", "proprio", "quat_xyzw_to_axis_angle", "resize", "rotate_180", "validate",
]

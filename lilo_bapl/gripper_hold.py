"""What a 7-D gripper input of 0 actually holds on this machine.

The local class is ``robosuite.models.grippers.panda_gripper.PandaGripper``.
``format_action`` does not map 0 to the measured joint position. It adds

    current_action += [-1, +1] * speed * sign(input)

with ``speed = 0.2``, and ``sign(0) = 0``, so 0 leaves ``current_action``
where the last nonzero input put it. That stored vector is then scaled onto
the position-actuator ranges in ``panda_gripper.xml``:

    finger1 ctrlrange [0, 0.04]   -> ctrl = 0.020 + 0.020 * current_action[0]
    finger2 ctrlrange [-0.04, 0]  -> ctrl = -0.020 + 0.020 * current_action[1]

The actuators are position servos, so the fingers keep moving until ``qpos``
reaches that ctrl. Holding the input at 0 therefore holds the integrator,
not the aperture measured when the input became 0.
"""

from __future__ import annotations

import numpy as np

INTEGRATOR_SPEED = 0.2
INTEGRATOR_SIGNS = np.array([-1.0, 1.0], dtype=np.float64)
FINGER1_BIAS_M = 0.02
FINGER1_WEIGHT_M = 0.02
FINGER2_BIAS_M = -0.02
FINGER2_WEIGHT_M = 0.02
# Planned pad half-gap. This is half the grip-site-X separation of the pad
# centres, in metres. It is not |q1| + |q2| and it is not the actuator ctrl.
PLANNED_PAD_HALF_GAP_M = 0.014
# panda_gripper.xml: finger tip y is 0.0085 and the pad box y is -0.005.
# The finger quat Rz(+90) maps that +Y offset onto gripper -X, and finger2
# mirrors it. Site-X half-gap = (q1 - q2) / 2 + this offset.
PAD_HALF_JOINT_OFFSET_M = 0.0085 - 0.005
APERTURE_BAND_M = 0.001
HOLD_CYCLES = 10
# Slowest late joint-error ratio in runs_lilo/r184/.../geometric_bowl_to_stove.json
# while ctrl was held at 0.036 m (steps 6→8: 0.001075, 0.001029, 0.000986).
LATE_ERROR_RATIO = 0.9582118561710385
FULL_OPEN_CTRL_M = 0.04
# PandaGripper.init_qpos magnitude. Reset starts here, then the settle opens.
INIT_QPOS_M = 0.020833


def cycles_to_band(start_error_m: float, band_m: float = APERTURE_BAND_M,
                   ratio: float = LATE_ERROR_RATIO) -> int:
    """Control cycles for an over-damped approach at the slowest recorded ratio."""
    error = float(start_error_m)
    if error <= float(band_m):
        return 0
    return int(np.ceil(np.log(float(band_m) / error) / np.log(float(ratio))))


# Fully open ctrl 0.040 to the 14 mm joint target is 0.0295 m.
# The bound is the slow-ratio cycle count plus the required hold.
JOINT_FOR_PLANNED_HALF_M = PLANNED_PAD_HALF_GAP_M - PAD_HALF_JOINT_OFFSET_M
SETTLE_MAX_STEPS = cycles_to_band(FULL_OPEN_CTRL_M - JOINT_FOR_PLANNED_HALF_M) + HOLD_CYCLES
OPEN_MAX_STEPS = cycles_to_band(FULL_OPEN_CTRL_M - INIT_QPOS_M)
HOVER_CLEAR_MAX_STEPS = 40
ARM_INTERFACE_HOLD_STEPS = HOLD_CYCLES
STALL_WINDOW = 8
STALL_SPAN_M = 0.0002


def aperture_room(pairs, band_m: float = APERTURE_BAND_M) -> dict:
    """Continuous jaw-slide room around the nominal half-gap.

    Each pair is ``(dist_m, jaw_alignment, tcp_margin_m, kind)``.
    A finger motion of width ``w`` consumes ``w * |n·jaw|``.
    ``tcp_margin_m`` is subtracted before that. This is a support bound on the
    slide, not a claim that two endpoint samples cover the interval.
    The full ±band is accepted only when every pair still has room >= band.
    """
    room = float(band_m)
    cheese_deficit = 0.0
    blocking = []
    for dist, align, margin, kind in pairs:
        usable = float(dist) - float(margin)
        alignment = abs(float(align))
        if alignment < 0.05:
            step_room = float(band_m) if usable >= 0.0 else 0.0
        else:
            step_room = max(0.0, min(float(band_m), usable / alignment))
        room = min(room, step_room)
        if usable < 0.0 and kind == "cheese":
            cheese_deficit = max(cheese_deficit, -usable)
        if step_room + 1e-12 < float(band_m):
            blocking.append({"kind": kind, "dist_m": float(dist),
                             "usable_m": usable, "room_m": step_room})
    return {
        "room_m": float(room),
        "accepts_full_band": bool(room + 1e-12 >= float(band_m)),
        "cheese_deficit_m": float(cheese_deficit),
        "blocking": blocking,
        "nominal_m": PLANNED_PAD_HALF_GAP_M,
        "band_m": float(band_m),
    }


def in_nominal_band(measured_m: float, band_m: float = APERTURE_BAND_M) -> bool:
    """Error is relative to 14 mm, not to a transient confirmation sample."""
    return abs(float(measured_m) - PLANNED_PAD_HALF_GAP_M) <= float(band_m) + 1e-12


def pad_half_gap_from_qpos(qpos) -> float:
    """Steady site-X half-gap. Not |q1| + |q2| and not the world centre distance."""
    q = np.asarray(qpos, dtype=np.float64).reshape(-1)
    if q.shape != (2,):
        raise ValueError(f"finger qpos must be length 2, got {q.shape}")
    return float((q[0] - q[1]) / 2.0 + PAD_HALF_JOINT_OFFSET_M)


def absolute_command(half_gap_m: float) -> dict:
    """Map a site-X pad half-gap onto the symmetric position-actuator target.

    14 mm is the half-gap, so the joint target is 14 mm minus the 3.5 mm
    pad offset. It is not used as a single-finger qpos.
    """
    half = float(half_gap_m)
    joint = half - PAD_HALF_JOINT_OFFSET_M
    ctrl = [float(joint), float(-joint)]
    internal = [
        float((ctrl[0] - FINGER1_BIAS_M) / FINGER1_WEIGHT_M),
        float((ctrl[1] - FINGER2_BIAS_M) / FINGER2_WEIGHT_M),
    ]
    in_range = 0.0 <= ctrl[0] <= 0.04 and -0.04 <= ctrl[1] <= 0.0
    in_action = all(-1.0 <= value <= 1.0 for value in internal)
    return {
        "pad_half_gap_m": half,
        "joint_target_m": [round(ctrl[0], 6), round(ctrl[1], 6)],
        "actuator_ctrl_m": [round(ctrl[0], 6), round(ctrl[1], 6)],
        "internal_action": [round(value, 6) for value in internal],
        "in_actuator_range": bool(in_range and in_action),
        "definition": "pad_half_gap_m is half the grip-site-X pad separation; "
                      "joint_target_m = half_gap - 0.0035 on each finger",
    }


def sign_lattice(start=(1.0, -1.0), close_steps: int = 10) -> list[dict]:
    """Steady states of ``sign(input) * 0.2``. A smaller positive input is the same step."""
    current = np.asarray(start, dtype=np.float64).reshape(-1)
    rows = []
    for index in range(int(close_steps) + 1):
        ctrl = actuator_ctrl_from_internal(current)
        half = pad_half_gap_from_qpos(ctrl)
        rows.append({
            "close_steps_from_start": index,
            "internal_action": [round(float(v), 6) for v in current],
            "actuator_ctrl_m": [round(float(v), 6) for v in ctrl],
            "steady_pad_half_gap_m": round(half, 6),
            "inside_14mm_band": abs(half - PLANNED_PAD_HALF_GAP_M) <= APERTURE_BAND_M,
        })
        current = step_internal(current, 1.0)
    return rows


def reachability() -> dict:
    """Whether the sign integrator can hold 14 mm, as distinct from passing through it."""
    lattice = sign_lattice()
    inside = [row for row in lattice if row["inside_14mm_band"]]
    command = absolute_command(PLANNED_PAD_HALF_GAP_M)
    finer = step_internal(np.array([1.0, -1.0]), 0.01)
    full = step_internal(np.array([1.0, -1.0]), 1.0)
    return {
        "class": "robosuite.models.grippers.panda_gripper.PandaGripper",
        "initial_current_action": [0.0],
        "initial_shape": "np.zeros(dof) with dof 1",
        "integrator_speed": INTEGRATOR_SPEED,
        "sign_input": "np.sign; any positive input equals +1, any negative input equals -1",
        "smaller_positive_does_not_refine": bool(np.allclose(finer, full)),
        "controller": "SimpleGripController",
        "scale": "input [-1, 1] to output [-1, 1], identity; ctrl = bias + weight * action",
        "existing_absolute_api": (
            "SimpleGripController.set_goal documents set_qpos and does not read it; "
            "format_action is the sign integrator. No existing call sets an absolute aperture."
        ),
        "actuator_ctrlrange_m": {"finger1": [0.0, 0.04], "finger2": [-0.04, 0.0]},
        "pad_half_joint_offset_m": PAD_HALF_JOINT_OFFSET_M,
        "planned_pad_half_gap_m": PLANNED_PAD_HALF_GAP_M,
        "band_m": APERTURE_BAND_M,
        "absolute_command": command,
        "sign_lattice_from_open": lattice,
        "steady_target_inside_band": bool(inside),
        "nearest_sign_targets_m": [0.0155, 0.0115],
        "transient_passage_is_not_a_hold": True,
        "late_error_ratio": LATE_ERROR_RATIO,
        "settle_max_steps": SETTLE_MAX_STEPS,
        "open_max_steps": OPEN_MAX_STEPS,
        "hold_cycles": HOLD_CYCLES,
        "stall_window": STALL_WINDOW,
        "stall_span_m": STALL_SPAN_M,
        "source": "runs_lilo/r184/chains/C_6to1to7_r184_aperture_init0/evidence/geometric_bowl_to_stove.json",
    }


def install_absolute_pad_half_gap(env, half_gap_m: float) -> dict:
    """Point the position actuators at one pad half-gap.

    Writes the gripper's stored action, the grip controller goal, and the
    actuator ctrl. Does not write qpos or qvel, and does not change force limits.
    """
    command = absolute_command(half_gap_m)
    if not command["in_actuator_range"]:
        return {**command, "installed": False, "reason": "outside_actuator_range",
                "controller_owner": "geometric_skill", "writes_qpos": False}
    robot = env.env.env.robots[0]
    grip = robot.gripper["right"]
    part = robot.composite_controller.part_controllers["right_gripper"]
    internal = np.asarray(command["internal_action"], dtype=np.float64)
    grip.current_action = internal.copy()
    part.goal_qvel = internal.copy()
    for index, value in zip(part.actuator_index, command["actuator_ctrl_m"]):
        env.data.ctrl[int(index)] = float(value)
    return {**command, "installed": True, "reason": None,
            "controller_owner": "geometric_skill",
            "writes_qpos": False, "writes_qvel": False}


def actuator_ctrl_from_internal(current_action) -> list[float]:
    """Position targets written from a stored 2-vector. Units are metres."""
    action = np.asarray(current_action, dtype=np.float64).reshape(-1)
    if action.shape != (2,):
        raise ValueError(f"internal gripper action must be length 2, got {action.shape}")
    return [
        float(FINGER1_BIAS_M + FINGER1_WEIGHT_M * action[0]),
        float(FINGER2_BIAS_M + FINGER2_WEIGHT_M * action[1]),
    ]


def step_internal(current_action, gripper_input: float) -> np.ndarray:
    """One ``PandaGripper.format_action`` update, including the first expand."""
    current = np.asarray(current_action, dtype=np.float64).reshape(-1)
    delta = INTEGRATOR_SIGNS * INTEGRATOR_SPEED * float(np.sign(gripper_input))
    updated = np.clip(current + delta, -1.0, 1.0)
    return np.asarray(updated, dtype=np.float64)


def action_zero_trace() -> dict:
    """The r183 aperture: nine close inputs from fully open, then zeros."""
    current = np.array([1.0, -1.0], dtype=np.float64)
    rows = []
    for index in range(9):
        current = step_internal(current, 1.0)
        rows.append({
            "input": 1.0,
            "internal_action": [round(float(v), 6) for v in current],
            "actuator_ctrl_m": [round(v, 6) for v in actuator_ctrl_from_internal(current)],
        })
    held = current.copy()
    after_zero = step_internal(current, 0.0)
    return {
        "class": "robosuite.models.grippers.panda_gripper.PandaGripper",
        "adapter": "PandaGripper.format_action",
        "controller": "SimpleGripController",
        "actuator": "position ctrlrange finger1 [0, 0.04], finger2 [-0.04, 0]",
        "zero_holds": "PandaGripper.current_action",
        "zero_does_not_hold": "measured finger qpos or pad spacing",
        "speed": INTEGRATOR_SPEED,
        "close_steps": rows,
        "after_nine_closes": {
            "internal_action": [round(float(v), 6) for v in held],
            "actuator_ctrl_m": [round(v, 6) for v in actuator_ctrl_from_internal(held)],
        },
        "after_following_zero": {
            "internal_action": [round(float(v), 6) for v in after_zero],
            "changed": bool(np.max(np.abs(after_zero - held)) > 0.0),
        },
    }


def gripper_state(env) -> dict:
    """Live 7-D input is not stored here. This reads the objects it writes."""
    try:
        robot = env.env.env.robots[0]
        grip = robot.gripper["right"]
        part = robot.composite_controller.part_controllers["right_gripper"]
        current = np.asarray(grip.current_action, dtype=np.float64).reshape(-1)
        goal = None if part.goal_qvel is None else [
            round(float(v), 6) for v in np.asarray(part.goal_qvel, dtype=np.float64).reshape(-1)]
        indexes = [int(i) for i in part.actuator_index]
        ctrl = [round(float(env.data.ctrl[i]), 6) for i in indexes]
        qpos = [round(float(v), 6) for v in np.asarray(env.gripper_qpos(), dtype=np.float64).reshape(-1)]
        tracks = False
        if len(qpos) >= 2 and len(ctrl) >= 2:
            tracks = abs(qpos[0] - ctrl[0]) <= 0.001 and abs(qpos[1] - ctrl[1]) <= 0.001
        return {
            "available": True,
            "controller_owner": "geometric_skill",
            "gripper_class": type(grip).__name__,
            "controller_class": type(part).__name__,
            "internal_action": [round(float(v), 6) for v in current],
            "controller_goal": goal,
            "actuator_index": indexes,
            "actuator_ctrl_m": ctrl,
            "finger_qpos_m": qpos,
            "qpos_tracks_ctrl": bool(tracks),
            "zero_holds": "PandaGripper.current_action",
        }
    except Exception as exc:  # noqa: BLE001 - the chain records the gap instead of inventing it
        return {"available": False, "reason": f"{type(exc).__name__}: {exc}",
                "internal_action": "unknown", "actuator_ctrl_m": "unknown",
                "controller_goal": "unknown"}

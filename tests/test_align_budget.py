"""The alignment step budget must be sized by the measured yaw rate.

C_6to1to7_r190_init2: the align servo resolved 0.658268 rad in 49 steps
(0.013434 rad/step) while the OSC nominal `output_max * dt` claimed
0.025 rad/step.  The budget was 49 steps and the servo stopped at 0.314929 rad
with `servo_reason = max_steps` -- not stalled, just out of deadline.
"""

import pytest

from lilo_bapl import pad_sweep


def test_r190_case_is_covered_by_the_budget():
    budget = pad_sweep.align_step_budget(0.973197, 0.025)
    assert budget["authority"] == pytest.approx(0.0125, rel=1e-9)
    assert budget["needed"] == 78
    assert budget["steps"] == 88
    # measured 0.013434 rad/step, so 73 steps were really needed
    assert budget["steps"] >= int(0.973197 / 0.013434)


def test_tolerance_and_cap_are_not_touched():
    assert pad_sweep.ALIGN_ROT_TOL_RAD == 0.08
    assert pad_sweep.align_step_budget(3.0, 0.025)["steps"] == pad_sweep.ALIGN_MAX_STEPS
    assert pad_sweep.align_step_budget(0.01, 0.025)["steps"] == pad_sweep.ALIGN_STEPS
    assert pad_sweep.ALIGN_MAX_STEPS == 120


def test_negative_or_tiny_error_still_gets_the_floor():
    assert pad_sweep.align_step_budget(-1.0, 0.025)["steps"] == pad_sweep.ALIGN_STEPS
    assert pad_sweep.align_step_budget(0.0, 0.0)["steps"] == pad_sweep.ALIGN_STEPS

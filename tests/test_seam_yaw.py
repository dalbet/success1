"""The seam grasp adds a yaw about the tool axis, and that has to mean one thing.

Two properties are load-bearing:

* the yaw turns the *jaw* (site X) and nothing else — the tool axis (site Z) is
  what the top-down approach uses, so it must not move;
* the yaw is visible to ``parallel_jaw_error``, otherwise the align phase would
  think the pose is already reached and never turn the wrist.
"""
from __future__ import annotations

import numpy as np

from lilo_bapl import pad_sweep


def _row():
    return {"name": "akita_black_bowl_1_g23", "body": "akita_black_bowl_1_main",
            "pos": np.array([0.047, 0.0, 0.95]), "thin_axis": np.array([1.0, 0.0, 0.0]),
            "thin_half_m": 0.00128,
            "corners": [np.zeros(3), np.ones(3)]}


def test_yaw_turns_the_jaw_and_keeps_the_tool_axis():
    bowl = np.array([0.0, 0.0, 0.8984])
    _, base, base_z, _ = pad_sweep._jaw_frame(_row(), bowl)
    _, turned, turned_z, choice = pad_sweep._jaw_frame(
        _row(), bowl, yaw_rad=np.deg2rad(25.0))
    assert np.allclose(base[:, 2], turned[:, 2], atol=1e-12), "tool axis moved"
    assert abs(float(base_z) - float(turned_z)) < 1e-12, "height depends on yaw"
    assert abs(float(np.linalg.norm(base[:, 0] - turned[:, 0])) - 2 * np.sin(np.deg2rad(12.5))) < 1e-9
    assert choice["yaw_rad"] == round(np.deg2rad(25.0), 6)


def test_yaw_is_visible_to_the_align_phase():
    bowl = np.array([0.0, 0.0, 0.8984])
    _, base, _, _ = pad_sweep._jaw_frame(_row(), bowl)
    _, turned, _, _ = pad_sweep._jaw_frame(_row(), bowl, yaw_rad=np.deg2rad(25.0))
    err = pad_sweep.parallel_jaw_error(base, turned)
    assert abs(err["grasp_rad"] - np.deg2rad(25.0)) < 1e-5
    assert not err["half_turn_used"]


def test_pinch_band_is_a_real_window_and_not_a_point():
    lo, hi = pad_sweep.PINCH_SPAN_BAND_M
    assert 0.0 < lo < hi < 0.0187, "the band has to fit inside one 18.7 mm plate"
    assert pad_sweep.PINCH_EDGE_CLEAR_MIN_M > 0.0
    assert pad_sweep.HEIGHT_SCAN_M[0] == pad_sweep.LOADED_Z_UP_M
    assert 0.0 not in pad_sweep.SEAM_YAW_DEG, "a zero yaw is the radial frame, not a seam"

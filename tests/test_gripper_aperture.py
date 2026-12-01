"""Selector contract and the local meaning of gripper input 0. No simulator."""

from __future__ import annotations

import unittest

import numpy as np

from lilo_bapl.chain import account_physical_steps
from lilo_bapl.hybrid_carry import leveled_bowl_rotation
from lilo_bapl.gripper_hold import (
    HOLD_CYCLES,
    PLANNED_PAD_HALF_GAP_M,
    SETTLE_MAX_STEPS,
    absolute_command,
    actuator_ctrl_from_internal,
    action_zero_trace,
    aperture_room,
    cycles_to_band,
    in_nominal_band,
    pad_half_gap_from_qpos,
    reachability,
    sign_lattice,
    step_internal,
)
from lilo_bapl.pad_sweep import LOADED_HALF_GAP_M, public_plan


class PlanContractTest(unittest.TestCase):
    def test_zero_candidates_do_not_expose_chosen_pos(self):
        view = public_plan({
            "available": False,
            "reason": "geometry_unreadable",
            "candidates": [],
        })
        self.assertFalse(view["available"])
        self.assertEqual(view["candidates"], [])
        self.assertNotIn("chosen_pos", view)

    def test_rejected_candidates_keep_collisions_and_no_chosen_pos(self):
        view = public_plan({
            "available": False,
            "reason": "open_hand_not_clear",
            "candidates": [{
                "name": "akita_black_bowl_1_g33",
                "ok": False,
                "reason": "penetration",
                "min_dist_m": -0.00059,
                "penetrations": [{
                    "dist_m": -0.00059,
                    "robot": "gripper0_right_finger1_collision",
                    "other": "cream_cheese_1_g1",
                }],
            }],
        })
        self.assertEqual(view["reason"], "open_hand_not_clear")
        self.assertEqual(view["candidates"][0]["penetrations"][0]["other"],
                         "cream_cheese_1_g1")
        self.assertNotIn("chosen_pos", view)
        self.assertNotIn("target_pos", view)

    def test_selected_plan_exposes_the_frozen_target(self):
        view = public_plan({
            "available": True,
            "reason": None,
            "chosen_pos": np.array([-0.12, 0.03, 0.93]),
            "target_pos": np.array([-0.12, 0.03, 0.94]),
            "candidates": [{"name": "g33", "ok": True, "reason": None}],
        })
        self.assertTrue(view["available"])
        self.assertEqual(view["chosen_pos"], [-0.12, 0.03, 0.93])
        self.assertEqual(view["target_pos"], [-0.12, 0.03, 0.94])


class GripperZeroTest(unittest.TestCase):
    def test_zero_holds_the_integrator_and_nine_closes_target_4mm(self):
        trace = action_zero_trace()
        self.assertEqual(trace["zero_holds"], "PandaGripper.current_action")
        self.assertEqual(trace["after_nine_closes"]["internal_action"], [-0.8, 0.8])
        self.assertEqual(trace["after_nine_closes"]["actuator_ctrl_m"], [0.004, -0.004])
        self.assertFalse(trace["after_following_zero"]["changed"])

    def test_planned_half_gap_stays_14mm(self):
        self.assertEqual(LOADED_HALF_GAP_M, PLANNED_PAD_HALF_GAP_M)
        self.assertEqual(LOADED_HALF_GAP_M, 0.014)

    def test_sign_zero_adds_nothing_from_any_stored_action(self):
        current = np.array([-0.4, 0.4])
        self.assertTrue(np.allclose(step_internal(current, 0.0), current))
        self.assertEqual(actuator_ctrl_from_internal([-0.4, 0.4]), [0.012, -0.012])

    def test_smaller_positive_input_does_not_refine_the_sign_step(self):
        start = np.array([1.0, -1.0])
        self.assertTrue(np.allclose(step_internal(start, 0.01), step_internal(start, 1.0)))

    def test_sign_lattice_has_no_steady_14mm_target(self):
        report = reachability()
        self.assertFalse(report["steady_target_inside_band"])
        self.assertTrue(report["smaller_positive_does_not_refine"])
        halves = [row["steady_pad_half_gap_m"] for row in sign_lattice()]
        self.assertNotIn(0.014, halves)
        self.assertTrue(all(abs(half - 0.014) > 0.001 for half in halves))

    def test_14mm_half_gap_is_not_a_single_finger_qpos(self):
        command = absolute_command(0.014)
        self.assertEqual(command["actuator_ctrl_m"], [0.0105, -0.0105])
        self.assertEqual(command["internal_action"], [-0.475, 0.475])
        self.assertTrue(command["in_actuator_range"])
        self.assertAlmostEqual(pad_half_gap_from_qpos([0.0105, -0.0105]), 0.014)
        self.assertNotAlmostEqual(0.0105 + 0.0105, 0.014)
        self.assertEqual(SETTLE_MAX_STEPS, cycles_to_band(0.04 - 0.0105) + HOLD_CYCLES)
        self.assertGreater(SETTLE_MAX_STEPS, 24)

    def test_nominal_band_accepts_r185_convergence(self):
        self.assertTrue(in_nominal_band(0.014659))
        self.assertTrue(in_nominal_band(0.014155))
        self.assertFalse(in_nominal_band(0.012))

    def test_full_band_requires_clearance_for_the_whole_slide(self):
        clear = aperture_room([(0.004, 1.0, 0.0, "bowl")])
        self.assertTrue(clear["accepts_full_band"])
        tight = aperture_room([(0.0007, 1.0, 0.004, "cheese")])
        self.assertFalse(tight["accepts_full_band"])
        self.assertGreater(tight["cheese_deficit_m"], 0.003)

    def test_physical_steps_include_separation_and_match_the_counter(self):
        account = account_physical_steps(
            {"separation": 9, "connector": 328, "aperture": 22, "policy": 38,
             "geometric_grasp": 33, "transport": 0, "wait": 0},
            reset_settle=10, sim_action_count=430, actions_sent=430)
        self.assertEqual(account["total"], 430)
        self.assertEqual(account["unaccounted"], 0)
        self.assertFalse(account["reset_settle_in_total"])
        self.assertEqual(account["reset_settle"], 10)

    def test_leveling_keeps_yaw_and_removes_pitch(self):
        yaw = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        kept = leveled_bowl_rotation(yaw)
        self.assertAlmostEqual(float(kept[2, 2]), 1.0)
        self.assertGreater(abs(float(np.dot(kept[:, 0], yaw[:, 0]))), 0.99)
        pitched = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
        level = leveled_bowl_rotation(pitched)
        self.assertAlmostEqual(float(level[2, 2]), 1.0)
        self.assertGreater(float(np.dot(level[:, 0], np.array([1.0, 0.0, 0.0]))), 0.99)


if __name__ == "__main__":
    unittest.main()

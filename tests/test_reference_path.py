"""Reference-path contract. A clear joint path is not a plan for a different target."""

import unittest

import numpy as np

from lilo_bapl import motion


class _Arm:
    def __init__(self):
        self.q = np.zeros(7)
        self.joint_low = np.full(7, -3.0)
        self.joint_high = np.full(7, 3.0)

    def set_arm(self, q):
        self.q = np.asarray(q, dtype=np.float64).copy()

    def get_arm(self):
        return self.q.copy()

    def forward(self):
        return None

    def site_pose(self):
        return self.q[:3].copy(), np.eye(3)

    def jacobian(self):
        jac = np.zeros((6, 7))
        jac[0, 0] = jac[1, 1] = jac[2, 2] = 1.0
        return jac


class _Collision:
    def __init__(self, low, high, terminal_contact=None):
        self.shadow = _Arm()
        self.low = np.asarray(low, dtype=np.float64)
        self.high = np.asarray(high, dtype=np.float64)
        self.terminal_contact = (None if terminal_contact is None
                                 else np.asarray(terminal_contact, dtype=np.float64))

    def check(self, q, *, policy=None):
        q = np.asarray(q, dtype=np.float64)
        if (self.terminal_contact is not None and policy is None
                and np.linalg.norm(q[:3] - self.terminal_contact) < 1e-8):
            return {"ok": False, "min_clearance_m": 0.0,
                    "violations": [{"kind": "robot_obstacle_contact"}],
                    "n_violations": 1}
        inside = bool(np.all(q[:3] > self.low) and np.all(q[:3] < self.high))
        return {"ok": not inside, "min_clearance_m": 0.0 if inside else 0.05,
                "violations": ([{"kind": "clearance"}] if inside else []),
                "n_violations": 1 if inside else 0}

    def check_path(self, path, *, policy=None, zone_m=None):
        for index, q in enumerate(path):
            reading = self.check(q, policy=policy)
            if not reading["ok"]:
                return {"ok": False, "first_bad_index": index, "n_points": len(path),
                        "violations": reading["violations"], "min_clearance_m": 0.0}
        return {"ok": True, "first_bad_index": None, "n_points": len(path),
                "min_clearance_m": 0.05}


def _q(xyz):
    q = np.zeros(7)
    q[:3] = xyz
    return q


class _DriftEnv:
    """Reaches on the first step, then jumps away during settle."""

    def __init__(self):
        self._tcp = np.asarray([0.2, 0.0, 1.0])
        self.data = type("D", (), {"qpos": np.zeros(7)})()
        self.data.qpos[:3] = self._tcp
        self.sim_action_count = 0
        self.osc = type("O", (), {})()
        self.osc.origin_pos = np.zeros(3)
        self.osc.origin_ori = np.eye(3)
        self.osc.output_max = np.asarray([0.05, 0.05, 0.05, 0.5, 0.5, 0.5])
        self.osc.input_ref_frame = "base"
        self.osc.input_type = "delta"
        self.osc.goal_pos = self._tcp.copy()
        self.osc.goal_ori = np.eye(3)

    def shadow(self):
        env = self

        class Shadow:
            def set_arm(self, q):
                env.data.qpos[:] = np.asarray(q, dtype=np.float64)

            def forward(self):
                return None

            def site_pose(self):
                return np.asarray(env.data.qpos[:3], dtype=np.float64).copy(), np.eye(3)

            def sync(self, data, *, zero_velocity=True):
                return None

            def get_arm(self):
                return np.asarray(env.data.qpos, dtype=np.float64).copy()

        return Shadow()

    def tcp_pose(self):
        return self._tcp.copy(), np.eye(3)

    def arm_qpos(self):
        out = np.zeros(7)
        out[:3] = self._tcp
        return out

    def base_rotation(self):
        return np.eye(3)

    def osc_part(self):
        return self.osc

    def step(self, action):
        self.sim_action_count += 1
        if self.sim_action_count >= 2:
            self._tcp = self._tcp + np.asarray([0.04, 0.0, 0.0])
        self.data.qpos[:3] = self._tcp
        return {"terminated": False, "truncated": False,
                "sim_action_count": self.sim_action_count}


class ReferencePathTests(unittest.TestCase):
    def test_clear_path_with_the_wrong_endpoint_is_not_accepted(self):
        collision = _Collision(low=[5, 5, 5], high=[6, 6, 6])
        recorded = [_q([0.0, 0.0, 0.0]), _q([0.2, 0.1, 0.05])]
        result = motion.plan_to_pose(
            collision, target_pos=[0.55, 0.0, 0.0], target_rot=np.eye(3),
            reference_path=recorded, goal_pos_tol_m=0.01, goal_rot_tol_rad=0.1)
        self.assertNotEqual(result.get("planner"), "evidence_reference_path")
        self.assertIn("endpoint_position", result["reference_rejected"]["reasons"])
        self.assertFalse(result["reference_rejected"]["endpoint_matches_target"])
        self.assertGreater(result["reference_rejected"]["endpoint"]["pos_error_m"], 0.01)
        if result.get("ok"):
            self.assertIn(result["planner"], (
                "cartesian_checked", "direct_checked", "rrt_connect",
                "reference_path_adapted"))
            end = np.asarray(result["path"][-1][:3])
            self.assertLess(float(np.linalg.norm(end - np.asarray([0.55, 0.0, 0.0]))), 0.01)

    def test_matching_reference_path_can_be_reused(self):
        collision = _Collision(low=[5, 5, 5], high=[6, 6, 6])
        recorded = [_q([0.0, 0.0, 0.0]), _q([0.2, 0.1, 0.05])]
        result = motion.plan_to_pose(
            collision, target_pos=[0.2, 0.1, 0.05], target_rot=np.eye(3),
            reference_path=recorded, goal_pos_tol_m=0.01, goal_rot_tol_rad=0.1)
        self.assertTrue(result["ok"])
        self.assertEqual(result["planner"], "evidence_reference_path")
        self.assertTrue(result["endpoint_matches_target"])
        self.assertLessEqual(result["reference_endpoint"]["pos_error_m"], 0.01)

    def test_matching_position_with_the_wrong_orientation_is_refused(self):
        collision = _Collision(low=[5, 5, 5], high=[6, 6, 6])
        recorded = [_q([0.2, 0.1, 0.05])]
        yaw = motion._matrix_from_rotvec([0.0, 0.0, 0.4])
        result = motion.plan_to_pose(
            collision, target_pos=[0.2, 0.1, 0.05], target_rot=yaw,
            reference_path=recorded, goal_pos_tol_m=0.01, goal_rot_tol_rad=0.1)
        self.assertNotEqual(result.get("planner"), "evidence_reference_path")
        self.assertIn("endpoint_orientation", result["reference_rejected"]["reasons"])
        self.assertGreater(result["reference_rejected"]["endpoint"]["rot_error_rad"], 0.1)

    def test_clear_prefix_can_be_extended_by_a_resolved_suffix(self):
        wall = _Collision(low=[0.3, -1.0, -1.0], high=[0.5, 1.0, 1.0])
        recorded = [_q([0.0, 0.0, 0.0]), _q([0.2, 0.0, 0.0]),
                    _q([0.2, 1.2, 0.0]), _q([0.6, 1.2, 0.0]), _q([0.6, 0.8, 0.0])]
        result = motion.plan_to_pose(
            wall, target_pos=[0.7, 0.8, 0.0], target_rot=np.eye(3),
            reference_path=recorded, goal_pos_tol_m=0.01, goal_rot_tol_rad=0.1,
            time_limit_s=0.05, max_nodes=30)
        self.assertTrue(result["ok"])
        self.assertEqual(result["planner"], "reference_path_adapted")
        self.assertTrue(result["endpoint_matches_target"])
        self.assertLessEqual(result["reference_endpoint"]["pos_error_m"], 0.01)
        self.assertLessEqual(result["reference_endpoint"]["rot_error_rad"], 0.1)

    def test_terminal_contact_is_trimmed_before_the_new_suffix(self):
        collision = _Collision(low=[5, 5, 5], high=[6, 6, 6],
                               terminal_contact=[0.2, 0.1, 0.05])
        recorded = [_q([0.0, 0.0, 0.0]), _q([0.15, 0.1, 0.05]), _q([0.2, 0.1, 0.05])]
        result = motion.plan_to_pose(
            collision, target_pos=[0.55, 0.0, 0.0], target_rot=np.eye(3),
            reference_path=recorded, goal_pos_tol_m=0.01, goal_rot_tol_rad=0.1,
            terminal_policy={"id": "test"}, terminal_zone_m=0.02)
        self.assertTrue(result["ok"])
        self.assertEqual(result["planner"], "reference_path_adapted")
        self.assertLess(float(np.linalg.norm(
            np.asarray(result["path"][-1][:3]) - np.asarray([0.55, 0.0, 0.0]))), 0.01)
        for node in result["path"]:
            self.assertGreater(float(np.linalg.norm(np.asarray(node[:3]) - np.asarray([0.2, 0.1, 0.05]))), 1e-6)

    def test_low_obstacle_uses_the_declared_zone_as_a_lift(self):
        wall = _Collision(low=[0.3, -0.2, -0.2], high=[0.5, 0.2, 0.015])
        recorded = [_q([0.0, 0.0, 0.0]), _q([0.2, 0.0, 0.0])]
        result = motion.plan_to_pose(
            wall, target_pos=[0.7, 0.0, 0.0], target_rot=np.eye(3),
            reference_path=recorded, goal_pos_tol_m=0.01, goal_rot_tol_rad=0.1,
            terminal_policy={"id": "test"}, terminal_zone_m=0.02,
            time_limit_s=0.05, max_nodes=20)
        self.assertTrue(result["ok"])
        self.assertEqual(result["planner"], "reference_path_adapted")
        self.assertLess(float(np.linalg.norm(
            np.asarray(result["path"][-1][:3]) - np.asarray([0.7, 0.0, 0.0]))), 0.01)
        self.assertTrue(any(float(np.asarray(node)[2]) > 0.015 for node in result["path"]))

    def test_resolved_suffix_in_collision_is_not_reused(self):
        wall = _Collision(low=[0.3, -1.0, -1.0], high=[0.5, 1.0, 1.0])
        recorded = [_q([0.0, 0.0, 0.0]), _q([0.2, 0.0, 0.0])]
        result = motion.plan_to_pose(
            wall, target_pos=[0.7, 0.0, 0.0], target_rot=np.eye(3),
            reference_path=recorded, goal_pos_tol_m=0.01, goal_rot_tol_rad=0.1,
            time_limit_s=0.05, max_nodes=30)
        self.assertNotEqual(result.get("planner"), "reference_path_adapted")
        self.assertNotEqual(result.get("planner"), "evidence_reference_path")
        self.assertEqual(result["reference_rejected"]["adaptation"]["reason"],
                         "adapted_suffix_in_collision")

    def test_settle_that_leaves_the_tolerance_is_not_arrival(self):
        env = _DriftEnv()
        start = np.zeros(7)
        start[:3] = env._tcp
        goal = start.copy()
        result = motion.execute_joint_path(
            env, [start, goal], tcp_tol_m=0.01, rot_tol_rad=0.1,
            final_settle_steps=2, final_tol_m=None, max_steps=6)
        self.assertFalse(result["reached_path_end"])
        self.assertFalse(result["ok"])
        self.assertGreater(result["final_tcp_residual_m"], 0.01)


if __name__ == "__main__":
    unittest.main()


class _TaskPoseEnv:
    """TCP converges to a fixed point with identity rotation; no yaw dynamics.

    The path end therefore sits a fixed angle away from any task rotation that
    is not identity, which is exactly the "reached the path end, not the entry
    condition" case.
    """

    def __init__(self, start, end):
        self._tcp = np.asarray(start, dtype=np.float64)
        self._end = np.asarray(end, dtype=np.float64)
        self.data = type("D", (), {"qpos": np.zeros(7)})()
        self.sim_action_count = 0
        self.osc = type("O", (), {})()
        self.osc.origin_pos = np.zeros(3)
        self.osc.origin_ori = np.eye(3)
        self.osc.output_max = np.asarray([0.05, 0.05, 0.05, 0.5, 0.5, 0.5])
        self.osc.input_ref_frame = "base"
        self.osc.input_type = "delta"
        self.osc.goal_pos = self._tcp.copy()
        self.osc.goal_ori = np.eye(3)

    def tcp_pose(self):
        return self._tcp.copy(), np.eye(3)

    def shadow(self):
        class Shadow:
            def __init__(self):
                self.q = np.zeros(7)

            def set_arm(self, q):
                self.q = np.asarray(q, dtype=np.float64)

            def forward(self):
                return None

            def sync(self, data, *, zero_velocity=True):
                return None

            def site_pose(self):
                return self.q[:3].copy(), np.eye(3)

        return Shadow()

    def arm_qpos(self):
        return np.zeros(7)

    def base_rotation(self):
        return np.eye(3)

    def osc_part(self):
        return self.osc

    def step(self, action):
        self.sim_action_count += 1
        self._tcp = self._tcp + 0.5 * (self._end - self._tcp)
        self.osc.goal_pos = self._tcp.copy()
        return {"terminated": False, "truncated": False,
                "sim_action_count": self.sim_action_count}


class TaskEntryContractTests(unittest.TestCase):
    def test_path_end_is_not_the_entry_condition(self):
        """Stopping on the path end must not pass when the task pose is elsewhere."""
        start = [0.0, 0.0, 1.0]
        end = [0.2, 0.0, 1.0]
        env = _TaskPoseEnv(start, end)
        yaw = motion._matrix_from_rotvec([0.0, 0.0, 0.15])
        run = motion.execute_joint_path(
            env, [_q(start), _q(end)], max_steps=12, tcp_tol_m=0.01,
            rot_tol_rad=0.1, task_pos=end, task_rot=yaw)
        self.assertTrue(run["reached_path_end"])
        self.assertFalse(run["reached_task_target"])
        self.assertFalse(run["ok"])
        self.assertEqual(run["reason"], "task_target_not_reached")
        self.assertGreater(run["task_rot_error_rad"], 0.14)
        self.assertIsNotNone(run["planned_end_task_rot_error_rad"])
        self.assertAlmostEqual(run["planned_end_task_rot_error_rad"], 0.15, places=6)
        self.assertIsNotNone(run["loop_stop"])

    def test_entry_condition_met_is_accepted(self):
        start = [0.0, 0.0, 1.0]
        end = [0.2, 0.0, 1.0]
        env = _TaskPoseEnv(start, end)
        run = motion.execute_joint_path(
            env, [_q(start), _q(end)], max_steps=12, tcp_tol_m=0.01,
            rot_tol_rad=0.1, task_pos=end, task_rot=np.eye(3))
        self.assertTrue(run["reached_task_target"])
        self.assertTrue(run["ok"])
        self.assertEqual(run["loop_stop"], "path_end_and_entry")
        self.assertLessEqual(run["planned_end_task_pos_error_m"], 1e-6)

    def test_no_task_pose_keeps_the_path_end_contract(self):
        start = [0.0, 0.0, 1.0]
        end = [0.2, 0.0, 1.0]
        env = _TaskPoseEnv(start, end)
        run = motion.execute_joint_path(
            env, [_q(start), _q(end)], max_steps=12, tcp_tol_m=0.01, rot_tol_rad=0.1)
        self.assertTrue(run["ok"])
        self.assertIsNone(run["reached_task_target"])
        self.assertIsNone(run["planned_end_task_rot_error_rad"])

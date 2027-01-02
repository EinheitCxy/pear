"""Empty checkout navigation checks without ROS or a GPU."""

import importlib.util
import math
import unittest
from types import SimpleNamespace

import numpy as np

if any(importlib.util.find_spec(name) is None for name in ("mujoco", "hei_robot_mujoco_physics_scene", "cv2")):
    raise unittest.SkipTest("HEI simulation and RGB-D dependencies required")

from examples.hei_rebot.navigation import checkout as c


class CheckoutTest(unittest.TestCase):
    def test_entry(self):
        good = SimpleNamespace(pose=(0, 0, 0), reason=None)
        lost = SimpleNamespace(pose=None, reason="insufficient_views")
        conflict = {"conflicts": 15}
        self.assertEqual(c.entry_decision(good, lost, conflict, 0), "stop_shifted")
        self.assertEqual(c.entry_decision(lost, good, conflict, 0), "look_away_from_conflicts")
        self.assertEqual(c.entry_decision(lost, good, conflict, 2), "stop_entry")
        self.assertEqual(c.entry_decision(lost, good, {"conflicts": 14}, 0), "stop_entry")
        for pose, expected in [
            ((0.005, 0, math.tau), "accept_map"),
            ((0.004, 0.004, 0), "stop_disagreement"),
            ((0, 0, 0.006), "stop_disagreement"),
        ]:
            self.assertEqual(c.entry_decision(good, SimpleNamespace(pose=pose, reason=None), conflict, 0), expected)

    def test_goal_binding(self):
        target = [0.1, 0.2, 0]
        result = dict(receipt_id="a", target=target)
        end = dict(goal_id="a", action_id="b", status="reached", ros_status=4, error_code=0)
        row = dict(goal_id="a", target=target, reply=end)
        c.check_receipt(result, [row], target)
        for field, invalid in (("goal_id", "c"), ("action_id", "c"), ("ros_status", 6), ("error_code", 106)):
            with self.subTest(field=field), self.assertRaises(c.Interrupted):
                c.check_receipt(result, [row, dict(row, reply={**end, field: invalid})], target)
        with self.assertRaises(c.Interrupted):
            c.check_receipt(result, [dict(row, target=[0, 0, 0])], target)

    def test_unknown_space_and_boundary_limit_turn(self):
        grid = SimpleNamespace(
            _ros_resolution=None, resolution=1, width=3, height=3, origin=(0, 0), _grid=np.zeros((3, 3))
        )
        grid._grid[1, 1] = -1
        np.testing.assert_allclose(c.surrounding_free(grid, [(0.8, 1.5), (0.1, 1.5)]), [0.2, 0.1])

    def test_insufficient_table_points_stop(self):
        with self.assertRaisesRegex(c.Interrupted, "steel_plane_sparse"):
            c._nav_steel(np.empty((0, 3)), (0, 0, 0))

import unittest

from tasks.dynamic_grasping.contract import M2_CASES, SOURCES, GraspCommand, unsupported


class GraspContract(unittest.TestCase):
    def test_closed_gripper_is_not_success(self):
        self.assertFalse(GraspCommand(0.0, 0.02, True, None).success)
        self.assertFalse(GraspCommand(0.0, 0.02, True, False).success)
        self.assertTrue(GraspCommand(0.0, 0.02, True, True).success)

    def test_reuse_inventory_names_real_entry_points(self):
        self.assertEqual(SOURCES["coarse_to_fine_keypoints"]["service"], "/detect_keypoints")
        self.assertEqual(SOURCES["line_state_check"]["disposition"], "reuse")
        self.assertIn("eye-to-hand", SOURCES["coarse_to_fine_keypoints"]["condition"])
        self.assertEqual(unsupported("wrist_eye_in_hand_tracking")["status"], "unsupported")
        self.assertEqual([case["id"] for case in M2_CASES], ["A", "B", "C", "D", "E"])

"""Current-attempt placement qualification through real MuJoCo contacts."""

import json
import unittest
from typing import ClassVar

import mujoco
import numpy as np

from abc_sim.task_eval.ball_tray import PLACEMENT_QUALIFICATION_REVISION
from tests.test_ball_tray_window import (
    AWAY,
    HANDLE_Y,
    LOW_Z,
    REST_Z,
    UP_Z,
    _BallTrayHarness,
)


class BallTrayPlacementTest(_BallTrayHarness, unittest.TestCase):
    weights: ClassVar[dict[str, float]] = {}

    def setUp(self):
        super().setUp()
        self.use_evaluator(hold_window_s=None)

    def pose(self, t, z, *, tilt=0.0, held=True):
        """Place the tray, ball and hands in a common rotated tray frame."""
        angle = np.deg2rad(tilt)
        rotation = np.array(
            [
                [np.cos(angle), 0, np.sin(angle)],
                [0, 1, 0],
                [-np.sin(angle), 0, np.cos(angle)],
            ]
        )
        origin = np.array([0, 0, z])
        self.put("ball_tray_joint", origin)
        address = int(self.model.joint("ball_tray_joint").qposadr[0])
        self.data.qpos[address + 3 : address + 7] = [np.cos(angle / 2), 0, np.sin(angle / 2), 0]
        self.put("ball_tray_ball_joint", origin + rotation @ [0, 0, 0.019])
        self.put("left_finger_joint", origin + rotation @ [0, HANDLE_Y, 0.02] if held else AWAY)
        self.put("right_finger_joint", origin + rotation @ [0, -HANDLE_Y, 0.02] if held else [-1, -1, 0.5])
        self.data.time = t
        mujoco.mj_forward(self.model, self.data)
        self.evaluator.after_physics_step(self.model, self.data)
        return self.evaluator.evaluate_model_data(self.model, self.data)

    def test_safe_edge_contact_above_lift_threshold_preserves_hold(self):
        self.hold(1, 8)
        edge = self.pose(8.2, REST_Z + 0.06, tilt=25)
        for key in ("lifted", "tray_table_contact", "ball_tray_supported", "both_handles_gripped"):
            self.assertTrue(edge.metrics[key][0], key)
        self.assertFalse(edge.metrics["valid_hold"][0])
        self.assertTrue(edge.metrics["placement_qualified"][0])
        # Release after genuine gripped edge contact, then lower to flat support.
        self.pose(8.5, REST_Z + 0.06, tilt=25, held=False)
        self.pose(8.7, REST_Z, held=False)
        self.assertFalse(self.pose(9.699, REST_Z, held=False).scalar_success())
        done = self.pose(9.7, REST_Z, held=False)
        self.assertEqual(self.score(done), (True, 1.0))
        self.assertFalse(done.metrics["rough_placement"][0])

    def test_safe_regrasp_survives_grace_and_threshold_crossings(self):
        self.hold(1, 8)
        self.sample(8.2, LOW_Z, held=False)
        gap = self.sample(8.5, REST_Z + 0.06, held=False)
        self.assertFalse(gap.metrics["handles_held"][0])
        self.assertTrue(gap.metrics["placement_qualified"][0])
        self.sample(8.6, LOW_Z)
        self.sample(8.8, REST_Z)
        self.assertEqual(self.score(self.sample(9.8, REST_Z, held=False)), (True, 1.0))

    def test_unqualified_grip_gap_does_not_join_two_short_holds(self):
        self.hold(1, 5)
        self.sample(5.2, UP_Z, held=False)
        self.hold(5.5, 9.5)
        self.place(10.1)
        done = self.sample(11.2, REST_Z)
        self.assertFalse(done.scalar_success())
        self.assertEqual(done.metrics["best_continuous_hold_s"][0], 4.0)
        self.assertFalse(done.metrics["placement_qualified"][0])

    def test_safe_but_short_hold_and_edge_descent_never_qualify(self):
        self.hold(1, 7.5)
        self.pose(7.7, REST_Z + 0.06, tilt=25)
        self.pose(8, REST_Z)
        done = self.pose(9.1, REST_Z)
        self.assertFalse(done.scalar_success())
        self.assertEqual(done.metrics["placement_credit"][0], 0)
        self.assertEqual(done.metrics["best_continuous_hold_s"][0], 6.5)

    def test_no_hidden_lowering_deadline_for_sampled_at_least_prompt(self):
        self.hold(1, 8)
        self.sample(8.1, LOW_Z)
        self.sample(20, LOW_Z)
        self.sample(20.1, REST_Z)
        done = self.sample(21.2, REST_Z)
        self.assertEqual(self.score(done), (True, 1.0))
        self.assertEqual(done.metrics["overtime_s"][0], 0)

    def test_explicit_lowering_cap_survives_grip_gap_without_clock_restart(self):
        self.use_evaluator(hold_window_s=None, max_lowering_s=5)
        self.hold(1, 8)
        self.sample(8.1, LOW_Z)
        self.sample(12, LOW_Z, held=False)
        self.sample(13.2, LOW_Z)
        self.sample(13.3, REST_Z)
        done = self.sample(14.4, REST_Z)
        self.assertFalse(done.scalar_success())
        self.assertEqual(done.metrics["placement_credit"][0], 0)

    def test_window_mode_keeps_default_five_second_lowering_cap(self):
        self.use_evaluator(hold_window_s=(7, 12))
        self.assertEqual(self.evaluator.max_lowering_s, 5.0)
        self.hold(1, 8)
        self.sample(8.1, LOW_Z)
        self.sample(13.2, REST_Z)
        done = self.sample(14.3, REST_Z)
        self.assertFalse(done.scalar_success())
        self.assertAlmostEqual(done.metrics["overtime_s"][0], 0.2)

    def test_explicit_cap_excludes_proven_settling_interval(self):
        self.use_evaluator(hold_window_s=None, max_lowering_s=5)
        self.hold(1, 8)
        self.sample(8.1, LOW_Z)
        self.sample(13, REST_Z)
        self.assertEqual(self.score(self.sample(14.1, REST_Z)), (True, 1.0))

    def test_lowering_cap_rejects_invalid_values(self):
        for cap in (0, -1, np.nan, np.inf):
            with self.subTest(cap=cap), self.assertRaises(ValueError):
                self.use_evaluator(max_lowering_s=cap)

    def test_loss_or_forbidden_contact_revokes_qualified_descent_and_settle(self):
        cases = (
            {"ball_inside": False},
            {"touch_ball": True},
            {"ball_height": 0.1},  # unsupported beyond support grace
            {"ball_height": -0.02},  # below floor
        )
        for during_settle in (False, True):
            for kwargs in cases:
                with self.subTest(during_settle=during_settle, **kwargs):
                    self.use_evaluator(hold_window_s=None)
                    self.hold(1, 8)
                    self.sample(8.2, LOW_Z)
                    if during_settle:
                        self.sample(8.3, REST_Z)
                    z = REST_Z if during_settle else LOW_Z
                    invalid = self.sample(8.6, z, **kwargs)
                    self.assertFalse(invalid.metrics["placement_qualified"][0])
                    self.sample(8.7, REST_Z)
                    done = self.sample(9.8, REST_Z)
                    self.assertFalse(done.scalar_success())
                    self.assertEqual(done.metrics["placement_credit"][0], 0)
                    self.assertTrue(done.metrics["ball_lost_after_hold"][0])

    def test_full_relift_needs_another_complete_continuous_hold(self):
        self.hold(1, 8)
        self.place(8.6)
        relift = self.sample(9, UP_Z)
        self.assertFalse(relift.metrics["placement_qualified"][0])
        self.hold(9.5, 15.5)
        self.assertFalse(self.sample(15.999, UP_Z).metrics["placement_qualified"][0])
        reached = self.sample(16, UP_Z)
        self.assertTrue(reached.metrics["placement_qualified"][0])
        self.place(16.6)
        self.assertEqual(self.score(self.sample(17.7, REST_Z)), (True, 1.0))

    def test_ball_loss_requires_new_hold_but_allows_safe_retry(self):
        self.hold(1, 8)
        self.sample(8.2, LOW_Z, ball_inside=False)
        self.hold(8.5, 15.5)
        self.place(16.1)
        self.assertEqual(self.score(self.sample(17.2, REST_Z)), (True, 1.0))

    def test_ungripped_first_touchdown_still_fails(self):
        self.hold(1, 8)
        self.sample(8.2, LOW_Z, held=False)
        self.sample(8.5, REST_Z, held=False)
        done = self.sample(9.6, REST_Z, held=False)
        self.assertFalse(done.scalar_success())
        self.assertTrue(done.metrics["rough_placement"][0])

    def test_revision_and_weights_are_reported_without_changing_credit(self):
        done = self.hold(1, 8)
        info = done.to_info(squeeze=True)
        self.assertEqual(info["placement_qualification_revision"], PLACEMENT_QUALIFICATION_REVISION)
        self.assertEqual(
            (
                self.evaluator.lift_reward,
                self.evaluator.hold_reward,
                self.evaluator.lowering_reward,
                self.evaluator.placement_reward,
            ),
            (0.1, 0.5, 0.15, 0.25),
        )
        self.assertEqual(json.loads(json.dumps(info, allow_nan=False)), info)


if __name__ == "__main__":
    unittest.main()

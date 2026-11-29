"""Native contacts exercise retained sweep milestones and transport provenance."""

from __future__ import annotations

import unittest
from itertools import permutations
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
from abc_sim.task_eval.sweep import SweepAwayEvaluator

R = 0.01
PAN = np.array([0.3, 0.0, 0.02])
BIN_POINT = np.array([0.7, 0.0, 0.2 - 0.084 + R - 0.0001])


def scene(count=4):
    scraps = "".join(
        f'<body name="trash_{i}" pos="0 {0.1 * i} .01"><freejoint name="trash_{i}_jnt"/>'
        '<geom type="sphere" size=".01" mass=".01"/></body>'
        for i in range(1, count + 1)
    )
    return f"""<mujoco><option timestep=".002"/><worldbody>
      <geom name="table_plane" type="plane" size="2 2 .1"/>
      <body name="bin_container" pos=".7 0 .2" quat=".7071067811865476 .7071067811865476 0 0" gravcomp="1">
        <freejoint name="bin_joint"/>
        <geom name="bin_floor" type="box" size=".087 .005 .087" pos="0 -.089 0" mass="1"/>
      </body>
      <body name="dustpan" pos=".3 0 .02" gravcomp="1"><freejoint name="dustpan_jnt"/>
        <geom name="pan" type="box" size=".05 .05 .005" mass="1"/>
        <geom name="dustpan_handle_grip" type="box" size=".01 .01 .02" pos="0 -.1 .02"/>
      </body>
      <body name="brush" mocap="true" pos="-1 0 .5">
        <geom name="brush_head" type="box" size=".02 .05 .005"/>
      </body>
      <body name="left_link_left_finger" mocap="true" pos="-1 -.5 .5">
        <geom name="finger" type="box" size=".005 .005 .005"/>
      </body>
      {scraps}
    </worldbody><equality><weld body1="dustpan"/><weld body1="bin_container"/></equality></mujoco>"""


def on_pan(dx=0.0):
    return PAN + [dx, 0, 0.005 + R - 0.0001]


def brushing(scrap):
    return np.asarray(scrap) + [-R - 0.02 + 0.0001, 0, 0]


class SweepStagedRewardTest(unittest.TestCase):
    def setUp(self):
        self.model = mujoco.MjModel.from_xml_string(scene())
        self.data = mujoco.MjData(self.model)
        self.poses = {f"trash_{i}_jnt": [0, 0.1 * i, R - 0.0001] for i in range(1, 5)}
        self.poses.update(
            brush=[-1, 0, 0.5],
            left_link_left_finger=[-1, -0.5, 0.5],
            dustpan_jnt=PAN,
            bin_joint=[0.7, 0, 0.2],
        )
        self.use_evaluator(2)

    def use_evaluator(self, count, **options):
        self.evaluator = SweepAwayEvaluator(model=self.model, spec=None, **options)
        self.evaluator.set_active_trash_joints([f"trash_{i}_jnt" for i in range(1, count + 1)])
        mujoco.mj_forward(self.model, self.data)
        self.evaluator.after_reset(self.model, self.data)

    def state(self, ticks=1, **poses):
        """Solve each prescribed contact pose, preserving unmodified object poses."""
        self.poses.update(poses)
        for _ in range(ticks):
            for name, xyz in self.poses.items():
                if name.endswith(("_jnt", "_joint")):
                    address = int(self.model.jnt_qposadr[self.model.joint(name).id])
                    self.data.qpos[address : address + 3] = xyz
                    self.data.qpos[address + 3 : address + 7] = self.model.qpos0[address + 3 : address + 7]
                else:
                    self.data.mocap_pos[self.model.body_mocapid[self.model.body(name).id]] = xyz
            self.data.qvel[:] = 0
            mujoco.mj_forward(self.model, self.data)
            mujoco.mj_step(self.model, self.data)
            self.evaluator.after_physics_step(self.model, self.data)
        return self.evaluator.evaluate_model_data(self.model, self.data)

    def settle(self, **poses):
        return self.state(ticks=180, **poses)

    def capture(self, index=1, dx=0.0):
        scrap = on_pan(dx)
        self.state(**{f"trash_{index}_jnt": scrap, "brush": brushing(scrap)})
        return self.settle(brush=[-1, 0, 0.5])

    def assert_reward(self, result, reward):
        self.assertAlmostEqual(result.scalar_reward(), reward, places=6)

    def test_normalization_and_no_tool_bonus(self):
        for count in (2, 3, 4):
            with self.subTest(count=count):
                self.setUp()
                self.use_evaluator(count)
                result = self.capture()
                self.assert_reward(result, 0.5 / count)
                result = self.settle(trash_1_jnt=BIN_POINT)
                self.assert_reward(result, 1.0 / count)
                self.assert_reward(self.settle(), 1.0 / count)
                self.assertFalse(result.scalar_success())

    def test_full_sweep_adds_pan_and_bin_credit(self):
        self.capture(1, -0.025)
        self.assert_reward(self.capture(2, 0.025), 0.5)
        self.assert_reward(self.settle(trash_1_jnt=BIN_POINT + [-0.025, 0, 0]), 0.75)
        complete = self.settle(trash_2_jnt=BIN_POINT + [0.025, 0, 0])
        self.assert_reward(complete, 1.0)
        self.assertTrue(complete.scalar_success())
        self.assert_reward(self.settle(trash_1_jnt=[0, 0.2, R]), 1.0)

    def test_earned_credit_survives_drops_and_hand_mistakes(self):
        self.capture()
        dropped = self.settle(trash_1_jnt=[0.1, 0, R - 0.0001])
        self.assert_reward(dropped, 0.25)
        carried = self.state(trash_2_jnt=[0, 0.3, 0.2], left_link_left_finger=[0, 0.3, 0.2149])
        self.assert_reward(carried, 0.25)
        self.assertFalse(carried.metrics["ever_failed"][0])
        self.assertFalse(carried.metrics["valid_transport_mask"][0, 0])

    def test_hand_transport_cannot_launder_an_old_pan_milestone(self):
        self.capture()
        self.state(trash_1_jnt=[0.5, 0, 0.3], left_link_left_finger=[0.5, 0, 0.3149])
        self.assert_reward(self.settle(trash_1_jnt=BIN_POINT, left_link_left_finger=[-1, -0.5, 0.5]), 0.25)
        self.assertFalse(self.evaluator._bin_earned.any())
        self.state(trash_1_jnt=[0.1, 0, R - 0.0001])
        self.assert_reward(self.capture(), 0.25)
        self.assert_reward(self.settle(trash_1_jnt=BIN_POINT), 0.5)

    def test_hand_placement_then_brush_tap_is_not_a_fresh_arrival(self):
        scrap = on_pan()
        self.state(trash_1_jnt=scrap, left_link_left_finger=scrap + [0, 0, 0.0149])
        self.settle(left_link_left_finger=[-1, -0.5, 0.5], brush=brushing(scrap))
        self.assert_reward(self.settle(brush=[-1, 0, 0.5]), 0)

    def test_dropped_scrap_requires_a_new_pan_capture_before_bin_credit(self):
        self.capture()
        self.settle(trash_1_jnt=[0.1, 0, R - 0.0001])
        self.assert_reward(self.settle(trash_1_jnt=BIN_POINT), 0.25)

    def test_contact_chains_are_order_independent(self):
        for order in permutations(range(1, 4)):
            with self.subTest(order=order):
                self.setUp()
                self.use_evaluator(3)
                points = [on_pan(-0.0199 + i * 0.0199) for i in range(3)]
                poses = {f"trash_{index}_jnt": point for index, point in zip(order, points, strict=True)}
                self.state(**poses, brush=brushing(points[0]))
                self.assert_reward(self.settle(brush=[-1, 0, 0.5]), 0.5)

    def test_inactive_scraps_earn_no_credit(self):
        self.assert_reward(self.capture(4), 0)
        self.assert_reward(self.settle(trash_4_jnt=BIN_POINT), 0)

    def test_direct_bin_insertion_without_pan_transport_earns_nothing(self):
        self.assert_reward(self.settle(trash_1_jnt=BIN_POINT), 0)

    def test_supported_bin_pile_counts_both_scraps(self):
        self.capture(1, -0.025)
        self.capture(2, 0.025)
        result = self.settle(trash_1_jnt=BIN_POINT, trash_2_jnt=BIN_POINT + [0, 0, 0.0199])
        self.assert_reward(result, 1)
        self.assertTrue(result.scalar_success())

    def test_a_loaded_pan_uses_relative_motion(self):
        self.capture()
        for name in ("dustpan_jnt", "trash_1_jnt"):
            dof = self.model.jnt_dofadr[self.model.joint(name).id]
            self.data.qvel[dof : dof + 3] = [0.2, 0, 0.1]
        mujoco.mj_forward(self.model, self.data)
        _, stable, _, _ = self.evaluator._placement(self.data)
        self.assertTrue(stable[0])
        dof = self.model.jnt_dofadr[self.model.joint("trash_1_jnt").id]
        self.data.qvel[dof] += 0.1
        mujoco.mj_forward(self.model, self.data)
        _, stable, _, _ = self.evaluator._placement(self.data)
        self.assertFalse(stable[0])

    def test_pan_and_bin_need_sustained_supported_placement(self):
        self.assert_reward(self.state(trash_1_jnt=on_pan(), brush=brushing(on_pan())), 0)
        self.assert_reward(self.settle(trash_1_jnt=[0.3, 0, 0.2], brush=[-1, 0, 0.5]), 0)
        self.assert_reward(self.capture(), 0.25)
        self.assert_reward(self.state(trash_1_jnt=BIN_POINT), 0.25)
        self.assert_reward(self.settle(trash_1_jnt=BIN_POINT + [0, 0, 0.07]), 0.25)
        self.assert_reward(self.settle(trash_1_jnt=BIN_POINT + [0.087, 0, 0]), 0.25)
        self.assert_reward(self.settle(trash_1_jnt=BIN_POINT), 0.5)

    def test_handle_underside_and_exterior_contacts_do_not_capture(self):
        for point in (PAN + [0, -0.1, 0.05], PAN + [0, 0, -0.0149], PAN + [0.0599, 0, 0]):
            with self.subTest(point=point):
                self.setUp()
                self.state(trash_1_jnt=point, brush=brushing(point))
                self.assert_reward(self.settle(brush=[-1, 0, 0.5]), 0)

    def test_valid_supported_overhang_is_allowed(self):
        self.assert_reward(self.capture(dx=0.048), 0.25)

    def test_native_reads_are_cached_and_return_detached_metrics(self):
        result = self.capture()
        baseline = result.to_info()
        for _ in range(3):
            self.assertEqual(self.evaluator.evaluate_model_data(self.model, self.data).to_info(), baseline)
        result.reward[:] = -1
        result.metrics["pan_milestone_mask"][:] = False
        self.assertEqual(self.evaluator.evaluate_model_data(self.model, self.data).to_info(), baseline)

    def test_qpos_scoring_requires_explicit_geometric_configuration(self):
        with self.assertRaisesRegex(NotImplementedError, "contact history"):
            self.evaluator.evaluate_qpos_batch(self.data.qpos[None, :])
        self.use_evaluator(2, staged_reward=False)
        self.state(trash_1_jnt=BIN_POINT)
        result = self.evaluator.evaluate_qpos_batch(self.data.qpos[None, :])
        self.assert_reward(result, 0.5)

    def test_batched_constructor_rejects_contact_history_before_backend_creation(self):
        from abc_sim.batched_env import BatchedWarpYAMEnv
        from abc_sim.task_eval.base import PhysicsObservedTaskEvaluator

        self.assertIsInstance(self.evaluator, PhysicsObservedTaskEvaluator)
        base = SimpleNamespace(_task_evaluator=self.evaluator)
        with (
            patch("abc_sim.batched_env.WarpReplayRuntime") as runtime,
            patch("abc_sim.batched_env.RendererWrapper") as renderer,
            self.assertRaisesRegex(NotImplementedError, "per-step solved contact"),
        ):
            BatchedWarpYAMEnv(base, num_worlds=2, camera_height=16, camera_width=16)
        runtime.assert_not_called()
        renderer.assert_not_called()

    def test_contact_observer_rejects_duplicate_or_skipped_ticks(self):
        with self.assertRaisesRegex(ValueError, "every native physics step"):
            self.evaluator.after_physics_step(self.model, self.data)
        mujoco.mj_step(self.model, self.data)
        mujoco.mj_step(self.model, self.data)
        with self.assertRaisesRegex(ValueError, "every native physics step"):
            self.evaluator.after_physics_step(self.model, self.data)


if __name__ == "__main__":
    unittest.main()

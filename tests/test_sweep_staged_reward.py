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
      <body name="brush" pos="-1 0 .5" gravcomp="1"><freejoint name="brush_joint"/>
        <geom name="brush_head" type="box" size=".02 .05 .005"/>
        <geom name="brush_handle_grip" type="box" size=".01 .02 .01" pos="0 -.15 0"/>
      </body>
      <body name="left_link_left_finger" mocap="true" pos="-1 -.5 .5">
        <geom name="finger" type="box" size=".005 .005 .005"/>
      </body>
      <body name="left_link_right_finger" mocap="true" pos="-1 -.6 .5">
        <geom name="left_right_finger" type="box" size=".005 .005 .005"/>
      </body>
      <body name="right_link_left_finger" mocap="true" pos="-1 -.7 .5">
        <geom name="right_left_finger" type="box" size=".005 .005 .005"/>
      </body>
      <body name="right_link_right_finger" mocap="true" pos="-1 -.8 .5">
        <geom name="right_right_finger" type="box" size=".005 .005 .005"/>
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
            left_link_right_finger=[-1, -0.6, 0.5],
            right_link_left_finger=[-1, -0.7, 0.5],
            right_link_right_finger=[-1, -0.8, 0.5],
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
                if name == "brush":
                    name = "brush_joint"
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

    def robot_pickup(self, index=1):
        scrap = np.array([0.5, 0, 0.3])
        return self.state(
            ticks=3,
            **{
                f"trash_{index}_jnt": scrap,
                "left_link_left_finger": scrap - [0, 0, R + 0.005 - 0.0001],
                "brush": [-1, 0, 0.5],
            },
        )

    def assert_reward(self, result, reward):
        self.assertAlmostEqual(result.scalar_reward(), reward, places=6)

    def fingers_away(self):
        return {
            f"{arm}_link_{finger}_finger": [-1, -0.5 - 0.1 * index, 0.5]
            for index, (arm, finger) in enumerate(
                (("left", "left"), ("left", "right"), ("right", "left"), ("right", "right"))
            )
        }

    def pinch_poses(self, tool, hand="left"):
        poses = self.fingers_away()
        if tool == "brush":
            poses["brush"] = [0.1, -0.35, 0.3]
            center = np.asarray(poses["brush"]) + [0, -0.15, 0]
        else:
            center = PAN + [0, -0.1, 0.02]
        poses[f"{hand}_link_left_finger"] = center - [0.0149, 0, 0]
        poses[f"{hand}_link_right_finger"] = center + [0.0149, 0, 0]
        return poses

    def test_each_handle_can_be_pinched_by_either_hand(self):
        for index, tool in enumerate(("brush", "dustpan")):
            for hand in ("left", "right"):
                with self.subTest(tool=tool, hand=hand):
                    self.setUp()
                    result = self.state(**self.pinch_poses(tool, hand))
                    self.assert_reward(result, 0.1)
                    expected = [[index == 0, index == 1]]
                    self.assertEqual(result.metrics["tools_grasped"].tolist(), expected)
                    self.assertEqual(result.metrics["tool_handles"], ["brush_handle_grip", "dustpan_handle_grip"])
                    self.assertFalse(result.scalar_success())

    def test_one_finger_or_split_hands_earn_no_tool_credit(self):
        for tool in ("brush", "dustpan"):
            for mode in ("one_finger", "split_hands", "sequential_fingers"):
                with self.subTest(tool=tool, mode=mode):
                    self.setUp()
                    poses = self.pinch_poses(tool)
                    right = poses["left_link_right_finger"]
                    poses["left_link_right_finger"] = self.fingers_away()["left_link_right_finger"]
                    if mode == "split_hands":
                        poses["right_link_right_finger"] = right
                    self.assert_reward(self.state(**poses), 0)
                    if mode == "sequential_fingers":
                        poses["left_link_left_finger"] = self.fingers_away()["left_link_left_finger"]
                        poses["left_link_right_finger"] = right
                        self.assert_reward(self.state(**poses), 0)

    def test_pinching_tool_heads_earns_no_handle_credit(self):
        for tool in ("brush", "dustpan"):
            with self.subTest(tool=tool):
                self.setUp()
                poses = self.pinch_poses(tool)
                center = np.asarray(poses["brush"]) if tool == "brush" else PAN
                offset = 0.0249 if tool == "brush" else 0.0549
                poses["left_link_left_finger"] = center - [offset, 0, 0]
                poses["left_link_right_finger"] = center + [offset, 0, 0]
                self.assert_reward(self.state(**poses), 0)
                self.assertFalse(self.evaluator._tools_grasped.any())

    def test_tool_credit_survives_release_and_cannot_be_farmed(self):
        self.assert_reward(self.state(**self.pinch_poses("brush")), 0.1)
        for hand in ("right", "left", "right"):
            self.assert_reward(self.state(**self.fingers_away()), 0.1)
            self.assert_reward(self.state(**self.pinch_poses("brush", hand)), 0.1)
        self.assert_reward(self.state(**self.pinch_poses("dustpan")), 0.2)
        for tool in ("brush", "dustpan"):
            self.assert_reward(self.state(**self.pinch_poses(tool, "right")), 0.2)
        result = self.state(**self.fingers_away())
        self.assert_reward(result, 0.2)
        result.metrics["tools_grasped"][:] = False
        self.assertTrue(self.evaluator.evaluate_model_data(self.model, self.data).metrics["tools_grasped"].all())

    def test_tools_and_all_scrap_milestones_total_one(self):
        self.state(**self.pinch_poses("brush"))
        self.assert_reward(self.state(**self.pinch_poses("dustpan", "right")), 0.2)
        self.state(**self.fingers_away())
        self.capture(1, -0.025)
        self.assert_reward(self.capture(2, 0.025), 0.6)
        self.settle(trash_1_jnt=BIN_POINT + [-0.025, 0, 0])
        complete = self.settle(trash_2_jnt=BIN_POINT + [0.025, 0, 0])
        self.assert_reward(complete, 1)
        self.assertTrue(complete.scalar_success())
        self.assert_reward(self.state(**self.pinch_poses("brush", "right")), 1)
        self.assert_reward(self.settle(**self.fingers_away()), 1)

    def test_reset_clears_tool_credit_and_cached_reads_do_not_award_it(self):
        self.state(**self.pinch_poses("brush"))
        self.assert_reward(self.state(**self.pinch_poses("dustpan")), 0.2)
        self.state(**self.fingers_away())
        self.evaluator.reset()
        self.evaluator.set_active_trash_joints(["trash_1_jnt", "trash_2_jnt"])
        self.evaluator.after_reset(self.model, self.data)
        poses = self.pinch_poses("dustpan")
        for name, xyz in poses.items():
            self.data.mocap_pos[self.model.body_mocapid[self.model.body(name).id]] = xyz
        mujoco.mj_forward(self.model, self.data)
        for _ in range(3):
            result = self.evaluator.evaluate_model_data(self.model, self.data)
            self.assert_reward(result, 0)
            self.assertFalse(result.metrics["tools_grasped"].any())
        self.assert_reward(self.state(**self.pinch_poses("dustpan")), 0.1)

    def test_terminal_deposit_retains_prior_tool_credit_and_preempts_new_grasp(self):
        self.assert_reward(self.state(**self.pinch_poses("brush")), 0.1)
        self.state(**self.fingers_away())
        self.capture()
        self.assert_reward(self.settle(trash_1_jnt=BIN_POINT + [0.025, 0, 0]), 0.5)
        self.robot_pickup(2)
        poses = self.pinch_poses("dustpan")
        poses["trash_2_jnt"] = BIN_POINT - [0.025, 0, 0]
        result = self.state(**poses)
        self.assertTrue(result.metrics["task_terminated"][0])
        self.assert_reward(result, 0.5)
        self.assertEqual(result.metrics["tools_grasped"].tolist(), [[True, False]])
        baseline = result.to_info()
        self.assert_reward(self.settle(**self.pinch_poses("dustpan", "right")), 0.5)
        self.assertEqual(self.evaluator.evaluate_model_data(self.model, self.data).to_info(), baseline)

    def test_scrap_normalization_without_tool_grasps(self):
        for count in (2, 3, 4):
            with self.subTest(count=count):
                self.setUp()
                self.use_evaluator(count)
                result = self.capture()
                self.assert_reward(result, 0.4 / count)
                result = self.settle(trash_1_jnt=BIN_POINT)
                self.assert_reward(result, 0.8 / count)
                self.assert_reward(self.settle(), 0.8 / count)
                self.assertFalse(result.scalar_success())

    def test_full_sweep_adds_pan_and_bin_credit(self):
        self.capture(1, -0.025)
        self.assert_reward(self.capture(2, 0.025), 0.4)
        self.assert_reward(self.settle(trash_1_jnt=BIN_POINT + [-0.025, 0, 0]), 0.6)
        complete = self.settle(trash_2_jnt=BIN_POINT + [0.025, 0, 0])
        self.assert_reward(complete, 0.8)
        self.assertTrue(complete.scalar_success())
        self.assert_reward(self.settle(trash_1_jnt=[0, 0.2, R]), 0.8)

    def test_earned_credit_survives_drops_and_hand_mistakes(self):
        self.capture()
        dropped = self.settle(trash_1_jnt=[0.1, 0, R - 0.0001])
        self.assert_reward(dropped, 0.2)
        carried = self.state(trash_2_jnt=[0, 0.3, 0.2], left_link_left_finger=[0, 0.3, 0.2149])
        self.assert_reward(carried, 0.2)
        self.assertFalse(carried.metrics["ever_failed"][0])
        self.assertFalse(carried.metrics["valid_transport_mask"][0, 0])

    def test_hand_transport_cannot_launder_an_old_pan_milestone(self):
        self.capture()
        self.state(trash_1_jnt=[0.5, 0, 0.3], left_link_left_finger=[0.5, 0, 0.3149])
        self.assert_reward(self.settle(trash_1_jnt=BIN_POINT, left_link_left_finger=[-1, -0.5, 0.5]), 0.2)
        self.assertFalse(self.evaluator._bin_earned.any())
        self.state(trash_1_jnt=[0.1, 0, R - 0.0001])
        self.assert_reward(self.capture(), 0.2)
        self.assert_reward(self.settle(trash_1_jnt=BIN_POINT), 0.4)

    def test_hand_placement_then_brush_tap_is_not_a_fresh_arrival(self):
        scrap = on_pan()
        self.state(trash_1_jnt=scrap, left_link_left_finger=scrap + [0, 0, 0.0149])
        self.settle(left_link_left_finger=[-1, -0.5, 0.5], brush=brushing(scrap))
        self.assert_reward(self.settle(brush=[-1, 0, 0.5]), 0)

    def test_dropped_scrap_requires_a_new_pan_capture_before_bin_credit(self):
        self.capture()
        self.settle(trash_1_jnt=[0.1, 0, R - 0.0001])
        self.assert_reward(self.settle(trash_1_jnt=BIN_POINT), 0.2)

    def test_contact_chains_are_order_independent(self):
        for order in permutations(range(1, 4)):
            with self.subTest(order=order):
                self.setUp()
                self.use_evaluator(3)
                points = [on_pan(-0.0199 + i * 0.0199) for i in range(3)]
                poses = {f"trash_{index}_jnt": point for index, point in zip(order, points, strict=True)}
                self.state(**poses, brush=brushing(points[0]))
                self.assert_reward(self.settle(brush=[-1, 0, 0.5]), 0.4)

    def test_inactive_scraps_earn_no_credit(self):
        self.assert_reward(self.capture(4), 0)
        self.assert_reward(self.settle(trash_4_jnt=BIN_POINT), 0)

    def test_direct_bin_insertion_without_pan_transport_earns_nothing(self):
        self.assert_reward(self.settle(trash_1_jnt=BIN_POINT), 0)

    def test_direct_robot_deposit_terminates_and_retains_prior_reward(self):
        self.assert_reward(self.capture(), 0.2)
        self.assert_reward(self.settle(trash_1_jnt=BIN_POINT + [0.025, 0, 0]), 0.4)
        carried = self.robot_pickup(2)
        self.assert_reward(carried, 0.4)
        self.assertFalse(carried.metrics.get("task_terminated", [False])[0])
        terminal = self.state(trash_2_jnt=BIN_POINT - [0.025, 0, 0], left_link_left_finger=[-1, -0.5, 0.5])
        self.assertTrue(terminal.metrics.get("task_terminated", [False])[0])
        self.assertTrue(terminal.metrics["ever_failed"][0])
        self.assertFalse(terminal.scalar_success())
        self.assert_reward(terminal, 0.4)
        self.assertEqual(terminal.metrics["bin_milestone_mask"].tolist(), [[True, False, False, False]])
        info = terminal.to_info(squeeze=True)
        self.assertIs(info["task_terminated"], True)
        self.assertIs(info["success"], False)
        self.assertAlmostEqual(info["reward"], 0.4)
        self.assertEqual(info["terminal_reason"], "direct_robot_bin_deposit")
        self.assertEqual(info["direct_robot_bin_mask"], [False, True, False, False])
        self.assertEqual(info["trash_in_bin_mask"], [True, True, False, False])
        self.assertEqual(info["num_scraps_in_bin"], 2)
        # Later contacts, verifier reads, and caller mutations cannot alter the terminal reward.
        terminal.reward[:] = -1
        terminal.metrics["task_terminated"][:] = False
        self.settle(trash_1_jnt=BIN_POINT + [0.025, 0, 0])
        for _ in range(3):
            self.assertEqual(
                self.evaluator.evaluate_model_data(self.model, self.data).to_info(squeeze=True),
                info,
            )

    def test_hand_pickup_after_pan_capture_cannot_earn_bin_credit(self):
        self.assert_reward(self.capture(), 0.2)
        self.robot_pickup()
        result = self.state(trash_1_jnt=BIN_POINT, left_link_left_finger=[-1, -0.5, 0.5])
        self.assertTrue(result.metrics["task_terminated"][0])
        self.assert_reward(result, 0.2)
        self.assertFalse(result.scalar_success())

    def test_robot_pickup_brief_pan_brushing_cannot_wash_transport_history(self):
        self.robot_pickup()
        self.state(
            trash_1_jnt=on_pan(),
            left_link_left_finger=[-1, -0.5, 0.5],
            brush=brushing(on_pan()),
        )
        result = self.state(trash_1_jnt=BIN_POINT, brush=[-1, 0, 0.5])
        self.assertTrue(result.metrics["task_terminated"][0])
        self.assert_reward(result, 0)

    def test_robot_pickup_allows_a_fresh_sustained_brush_pan_capture(self):
        self.robot_pickup()
        self.state(
            trash_1_jnt=[0.1, 0, R - 0.0001],
            left_link_left_finger=[-1, -0.5, 0.5],
        )
        self.assert_reward(self.capture(), 0.2)
        result = self.settle(trash_1_jnt=BIN_POINT)
        self.assert_reward(result, 0.4)
        self.assertFalse(result.metrics["task_terminated"][0])

    def test_incidental_supported_hand_touch_does_not_latch_robot_transport(self):
        for point in ([0.1, 0, R - 0.0001], on_pan()):
            with self.subTest(point=point):
                self.setUp()
                touched = self.state(
                    trash_1_jnt=point,
                    left_link_left_finger=np.asarray(point) + [0, 0, R + 0.005 - 0.0001],
                )
                self.assertFalse(touched.metrics["robot_transport_mask"].any())
                self.assertFalse(touched.metrics["task_terminated"][0])
                self.state(
                    trash_1_jnt=[0.1, 0, R - 0.0001],
                    left_link_left_finger=[-1, -0.5, 0.5],
                )
                self.capture()
                result = self.settle(trash_1_jnt=BIN_POINT)
                self.assert_reward(result, 0.4)
                self.assertFalse(result.metrics["task_terminated"][0])

    def test_pickup_and_unsupported_bin_hover_do_not_terminate(self):
        picked = self.robot_pickup()
        self.assertTrue(picked.metrics["robot_transport_mask"][0, 0])
        self.assertFalse(picked.metrics["task_terminated"][0])
        result = self.state(
            trash_1_jnt=BIN_POINT + [0, 0, 0.06],
            left_link_left_finger=[-1, -0.5, 0.5],
        )
        self.assertFalse(result.metrics["task_terminated"][0])
        self.assert_reward(result, 0)

    def test_inactive_scrap_direct_deposit_does_not_terminate(self):
        self.robot_pickup(4)
        result = self.state(trash_4_jnt=BIN_POINT, left_link_left_finger=[-1, -0.5, 0.5])
        self.assertFalse(result.metrics["task_terminated"][0])
        self.assert_reward(result, 0)

    def test_reset_clears_direct_deposit_terminal_history(self):
        self.robot_pickup()
        result = self.state(trash_1_jnt=BIN_POINT, left_link_left_finger=[-1, -0.5, 0.5])
        self.assertTrue(result.metrics["task_terminated"][0])
        self.evaluator.reset()
        self.evaluator.set_active_trash_joints(["trash_1_jnt", "trash_2_jnt"])
        self.evaluator.after_reset(self.model, self.data)
        result = self.evaluator.evaluate_model_data(self.model, self.data)
        self.assertFalse(result.metrics["task_terminated"][0])
        self.assertFalse(result.metrics["robot_transport_mask"].any())
        self.assert_reward(result, 0)

    def test_supported_bin_pile_counts_both_scraps(self):
        self.capture(1, -0.025)
        self.capture(2, 0.025)
        result = self.settle(trash_1_jnt=BIN_POINT, trash_2_jnt=BIN_POINT + [0, 0, 0.0199])
        self.assert_reward(result, 0.8)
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
        self.assert_reward(self.capture(), 0.2)
        self.assert_reward(self.state(trash_1_jnt=BIN_POINT), 0.2)
        self.assert_reward(self.settle(trash_1_jnt=BIN_POINT + [0, 0, 0.07]), 0.2)
        self.assert_reward(self.settle(trash_1_jnt=BIN_POINT + [0.087, 0, 0]), 0.2)
        self.assert_reward(self.settle(trash_1_jnt=BIN_POINT), 0.4)

    def test_handle_underside_and_exterior_contacts_do_not_capture(self):
        for point in (PAN + [0, -0.1, 0.05], PAN + [0, 0, -0.0149], PAN + [0.0599, 0, 0]):
            with self.subTest(point=point):
                self.setUp()
                self.state(trash_1_jnt=point, brush=brushing(point))
                self.assert_reward(self.settle(brush=[-1, 0, 0.5]), 0)

    def test_valid_supported_overhang_is_allowed(self):
        self.assert_reward(self.capture(dx=0.048), 0.2)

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
        self.assert_reward(self.state(**self.pinch_poses("brush")), 0)
        self.assert_reward(self.state(**self.pinch_poses("dustpan")), 0)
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

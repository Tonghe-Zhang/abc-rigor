"""Sweep staged reward: tools by the handle, scraps brushed onto the dustpan, then dumped into the bin."""

from __future__ import annotations

import unittest
from itertools import permutations
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np

from abc_sim.task_eval.sweep import SweepAwayEvaluator

R = 0.01  # scrap radius
PAN = np.array([0.3, 0.0, 0.0])  # dustpan body; its pan top is at z = 0.01
BIN_POINT = [1.0, 1.017, 0.1]  # centre of the bin interior (fallback bounds, identity pose)
AWAY = {
    "brush_jnt": [-0.5, 0.5, 0.2],
    "trash_1_jnt": [0.0, -0.3, R],
    "trash_2_jnt": [0.0, 0.3, R],
    "left_finger_jnt": [-0.6, -0.6, 0.3],
    "right_finger_jnt": [-0.6, -0.7, 0.3],
}

XML = """
<mujoco><worldbody>
  <geom name="table_plane" type="plane" size="1 1 .1"/>
  <body name="bin_container" pos="1 1 .1"><freejoint name="bin_joint"/><geom type="box" size=".05 .05 .05"/></body>
  <body name="dustpan" pos=".3 0 0"><freejoint name="dustpan_jnt"/>
    <geom name="pan" type="box" size=".05 .05 .005" pos="0 0 .005"/>
    <geom name="dustpan_handle_grip" type="box" size=".01 .01 .03" pos="0 -.1 .04"/></body>
  <body name="brush" pos="-.5 .5 .2"><freejoint name="brush_jnt"/>
    <geom name="brush_head" type="box" size=".02 .05 .02"/>
    <geom name="brush_handle_grip" type="box" size=".01 .03 .01" pos="0 .15 0"/></body>
  <body name="trash_1" pos="0 -.3 .01"><freejoint name="trash_1_jnt"/><geom type="sphere" size=".01" mass=".01"/></body>
  <body name="trash_2" pos="0 .3 .01"><freejoint name="trash_2_jnt"/><geom type="sphere" size=".01" mass=".01"/></body>
  <body name="left_link_left_finger" pos="-.6 -.6 .3"><freejoint name="left_finger_jnt"/>
    <geom type="box" size=".005 .005 .005"/></body>
  <body name="left_link_right_finger" pos="-.6 -.7 .3"><freejoint name="right_finger_jnt"/>
    <geom type="box" size=".005 .005 .005"/></body>
</worldbody></mujoco>
"""


def on_pan(dx=0.0):
    return [PAN[0] + dx, PAN[1], 0.01 + R - 0.001]


def brushing(scrap):
    """Brush pose whose head touches ``scrap`` from the -x side."""
    return [scrap[0] - R - 0.02 + 0.001, scrap[1], scrap[2]]


def pinching(handle):
    """Left and right finger poses squeezing a 2 cm wide handle from both sides."""
    return [handle[0] - 0.014, handle[1], handle[2]], [handle[0] + 0.014, handle[1], handle[2]]


class SweepStagedRewardTest(unittest.TestCase):
    def setUp(self):
        self.model = mujoco.MjModel.from_xml_string(XML)
        self.data = mujoco.MjData(self.model)
        self.use_evaluator()

    def use_evaluator(self, **options):
        self.evaluator = SweepAwayEvaluator(model=self.model, spec=None, **options)
        self.evaluator.set_active_trash_joints(["trash_1_jnt", "trash_2_jnt"])
        mujoco.mj_forward(self.model, self.data)
        self.evaluator.after_reset(self.model, self.data)

    def state(self, **poses):
        for joint, xyz in {**AWAY, **poses}.items():
            address = int(self.model.jnt_qposadr[self.model.joint(joint).id])
            self.data.qpos[address : address + 3] = xyz
        self.data.qvel[:] = 0
        mujoco.mj_step(self.model, self.data)
        self.evaluator.after_physics_step(self.model, self.data)
        return self.evaluator.evaluate_model_data(self.model, self.data)

    @staticmethod
    def score(result):
        return result.scalar_success(), round(float(result.reward[0]), 4)

    def grasp_tools(self):
        brush_handle = np.add(AWAY["brush_jnt"], [0, 0.15, 0])
        left, right = pinching(brush_handle)
        self.assertEqual(self.score(self.state(left_finger_jnt=left, right_finger_jnt=right)), (False, 0.1))
        dustpan_handle = PAN + [0, -0.1, 0.04]
        left, right = pinching(dustpan_handle)
        self.assertEqual(self.score(self.state(left_finger_jnt=left, right_finger_jnt=right)), (False, 0.2))

    def test_one_finger_on_a_handle_is_not_a_grasp(self):
        left, _ = pinching(np.add(AWAY["brush_jnt"], [0, 0.15, 0]))
        result = self.state(left_finger_jnt=left)
        self.assertEqual(self.score(result), (False, 0.0))
        self.assertFalse(result.metrics["tools_grasped"].any())

    def test_full_sweep_reaches_one(self):
        self.grasp_tools()
        for joint, dx in (("trash_1_jnt", -0.02), ("trash_2_jnt", 0.02)):
            scrap = on_pan(dx)
            self.state(**{joint: scrap, "brush_jnt": brushing(scrap)})
        on_dustpan = self.state(trash_1_jnt=on_pan(-0.02), trash_2_jnt=on_pan(0.02))
        self.assertEqual(int(on_dustpan.metrics["num_brushed_scraps_on_dustpan"][0]), 2)
        self.assertEqual(self.score(on_dustpan), (False, round(0.2 + 0.3, 4)))
        one_in = self.state(trash_1_jnt=BIN_POINT, trash_2_jnt=on_pan(0.02))
        self.assertEqual(self.score(one_in), (False, round(0.2 + (0.8 + 0.3) / 2, 4)))
        self.assertEqual(self.score(self.state(trash_1_jnt=BIN_POINT, trash_2_jnt=BIN_POINT)), (True, 1.0))

    def test_pinching_any_tool_collider_is_a_grasp(self):
        # Experts hold the brush by its unnamed handle meshes, not only the named grip box.
        left, right = pinching(np.asarray(AWAY["brush_jnt"]))  # the brush head
        result = self.state(left_finger_jnt=left, right_finger_jnt=right)
        self.assertEqual(result.metrics["tools_grasped"][0].tolist(), [True, False])
        self.assertEqual(self.score(result), (False, 0.1))

    def test_a_scrap_scooped_by_the_dustpan_counts_as_swept(self):
        # Nothing pushed the scrap: the moving dustpan slid under it.
        result = self.state(trash_1_jnt=on_pan())
        self.assertEqual(int(result.metrics["num_brushed_scraps_on_dustpan"][0]), 1)
        self.assertEqual(self.score(result), (False, 0.15))
        self.assertEqual(int(self.state(trash_1_jnt=BIN_POINT).metrics["num_brushed_scraps_in_bin"][0]), 1)

    def test_a_carried_scrap_costs_its_penalty_but_keeps_other_credit(self):
        self.grasp_tools()
        airborne = [0.0, -0.3, 0.2]
        finger = [airborne[0], airborne[1], airborne[2] + R + 0.004]
        for _ in range(int(round(0.25 / self.model.opt.timestep)) + 1):
            result = self.state(trash_1_jnt=airborne, left_finger_jnt=finger)
        self.assertEqual(result.metrics["carried_scraps"][0], ["trash_1"])
        self.assertFalse(bool(result.metrics["ever_failed"][0]))
        self.assertEqual(self.score(result), (False, 0.1))  # 0.2 tools - 0.1 carry
        scrap = on_pan()
        brushed = self.state(trash_1_jnt=scrap, brush_jnt=brushing(scrap))
        self.assertEqual(int(brushed.metrics["num_brushed_scraps_on_dustpan"][0]), 0)  # disqualified for good

    def test_a_scrap_pushed_onto_the_dustpan_by_a_finger_earns_nothing(self):
        self.grasp_tools()
        scrap = on_pan()
        result = self.state(trash_1_jnt=scrap, left_finger_jnt=[scrap[0] - R - 0.004, 0, scrap[2]])
        self.assertFalse(bool(result.metrics["ever_failed"][0]))  # resting on the pan: not a carry
        self.assertEqual(self.score(result), (False, 0.2))
        dumped = self.state(trash_1_jnt=BIN_POINT)
        self.assertEqual(int(dumped.metrics["num_brushed_scraps_in_bin"][0]), 0)
        self.assertEqual(self.score(dumped), (False, 0.2))

    def test_a_gripper_touching_a_brushed_scrap_cancels_it_until_brushed_again(self):
        scrap = on_pan()
        self.assertEqual(self.score(self.state(trash_1_jnt=scrap, brush_jnt=brushing(scrap))), (False, 0.15))
        touched = self.state(trash_1_jnt=scrap, left_finger_jnt=[scrap[0], 0, scrap[2] + R + 0.004])
        self.assertEqual(self.score(touched), (False, 0.0))
        self.state(trash_1_jnt=[0.1, 0, R])  # off the dustpan
        self.assertEqual(self.score(self.state(trash_1_jnt=scrap, brush_jnt=brushing(scrap))), (False, 0.15))

    def test_a_scrap_pushed_by_a_brushed_scrap_counts_as_brushed(self):
        front = on_pan()
        back = [front[0] - 2 * R + 0.001, 0, front[2]]
        result = self.state(trash_1_jnt=back, trash_2_jnt=front, brush_jnt=brushing(back))
        self.assertEqual(int(result.metrics["num_brushed_scraps_on_dustpan"][0]), 2)

    def test_a_scrap_reaching_the_bin_without_the_dustpan_blocks_success(self):
        scrap = on_pan()
        self.state(trash_1_jnt=scrap, brush_jnt=brushing(scrap))
        result = self.state(trash_1_jnt=BIN_POINT, trash_2_jnt=BIN_POINT)
        self.assertEqual(int(result.metrics["num_scraps_in_bin"][0]), 2)
        self.assertEqual(self.score(result), (False, 0.4))

    def test_qpos_scoring_requires_explicit_geometric_configuration(self):
        for options in ({}, {"staged_reward": False}, {"fail_on_gripper_carry": False}):
            with self.subTest(options=options):
                self.use_evaluator(**options)
                before = self.state(trash_1_jnt=BIN_POINT).to_info()
                with self.assertRaisesRegex(NotImplementedError, "contact history"):
                    self.evaluator.evaluate_qpos_batch(self.data.qpos[None, :])
                self.assertEqual(self.evaluator.evaluate_model_data(self.model, self.data).to_info(), before)
                self.assertFalse(self.evaluator._ever_success.any())
        self.use_evaluator(staged_reward=False, fail_on_gripper_carry=False)
        self.state(trash_1_jnt=BIN_POINT)
        qpos_only = self.evaluator.evaluate_qpos_batch(np.repeat(self.data.qpos[None, :], 2, axis=0))
        self.assertFalse(qpos_only.metrics["staged_reward"])
        np.testing.assert_array_equal(qpos_only.reward, [0.5, 0.5])
        np.testing.assert_array_equal(qpos_only.success, [False, False])

    def test_native_nonstaged_reward_keeps_contact_carry_detection(self):
        self.use_evaluator(staged_reward=False)
        self.assertEqual(self.score(self.state(trash_1_jnt=BIN_POINT, trash_2_jnt=BIN_POINT)), (True, 1.0))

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

    def test_four_scrap_contact_chains_resolve_before_arrival_in_every_order(self):
        extra = "".join(
            f'<body name="trash_{i}" pos="-1 {i} .01"><freejoint name="trash_{i}_jnt"/>'
            '<geom type="sphere" size=".01" mass=".01"/></body>'
            for i in (3, 4)
        )
        self.model = mujoco.MjModel.from_xml_string(XML.replace("</worldbody>", extra + "</worldbody>"))
        joints = [f"trash_{i}_jnt" for i in range(1, 5)]
        chain = [on_pan(-0.03 + index * 0.019) for index in range(4)]
        for order in permutations(joints):
            for gripped in (False, True):
                with self.subTest(order=order, gripped=gripped):
                    self.data = mujoco.MjData(self.model)
                    self.use_evaluator()
                    self.evaluator.set_active_trash_joints(joints)
                    poses = dict(zip(order, chain))
                    poses["brush_jnt"] = brushing(chain[0])
                    if gripped:
                        poses["left_finger_jnt"] = np.add(chain[-1], [0.014, 0, 0])
                    result = self.state(**poses)
                    expected = 0 if gripped else 4
                    self.assertEqual(int(result.metrics["num_brushed_scraps_on_dustpan"][0]), expected)
                    self.assertFalse(result.metrics["ever_failed"][0])
                    baseline = result.to_info()
                    actors = self.evaluator._last_actor.copy()
                    for _ in range(3):
                        read = self.evaluator.evaluate_model_data(self.model, self.data)
                        self.assertEqual(read.to_info(), baseline)
                        np.testing.assert_array_equal(self.evaluator._last_actor, actors)
                    result.reward[:] = -1
                    result.metrics["tools_grasped"][:] = True
                    self.assertEqual(self.evaluator.evaluate_model_data(self.model, self.data).to_info(), baseline)

    def test_contact_observer_rejects_duplicate_or_skipped_ticks(self):
        with self.assertRaisesRegex(ValueError, "every native physics step"):
            self.evaluator.after_physics_step(self.model, self.data)
        mujoco.mj_step(self.model, self.data)
        mujoco.mj_step(self.model, self.data)
        with self.assertRaisesRegex(ValueError, "every native physics step"):
            self.evaluator.after_physics_step(self.model, self.data)


if __name__ == "__main__":
    unittest.main()

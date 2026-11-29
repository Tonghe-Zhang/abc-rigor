"""Mug completion requires independent, released, stable base support."""

from __future__ import annotations

import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from abc_sim.randomization.assets.mugs import _mug_build_object_block, _mug_variant_names
from abc_sim.task_eval.mugs import MugFlipUprightEvaluator


def scene(count=4, scale=1.0):
    mugs = "".join(
        f'<body name="mug_{i}" pos="{0.12 * i - 0.3} .2 {0.04 * scale}">'
        f'<freejoint name="mug_{i}_jnt"/><geom type="cylinder" size="{0.03 * scale} {0.04 * scale}" '
        f'mass=".05" friction="1 .01 .001"/></body>'
        for i in range(1, count + 1)
    )
    return f"""<mujoco><option timestep=".002"/><worldbody>
      <geom name="floor" type="plane" size="2 2 .1" pos="0 0 -.4"/>
      <geom name="table_plane" type="box" size=".5 .5 .02" pos="0 0 -.02"/>
      <body name="tray" pos="0 -.2 0">
        <geom name="tray_floor" type="box" size=".15 .12 .004" pos="0 0 .004"/>
        <geom name="tray_wall" type="box" size=".01 .12 .03" pos=".16 0 .03"/>
      </body>
      <body name="left_arm" mocap="true" pos="1 0 1">
        <geom name="robot" type="box" size=".02 .02 .02"/>
      </body>
      {mugs}
    </worldbody></mujoco>"""


class MugFlipSupportedRewardTest(unittest.TestCase):
    def build(self, count=4, scale=1.0):
        self.model = mujoco.MjModel.from_xml_string(scene(count, scale))
        self.data = mujoco.MjData(self.model)
        self.evaluator = MugFlipUprightEvaluator(model=self.model, spec=None)
        mujoco.mj_forward(self.model, self.data)
        self.evaluator.after_reset(self.model, self.data)

    def set_pose(self, index, xyz, quat=(1, 0, 0, 0)):
        joint = self.model.joint(f"mug_{index}_jnt").id
        adr = self.model.jnt_qposadr[joint]
        self.data.qpos[adr : adr + 3] = xyz
        self.data.qpos[adr + 3 : adr + 7] = quat
        self.data.qvel[:] = 0
        mujoco.mj_forward(self.model, self.data)

    def step(self, seconds=0.5):
        for _ in range(round(seconds / self.model.opt.timestep)):
            mujoco.mj_step(self.model, self.data)
            self.evaluator.after_physics_step(self.model, self.data)
        return self.evaluator.evaluate_model_data(self.model, self.data)

    def prescribed(self, index, xyz, quat=(1, 0, 0, 0), seconds=0.5):
        """Keep an invalid pose fixed while solving its actual contact forces."""
        for _ in range(round(seconds / self.model.opt.timestep)):
            self.set_pose(index, xyz, quat)
            self.step(self.model.opt.timestep)
        return self.evaluator.evaluate_model_data(self.model, self.data)

    def test_actual_active_count_and_mixed_completion(self):
        for count in range(1, 5):
            with self.subTest(count=count):
                self.build(count)
                if count > 1:
                    self.set_pose(count, [0.12 * count - 0.3, 0.2, 0.04], (0, 1, 0, 0))
                result = self.step()
                expected = 1 if count == 1 else (count - 1) / count
                self.assertAlmostEqual(result.scalar_reward(), expected)
                self.assertEqual(result.metrics["num_active_mugs"][0], count)

    def test_table_and_tray_floor_both_complete_without_relocation(self):
        self.build(2)
        self.set_pose(1, [0, -0.2, 0.048])
        result = self.step()
        self.assertAlmostEqual(result.scalar_reward(), 1)
        self.assertTrue(result.scalar_success())

    def test_real_stationary_support_scales_with_collision_geometry(self):
        for scale in (0.7, 1.0, 1.3):
            with self.subTest(scale=scale):
                self.build(1, scale)
                self.assertTrue(self.step().scalar_success())

    def test_airborne_floor_and_table_exterior_cannot_complete(self):
        for xyz in ([0, 0, 0.3], [0.7, 0, -0.36], [0.7, 0, 0.04], [0, 0, -0.1]):
            with self.subTest(xyz=xyz):
                self.build(1)
                self.assertEqual(self.prescribed(1, xyz).scalar_reward(), 0)

    def test_robot_contact_prevents_held_low_mug_completion(self):
        self.build(1)
        self.data.mocap_pos[0] = [-0.18, 0.2, 0.0997]
        result = self.prescribed(1, [-0.18, 0.2, 0.0399])
        self.assertEqual(result.scalar_reward(), 0)
        self.assertFalse(result.metrics["mug_released"][0, 0])

    def test_leaning_on_robot_does_not_count(self):
        self.build(1)
        angle = 0.25
        quat = [np.cos(angle / 2), 0, np.sin(angle / 2), 0]
        self.data.mocap_pos[0] = [-0.125, 0.2, 0.07]
        self.assertEqual(self.prescribed(1, [-0.18, 0.2, 0.046], quat).scalar_reward(), 0)

    def test_stacked_mug_does_not_count_but_independent_lower_mug_does(self):
        self.build(2)
        self.set_pose(1, [0, 0.2, 0.04])
        self.set_pose(2, [0, 0.2, 0.12])
        result = self.step()
        np.testing.assert_array_equal(
            result.metrics["mug_upright_mask"], [[True, False]], err_msg=str(result.to_info())
        )
        self.assertAlmostEqual(result.scalar_reward(), 0.5)

    def test_side_contact_with_another_mug_cannot_support_a_leaning_mug(self):
        self.build(2)
        angle = 0.25
        for _ in range(250):
            self.set_pose(1, [0, 0.2, 0.046], [np.cos(angle / 2), 0, np.sin(angle / 2), 0])
            self.set_pose(2, [0.067, 0.2, 0.04])
            result = self.step(self.model.opt.timestep)
        self.assertFalse(result.metrics["mug_upright_mask"][0, 0], result.to_info())
        self.assertGreater(
            result.metrics["mug_external_support_n"][0, 0], 0.02 * self.evaluator._weights[0], result.to_info()
        )

    def test_tray_rim_cannot_replace_the_intended_support_surface(self):
        self.build(1)
        self.assertEqual(self.prescribed(1, [0.16, -0.2, 0.0999]).scalar_reward(), 0)

    def test_transient_upright_and_cached_reads_cannot_advance_dwell(self):
        self.build(1)
        result = self.step(0.1)
        self.assertEqual(result.scalar_reward(), 0)
        baseline = result.to_info()
        for _ in range(10):
            self.assertEqual(self.evaluator.evaluate_model_data(self.model, self.data).to_info(), baseline)
        self.assertTrue(self.step(0.4).scalar_success())

    def test_continuous_slow_translation_or_rotation_cannot_finish_settling(self):
        for rotation in (False, True):
            with self.subTest(rotation=rotation):
                self.build(1)
                for tick in range(250):
                    angle = 0.0005 * tick if rotation else 0
                    x = -0.18 if rotation else -0.18 + 0.00005 * tick
                    self.set_pose(1, [x, 0.2, 0.0399], [np.cos(angle / 2), 0, 0, np.sin(angle / 2)])
                    result = self.step(self.model.opt.timestep)
                    self.assertEqual(result.scalar_reward(), 0)

    def test_later_topple_removes_only_that_mugs_current_credit(self):
        self.build(2)
        self.assertEqual(self.step().scalar_reward(), 1)
        self.set_pose(1, [-0.18, 0.2, 0.04], (0, 1, 0, 0))
        result = self.step(0.002)
        self.assertAlmostEqual(result.scalar_reward(), 0.5)
        self.assertTrue(result.metrics["ever_success"][0])

    def test_reset_and_invalid_observer_ticks(self):
        self.build(1)
        with self.assertRaisesRegex(NotImplementedError, "solved contacts"):
            self.evaluator.evaluate_qpos_batch(self.data.qpos[None, :])
        with self.assertRaisesRegex(ValueError, "every physics tick"):
            self.evaluator.after_physics_step(self.model, self.data)
        self.assertTrue(self.step().scalar_success())
        self.evaluator.reset()
        self.evaluator.after_reset(self.model, self.data)
        self.assertEqual(self.evaluator.evaluate_model_data(self.model, self.data).scalar_reward(), 0)


class MugFlipAssetSupportTest(unittest.TestCase):
    def test_all_authored_variants_have_a_valid_upright_base_at_randomization_scale_limits(self):
        for index, variant in enumerate(_mug_variant_names("mug_flip")):
            scale = (0.9, 1.1)[index % 2]
            with self.subTest(variant=variant, scale=scale):
                assets, imported = _mug_build_object_block(
                    task_name="mug_flip",
                    variant_name=variant,
                    instance_index=1,
                    scale_factor=scale,
                    joint_name="mug_1_jnt",
                )
                root = ET.fromstring(
                    '<mujoco><option timestep=".002"/><asset/><worldbody>'
                    '<geom name="table_plane" type="box" size=".5 .5 .02" pos="0 0 -.02"/>'
                    '<body name="mug_1" pos="0 0 .1"><freejoint name="mug_1_jnt"/></body>'
                    "</worldbody></mujoco>"
                )
                root.find("asset").extend(assets)
                root.find(".//body[@name='mug_1']").append(imported)
                model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
                data = mujoco.MjData(model)
                mujoco.mj_forward(model, data)
                evaluator = MugFlipUprightEvaluator(model=model, spec=None)
                evaluator.after_reset(model, data)
                data.qpos[2] = -evaluator._base_z[0] + 0.001
                mujoco.mj_forward(model, data)
                evaluator.reset()
                evaluator.after_reset(model, data)
                for _ in range(400):
                    mujoco.mj_step(model, data)
                    evaluator.after_physics_step(model, data)
                result = evaluator.evaluate_model_data(model, data)
                self.assertTrue(result.scalar_success(), result.to_info())
                self.assertGreater(result.metrics["mug_base_support_n"][0, 0], 0)


if __name__ == "__main__":
    unittest.main()

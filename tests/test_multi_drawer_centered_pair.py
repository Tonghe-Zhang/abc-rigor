"""Fixed cabinet count, inward placement, and matching handle geometry."""

import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

import abc_sim
from abc_sim.randomization.requests import MultiDrawerSearchResetRequest
from abc_sim.randomization.tasks import multi_drawer_search as drawer
from abc_sim.task_specs import get_task_spec


class CenteredDrawerPairTest(unittest.TestCase):
    def test_fixed_pair_across_seeds_and_rejected_count_overrides(self):
        spec = get_task_spec("multi_drawer_search_2_shaped")
        randomizer = drawer.MultiDrawerSearchRandomizer()
        for seed in range(128):
            request = MultiDrawerSearchResetRequest.from_value(
                spec.resolve_reset_request(None)
            )
            _, sampled = randomizer._sample_selections(
                np.random.default_rng(seed),
                target_count=request.target_count,
                stack_count=request.stack_count,
            )
            poses = sampled["stack_poses"]
            self.assertEqual(len(poses), 2)
            self.assertEqual(len(sampled["active_drawers"]), 6)
            self.assertEqual(len(sampled["target_sequence"]), 2)
            self.assertAlmostEqual(sum(p["pos"][1] for p in poses.values()), 0)
            for pose in poses.values():
                direction = drawer._multi_drawer_search_rotation_from_quat(
                    np.asarray(pose["quat"])
                ) @ np.array([0, -1, 0])
                self.assertLess(direction[0], -0.97)
                self.assertLess(direction[1] * pose["pos"][1], 0)
                angle = np.rad2deg(np.arctan2(abs(direction[1]), -direction[0]))
                self.assertGreaterEqual(angle, 8)
                self.assertLessEqual(angle, 12)
                self.assertGreaterEqual(abs(pose["pos"][1]), 0.205)
                self.assertLessEqual(abs(pose["pos"][1]), 0.215)
        for count in (1, 3, True, 2.0):
            with self.assertRaises(ValueError):
                spec.resolve_reset_request({"stack_count": count})
        for count in (0, 4, True, 2.5):
            with self.assertRaises(ValueError):
                MultiDrawerSearchResetRequest(stack_count=count)

    def test_visual_and_collision_handles_have_30mm_standoff(self):
        root = ET.parse(drawer._MULTI_DRAWER_SEARCH_BASE_SCENE_XML).getroot()
        for level in ("top", "middle", "bottom"):
            for part, collision in (
                ("bar_visual", "collision"),
                ("left_mount_visual", "left_mount_collision"),
                ("right_mount_visual", "right_mount_collision"),
            ):
                visual = root.find(f".//geom[@name='{level}_handle_{part}']")
                physical = root.find(f".//geom[@name='{level}_handle_{collision}']")
                self.assertEqual(visual.get("fromto"), physical.get("fromto"))
                self.assertEqual(visual.get("size"), physical.get("size"))
                endpoints = np.fromstring(visual.get("fromto"), sep=" ").reshape(2, 3)
                if part != "bar_visual":
                    self.assertAlmostEqual(
                        abs(endpoints[1, 1] - endpoints[0, 1]), 0.030
                    )
                else:
                    np.testing.assert_allclose(endpoints[:, 1], -0.150)

    def test_real_scene_reset_keeps_two_visible_cabinets_and_clear_full_travel(self):
        env = abc_sim.make_env("multi_drawer_search_2_shaped", render_cameras=False)
        try:
            for seed in (0, 1, 6, 13):
                _, info = env.reset(seed=seed)
                metadata = info["randomization"].metadata
                self.assertEqual(metadata["stack_count"], 2)
                self.assertEqual(metadata["drawer_count"], 6)
                visible = [
                    stack
                    for stack in drawer._MULTI_DRAWER_SEARCH_STACK_IDS
                    if env.model.body(
                        drawer._multi_drawer_search_stack_body_name(stack)
                    ).pos[2]
                    > 0
                ]
                self.assertEqual(visible, metadata["active_stack_ids"])
                active_roots = {
                    env.model.body(
                        drawer._multi_drawer_search_stack_body_name(stack)
                    ).id: stack
                    for stack in visible
                }
                for name in metadata["drawer_joints"]:
                    joint = env.model.joint(name)
                    env.data.qpos[joint.qposadr[0]] = joint.range[1]
                mujoco.mj_forward(env.model, env.data)

                def stack_of_geom(geom_id):
                    body = int(env.model.geom_bodyid[geom_id])
                    while body and body not in active_roots:
                        body = int(env.model.body_parentid[body])
                    return active_roots.get(body)

                for contact in env.data.contact[: env.data.ncon]:
                    first, second = (stack_of_geom(int(geom)) for geom in contact.geom)
                    self.assertFalse(
                        first is not None and second is not None and first != second,
                        f"Cabinets collide at full drawer travel for seed {seed}",
                    )
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()

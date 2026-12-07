"""Reset sampling compatibility, coverage, and replay without resampling."""

import json
import unittest
from collections import Counter
from unittest.mock import patch

import mujoco
import numpy as np

from abc_sim.randomization.core import RandomizationState
from abc_sim.randomization.requests import BallTrayResetRequest
from abc_sim.randomization.tasks import ball_tray as bt


XML = """
<mujoco>
  <asset>
    <material name="ball_tray_material" rgba=".08 .42 .70 1"/>
    <material name="ball_tray_handle_material" rgba=".06 .30 .50 1"/>
    <material name="ball_tray_ball_material" rgba=".95 .18 .08 1"/>
  </asset>
  <worldbody>
    <body name="ball_tray" pos="0 0 .1">
      <freejoint name="ball_tray_joint"/>
      <geom type="box" size=".15 .15 .004" mass="1" material="ball_tray_material"/>
      <site name="ball_tray_center_site" pos="0 0 .004"/>
    </body>
    <body name="ball_tray_ball" pos="0 0 .13">
      <freejoint name="ball_tray_ball_joint"/>
      <geom type="sphere" size=".022" mass=".1" material="ball_tray_ball_material"/>
    </body>
  </worldbody>
</mujoco>
"""


def legacy_appearance(rng, ball_scale, request=None):
    """Frozen pre-change sampling algorithm, including the RNG draw order."""
    large = rng.random() < 0.25
    ball_scale = 2.0 if large else ball_scale
    tray, ball = bt._BALL_TRAY_FINISHES[0], bt._BALL_COLORS[0]
    if rng.random() < 0.5:
        tray = bt._BALL_TRAY_FINISHES[int(rng.integers(len(bt._BALL_TRAY_FINISHES)))]
        candidates = [
            color for color in bt._BALL_COLORS
            if np.linalg.norm(np.subtract(color, tray)) >= 0.4
        ]
        ball = candidates[int(rng.integers(len(candidates)))]
    if large:
        ball = (0.20, 0.72, 0.22)
        if np.linalg.norm(np.subtract(ball, tray)) < 0.4:
            tray = bt._BALL_TRAY_FINISHES[0]
    return ball_scale, [*map(float, tray), 1.0], [*map(float, ball), 1.0]


class BallTraySamplingTest(unittest.TestCase):
    def setUp(self):
        self.model = mujoco.MjModel.from_xml_string(XML)
        self.data = mujoco.MjData(self.model)
        self.randomizer = bt.BallTrayBalancingRandomizer()

    def sample(self, seed, request=None):
        mujoco.mj_resetData(self.model, self.data)
        return self.randomizer.randomize(self.model, self.data, seed, request)

    def test_legacy_appearance_and_rng_match(self):
        large_count = 0
        for seed in range(4096):
            old_rng, new_rng = np.random.default_rng(seed), np.random.default_rng(seed)
            expected = legacy_appearance(old_rng, 1.03)
            self.assertEqual(bt._sample_appearance(new_rng, 1.03), expected)
            self.assertEqual(old_rng.bit_generator.state, new_rng.bit_generator.state)
            if expected[0] == 2:
                large_count += 1
                self.assertEqual(expected[2], [0.20, 0.72, 0.22, 1.0])
        self.assertTrue(0.22 < large_count / 4096 < 0.28)

    def test_default_full_reset_matches_legacy(self):
        for seed in range(32):
            with patch.object(bt, "_sample_appearance", legacy_appearance):
                expected = self.sample(seed).to_dict()
            self.assertNotIn("ball_sampling", expected["metadata"])
            for request in (
                None, {}, BallTrayResetRequest(),
                {"large_ball_probability": 0.25, "ball_color_mode": "legacy"},
            ):
                actual = self.sample(seed, request).to_dict()
                self.assertEqual(actual, expected)
                self.assertEqual(json.dumps(actual).encode(), json.dumps(expected).encode())

    def test_nondefault_sampling_metadata(self):
        for request, expected in (
            ({"large_ball_probability": 0.75}, (0.75, "legacy")),
            ({"ball_color_mode": "varied"}, (0.25, "varied")),
            (BallTrayResetRequest(0.75, "varied"), (0.75, "varied")),
        ):
            self.assertEqual(
                self.sample(17, request).metadata["ball_sampling"],
                {
                    "large_ball_probability": expected[0],
                    "ball_color_mode": expected[1],
                },
            )

    def test_varied_sizes_colors_and_contrast(self):
        counts = Counter()
        green_on_blue = Counter()
        request = BallTrayResetRequest(0.75, "varied")
        for seed in range(8192):
            scale, tray, ball = bt._sample_appearance(
                np.random.default_rng(seed), 1.03, request
            )
            large = scale == 2.0
            counts[large, tuple(ball[:3])] += 1
            self.assertGreaterEqual(np.linalg.norm(np.subtract(ball[:3], tray[:3])), 0.4)
            if (
                tuple(ball[:3]) == bt._BALL_COLORS[3]
                and tuple(tray[:3]) == bt._BALL_TRAY_FINISHES[0]
            ):
                green_on_blue[large] += 1
        self.assertEqual(
            set(counts),
            {(size, color) for size in (False, True) for color in bt._BALL_COLORS},
        )
        large_fraction = sum(n for (large, _), n in counts.items() if large) / 8192
        self.assertTrue(0.72 < large_fraction < 0.78)
        self.assertTrue(all(green_on_blue[size] > 20 for size in (False, True)))
        for color in bt._BALL_COLORS:
            large, small = counts[True, color], counts[False, color]
            self.assertTrue(0.65 < large / (large + small) < 0.85)

    def test_color_does_not_depend_on_size(self):
        for seed in range(128):
            small = bt._sample_appearance(
                np.random.default_rng(seed), 1.03, BallTrayResetRequest(0, "varied")
            )
            large = bt._sample_appearance(
                np.random.default_rng(seed), 1.03, BallTrayResetRequest(1, "varied")
            )
            self.assertEqual(small[0], 1.03)
            self.assertEqual(large[0], 2)
            self.assertEqual(small[1:], large[1:])

    def test_legacy_probability_endpoints(self):
        for seed in range(32):
            small = self.sample(seed, {"large_ball_probability": 0})
            large = self.sample(seed, {"large_ball_probability": 1})
            self.assertFalse(small.metadata["large_ball"])
            self.assertTrue(large.metadata["large_ball"])
            self.assertEqual(large.metadata["ball_rgba"], [0.20, 0.72, 0.22, 1.0])
            self.assertEqual(large.metadata["ball_scale"], 2.0)

    def test_pose_and_hold_rng_are_unchanged(self):
        for seed in range(32):
            legacy = self.sample(seed)
            varied = self.sample(
                seed, {"large_ball_probability": 0.75, "ball_color_mode": "varied"}
            )
            self.assertEqual(
                varied.to_dict(),
                self.sample(seed, BallTrayResetRequest(0.75, "varied")).to_dict(),
            )
            for key in (
                "hold_duration_s", "balance_duration_s", "prompt", "tray_position", "tray_scale"
            ):
                self.assertEqual(legacy.metadata[key], varied.metadata[key])
            self.assertEqual(
                legacy.object_states[bt._BALL_TRAY_TRAY_JOINT],
                varied.object_states[bt._BALL_TRAY_TRAY_JOINT],
            )
            old_ball = legacy.object_states[bt._BALL_TRAY_BALL_JOINT]
            new_ball = varied.object_states[bt._BALL_TRAY_BALL_JOINT]
            self.assertEqual(old_ball["quat"], new_ball["quat"])
            self.assertEqual(old_ball["pos"][:2], new_ball["pos"][:2])
            self.assertAlmostEqual(
                new_ball["pos"][2] - old_ball["pos"][2],
                varied.metadata["ball_radius_m"] - legacy.metadata["ball_radius_m"],
            )

    def test_invalid_requests(self):
        for value in (
            True, False, np.bool_(True), None, "0.75", -0.1, 1.1,
            float("nan"), float("inf"), -float("inf"), [], {},
        ):
            with self.subTest(probability=value):
                with self.assertRaises(ValueError):
                    BallTrayResetRequest(value)
                with self.assertRaises(ValueError):
                    BallTrayResetRequest.from_value({"large_ball_probability": value})
        for value in (True, False, None, 1, "unknown", "VARIED", [], {}):
            with self.subTest(mode=value):
                with self.assertRaises(ValueError):
                    BallTrayResetRequest(ball_color_mode=value)
                with self.assertRaises(ValueError):
                    BallTrayResetRequest.from_value({"ball_color_mode": value})
        for value in (True, 0.75, [], "varied"):
            with self.subTest(request=value), self.assertRaises(TypeError):
                BallTrayResetRequest.from_value(value)
        with self.assertRaises(ValueError):
            self.sample(0, {"large_ball_probablity": 0.75})
        with self.assertRaises(ValueError):
            self.randomizer.randomize(None, None, request={"ball_color_mode": "invalid"})

    def test_restore_uses_saved_values_without_rng(self):
        for request in (
            None, BallTrayResetRequest(0, "varied"), BallTrayResetRequest(1, "varied"),
            BallTrayResetRequest(0.75, "legacy"), BallTrayResetRequest(0.75, "varied"),
        ):
            saved = self.sample(17, request)
            qpos, qvel = self.data.qpos.copy(), self.data.qvel.copy()
            colors, sizes = self.model.mat_rgba.copy(), self.model.geom_size.copy()
            serialized = json.loads(json.dumps(saved.to_dict()))
            self.sample(42, BallTrayResetRequest(0.75, "varied"))
            restored = RandomizationState.from_dict(serialized)
            with patch.object(
                bt, "_sample_appearance", side_effect=AssertionError("resampled")
            ), patch.object(
                np.random, "default_rng", side_effect=AssertionError("RNG used")
            ):
                self.randomizer.apply(self.model, self.data, restored)
            np.testing.assert_array_equal(self.data.qpos, qpos)
            np.testing.assert_array_equal(self.data.qvel, qvel)
            np.testing.assert_array_equal(self.model.mat_rgba, colors)
            np.testing.assert_array_equal(self.model.geom_size, sizes)
            self.assertEqual(restored.to_dict(), serialized)
            self.assertEqual(restored.scale_states, saved.scale_states)
            if request is None:
                self.assertNotIn("ball_sampling", restored.metadata)
            else:
                self.assertEqual(
                    restored.metadata["ball_sampling"],
                    {
                        "large_ball_probability": request.large_ball_probability,
                        "ball_color_mode": request.ball_color_mode,
                    },
                )


if __name__ == "__main__":
    unittest.main()

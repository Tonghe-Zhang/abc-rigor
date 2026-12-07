"""Focused CPU contracts for revisioned pickleball appearance."""

import hashlib
import json
import unittest
from colorsys import hsv_to_rgb, rgb_to_hsv
from copy import deepcopy
from dataclasses import asdict, replace
from unittest.mock import patch

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState
from abc_sim.randomization.requests import BallTrayMixtureRequest, BallTrayPrintRequest, BallTrayResetRequest
from abc_sim.randomization.tasks import ball_tray as bt

from tests import test_ball_tray_mixture as legacy

V2 = BallTrayMixtureRequest(revision="focused_ball_profiles_v2")
REQUEST = BallTrayResetRequest(None, mixture=V2)
BLUE = [0.08, 0.42, 0.70, 1.0]


class ColorSamplingTest(unittest.TestCase):
    def test_request_round_trip_and_closed_revision(self):
        self.assertEqual(BallTrayResetRequest.from_value(json.loads(json.dumps(asdict(REQUEST)))), REQUEST)
        self.assertEqual(
            asdict(replace(V2, revision="focused_40_40_20_v1")), asdict(BallTrayMixtureRequest())
        )
        for revision in (None, True, 2, [], "focused_ball_profiles_v3"):
            with self.subTest(revision=revision), self.assertRaises(ValueError):
                replace(V2, revision=revision)
        for revision in ("focused_40_40_20_v1", "focused_ball_profiles_v2"):
            with self.assertRaises(ValueError):
                BallTrayMixtureRequest.from_value({"revision": revision, "pickleball_green_probability": 0.9})

    def test_probability_bounds_palette_contrast_and_repeatability(self):
        green = 0
        green_colors, other_colors = set(), set()
        for seed in range(4096):
            ball = bt._sample_pickleball_color(seed, BLUE)
            self.assertEqual(ball, bt._sample_pickleball_color(seed, BLUE))
            self.assertEqual(ball[3], 1.0)
            self.assertGreaterEqual(np.linalg.norm(np.subtract(ball[:3], BLUE[:3])), 0.4)
            hue, saturation, value = rgb_to_hsv(*ball[:3])
            if 95 <= hue * 360 <= 145:
                green += 1
                self.assertTrue(0.55 <= saturation <= 0.90)
                self.assertTrue(0.55 <= value <= 0.95)
                green_colors.add(tuple(ball))
            else:
                self.assertIn(tuple(ball[:3]), bt._PICKLEBALL_NON_GREEN_COLORS)
                other_colors.add(tuple(ball[:3]))
        self.assertLess(abs(green / 4096 - 0.8), 0.025)
        self.assertGreater(len(green_colors), 3000)
        expected = {
            color for color in bt._BALL_COLORS
            if not 95 <= rgb_to_hsv(*color)[0] * 360 <= 145
            and np.linalg.norm(np.subtract(color, BLUE[:3])) >= 0.4
        }
        self.assertEqual(other_colors, expected)

    def test_six_return_api_and_physical_streams_unchanged(self):
        for seed in range(1024):
            old = bt._sample_mixture(seed, BallTrayMixtureRequest(), 0.022)
            new = bt._sample_mixture(seed, V2, 0.022)
            self.assertEqual(len(new), 6)
            for index in (0, 1, 2, 4, 5):
                self.assertEqual(new[index], old[index])
            if new[0] != "pickleball":
                self.assertEqual(new, old)
            else:
                self.assertEqual(old[3], [0.20, 0.72, 0.22, 1.0])
                self.assertEqual(new[2], BLUE)
            changed_physics = replace(V2, pickleball_mass_kg_range=(0.03, 0.04), lower_probability=1)
            self.assertEqual(bt._sample_mixture(seed, changed_physics, 0.022)[3], new[3])

    def test_green_branch_boundary_and_bounded_rejection(self):
        class FixedRng:
            def __init__(self, branch):
                self.branch = branch

            def random(self):
                return self.branch

            def uniform(self, low, high):
                return (low + high) / 2

            def integers(self, count):
                return 0

        for probability, is_green in ((0.799999, True), (0.8, False)):
            with patch.object(np.random, "default_rng", return_value=FixedRng(probability)):
                ball = bt._sample_pickleball_color(6, BLUE)
            self.assertEqual(95 <= rgb_to_hsv(*ball[:3])[0] * 360 <= 145, is_green)
        with (
            patch.object(np.random, "default_rng", return_value=FixedRng(0)),
            patch.object(bt, "hsv_to_rgb", return_value=tuple(BLUE[:3])) as conversion,
            self.assertRaisesRegex(ValueError, "exhausted"),
        ):
            bt._sample_pickleball_color(6, BLUE)
        self.assertEqual(conversion.call_count, 128)


class ColorReplayTest(unittest.TestCase):
    def setUp(self):
        self.fixture = legacy.MixtureResetTest()
        self.fixture.setUp()

    def test_v1_preedit_state_bytes(self):
        if mujoco.__version__ != "3.17.0":
            self.skipTest("Pre-edit full-state digest was captured with MuJoCo 3.17.0")
        digest = hashlib.sha256()
        for seed in range(64):
            state = self.fixture.sample(seed)
            digest.update(json.dumps(state.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
            self.assertNotIn("color_profile", state.metadata["ball_mixture"])
        self.assertEqual(digest.hexdigest(), "bb5c2e97d5cbbdd4383209bbca7819a4da166131f56680fdefda7f4eb831d9fc")

    def test_only_revision_and_color_change_in_complete_state(self):
        for print_request in (None, BallTrayPrintRequest()):
            for seed in range(24):
                old_request = replace(legacy.REQUEST, mixture=replace(legacy.MIXTURE, tray_print=print_request))
                new_request = replace(REQUEST, mixture=replace(V2, tray_print=print_request))
                old = self.fixture.sample(seed, old_request).to_dict()
                old_arrays = self.fixture.arrays()
                new = self.fixture.sample(seed, new_request).to_dict()
                profile = new["metadata"]["ball_mixture"].pop("color_profile")
                self.assertEqual(profile["ball_rgba"], new["metadata"]["ball_rgba"])
                self.assertEqual(profile["tray_rgba"], new["metadata"]["tray_rgba"])
                self.assertEqual(profile["green_hsv_bounds"], [[95.0, 145.0], [0.55, 0.9], [0.55, 0.95]])
                self.assertEqual(profile["pickleball_green_probability"], 0.8)
                new["metadata"]["ball_mixture"]["revision"] = "focused_40_40_20_v1"
                new["metadata"]["ball_sampling"]["mixture"]["revision"] = "focused_40_40_20_v1"
                new["metadata"]["ball_rgba"] = old["metadata"]["ball_rgba"]
                self.assertEqual(new, old)
                for name, values in old_arrays.items():
                    if name != "mat_rgba":
                        np.testing.assert_array_equal(getattr(self.fixture.model, name), values)

    def test_json_replay_no_rng_fresh_and_reused(self):
        seen = set()
        for seed in range(128):
            state = self.fixture.sample(seed, REQUEST)
            ball = state.metadata["ball_rgba"]
            cohort = state.metadata["ball_mixture"]["cohort"]
            branch = cohort if cohort != "pickleball" else (
                "green" if 95 <= rgb_to_hsv(*ball[:3])[0] * 360 <= 145 else "non_green"
            )
            if branch in seen:
                continue
            seen.add(branch)
            raw = json.loads(json.dumps(state.to_dict()))
            arrays = self.fixture.arrays()
            qpos, qvel = self.fixture.data.qpos.copy(), self.fixture.data.qvel.copy()
            for fresh in (False, True):
                if fresh:
                    self.fixture.setUp()
                else:
                    self.fixture.sample(seed + 1)
                restored = RandomizationState.from_dict(deepcopy(raw))
                with patch.object(np.random, "default_rng", side_effect=AssertionError("replay drew RNG")):
                    self.fixture.randomizer.apply(self.fixture.model, self.fixture.data, restored)
                    self.fixture.randomizer.apply(self.fixture.model, self.fixture.data, restored)
                for name, values in arrays.items():
                    np.testing.assert_array_equal(getattr(self.fixture.model, name), values)
                np.testing.assert_array_equal(self.fixture.data.qpos, qpos)
                np.testing.assert_array_equal(self.fixture.data.qvel, qvel)
                self.assertEqual(restored.to_dict(), raw)
            if len(seen) == 4:
                break
        self.assertEqual(seen, {"pingpong", "varied", "green", "non_green"})

    def assert_rejected_without_mutation(self, raw):
        arrays = self.fixture.arrays()
        qpos, qvel = self.fixture.data.qpos.copy(), self.fixture.data.qvel.copy()
        with self.assertRaises((ValueError, TypeError)):
            self.fixture.randomizer.apply(
                self.fixture.model, self.fixture.data, RandomizationState.from_dict(raw)
            )
        for name, values in arrays.items():
            np.testing.assert_array_equal(getattr(self.fixture.model, name), values)
        np.testing.assert_array_equal(self.fixture.data.qpos, qpos)
        np.testing.assert_array_equal(self.fixture.data.qvel, qvel)

    def test_corrupt_profile_and_revision_rejected_before_mutation(self):
        saved = self.fixture.sample(6, REQUEST).to_dict()
        for edit in (
            lambda m: m["ball_mixture"].pop("color_profile"),
            lambda m: m["ball_mixture"]["color_profile"].update(revision="focused_40_40_20_v1"),
            lambda m: m["ball_mixture"]["color_profile"].update(pickleball_green_probability=0.9),
            lambda m: m["ball_mixture"]["color_profile"].update(green_hsv_bounds=[[95, 145], [0.55, 0.9], [0.55, 1]]),
            lambda m: m["ball_mixture"]["color_profile"].update(max_attempts=129),
            lambda m: m["ball_mixture"]["color_profile"].update(min_rgb_distance=0.3),
            lambda m: m["ball_mixture"]["color_profile"].update(ball_rgba=[1, 1, 1, 1]),
            lambda m: m["ball_mixture"]["color_profile"].update(unknown=1),
            lambda m: m["ball_mixture"].update(revision="focused_40_40_20_v1"),
            lambda m: m["ball_sampling"]["mixture"].update(revision="focused_40_40_20_v1"),
        ):
            raw = deepcopy(saved)
            edit(raw["metadata"])
            self.assert_rejected_without_mutation(raw)

    def test_invalid_colors_even_with_matching_profile(self):
        saved = self.fixture.sample(6, REQUEST).to_dict()
        for ball in (
            [*hsv_to_rgb(94 / 360, 0.7, 0.7), 1.0],
            [*hsv_to_rgb(146 / 360, 0.7, 0.7), 1.0],
            [*hsv_to_rgb(120 / 360, 0.54, 0.7), 1.0],
            [*hsv_to_rgb(120 / 360, 0.91, 0.7), 1.0],
            [*hsv_to_rgb(120 / 360, 0.7, 0.54), 1.0],
            [*hsv_to_rgb(120 / 360, 0.7, 0.96), 1.0],
            BLUE,
            [0.1, 0.3, 0.9, 1.0],
            [float("nan"), 0.7, 0.2, 1.0],
            [0.2, 0.7, 0.2, True],
        ):
            raw = deepcopy(saved)
            raw["metadata"]["ball_rgba"] = ball
            raw["metadata"]["ball_mixture"]["color_profile"]["ball_rgba"] = ball
            self.assert_rejected_without_mutation(raw)
        raw = deepcopy(saved)
        raw["metadata"]["tray_rgba"] = [0, 0, 0, 1.0]
        raw["metadata"]["ball_mixture"]["color_profile"]["tray_rgba"] = [0, 0, 0, 1.0]
        self.assert_rejected_without_mutation(raw)

    def test_v2_color_cannot_replay_as_v1(self):
        raw = self.fixture.sample(6, REQUEST).to_dict()
        self.assertNotEqual(raw["metadata"]["ball_rgba"], [0.2, 0.72, 0.22, 1.0])
        raw["metadata"]["ball_mixture"].pop("color_profile")
        raw["metadata"]["ball_mixture"]["revision"] = "focused_40_40_20_v1"
        raw["metadata"]["ball_sampling"]["mixture"]["revision"] = "focused_40_40_20_v1"
        self.assert_rejected_without_mutation(raw)


if __name__ == "__main__":
    unittest.main()

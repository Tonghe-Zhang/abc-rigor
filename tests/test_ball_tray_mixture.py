"""CPU checks of the opt-in mixture using native task geometry and reset/replay."""

import json
import unittest
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, fields, replace
from unittest.mock import patch

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState
from abc_sim.randomization.requests import BallTrayMixtureRequest, BallTrayResetRequest
from abc_sim.randomization.tasks import ball_tray as bt

from tests.test_ball_tray_physics import contact_values, fixture_xml

MIXTURE = BallTrayMixtureRequest()
REQUEST = BallTrayResetRequest(None, mixture=MIXTURE)


class MixtureRequestTest(unittest.TestCase):
    def test_defaults_and_json_round_trip(self):
        self.assertEqual(BallTrayResetRequest.from_value(json.loads(json.dumps(asdict(REQUEST)))), REQUEST)
        self.assertEqual(BallTrayResetRequest(None, mixture={}), REQUEST)
        self.assertEqual(MIXTURE.pingpong_diameter_m_range, (0.04000, 0.04060))
        self.assertEqual(MIXTURE.pingpong_mass_kg_range, (0.00267, 0.00277))
        self.assertEqual(MIXTURE.pickleball_diameter_m_range, (0.0730, 0.0754888))
        self.assertEqual(MIXTURE.pickleball_mass_kg_range, (0.0221, 0.0265))
        self.assertEqual(MIXTURE.varied_diameter_m_range, (0.04, 0.12))
        self.assertEqual(MIXTURE.lower_probability, 0.2)
        self.assertEqual(MIXTURE.main_sliding_friction_range, (0.2, 0.3))
        self.assertEqual(MIXTURE.lower_sliding_friction_range, (0.05, 0.2))
        self.assertIsNone(BallTrayResetRequest().mixture)

    def test_invalid_intervals_are_rejected(self):
        for field in fields(MIXTURE):
            if field.name in ("revision", "lower_probability", "tray_print"):
                continue
            for invalid in (
                None,
                True,
                [],
                [1],
                [1, 2, 3],
                [0, 1],
                [-1, 1],
                [2, 1],
                [True, 1],
                ["0.01", 1],
                [0.01, float("nan")],
                [0.01, float("inf")],
            ):
                with self.subTest(field=field.name, value=invalid), self.assertRaises(ValueError):
                    replace(MIXTURE, **{field.name: invalid})
        for interval in ((0.59, 0.65), (0.6, 0.7)):
            with self.assertRaises(ValueError):
                replace(MIXTURE, inertia_ratio_range=interval)
        for invalid in (True, None, [], "0.2", -0.1, 1.1, float("nan"), float("inf")):
            with self.subTest(probability=invalid), self.assertRaises(ValueError):
                replace(MIXTURE, lower_probability=invalid)

    def test_invalid_controls_fail_before_model_access(self):
        for value in (False, 0, "focused_40_40_20_v1", [], {"revision": "unknown"}, {"weights": [1, 0, 0]}):
            with self.subTest(value=value), self.assertRaises((TypeError, ValueError)):
                BallTrayResetRequest(None, mixture=value)
        for kwargs in (
            {"mixture": {}},
            {"large_ball_probability": None, "mixture": {}, "ball_scale_range": (1, 3)},
            {"large_ball_probability": None, "mixture": {}, "ball_color_mode": "varied"},
            {"large_ball_probability": None, "mixture": {}, "physics": MIXTURE.physics_for("pingpong")},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                bt.BallTrayBalancingRandomizer().randomize(None, None, 0, kwargs)

    def test_boundary_probabilities(self):
        uniform = bt._independent_uniform
        for draw, cohort in (
            (0, "pingpong"),
            (0.399999, "pingpong"),
            (0.4, "pickleball"),
            (0.799999, "pickleball"),
            (0.8, "varied"),
            (0.999999, "varied"),
        ):
            with patch.object(
                bt,
                "_independent_uniform",
                side_effect=lambda seed, stream, bounds: (
                    draw if stream == 0x4D495854 else uniform(seed, stream, bounds)
                ),
            ):
                self.assertEqual(bt._sample_mixture(2, MIXTURE, 0.022)[0], cohort)

    def test_component_frequencies_and_independent_samples(self):
        groups = {cohort: [] for cohort in bt._MIXTURE_COHORTS}
        branch_values = {"main": [], "lower": []}
        joint_counts = Counter()
        colors = set()
        for seed in range(10000):
            cohort, scale, tray, ball, physics, branch = bt._sample_mixture(seed, MIXTURE, 0.022)
            friction = bt._sample_sliding_friction(seed, physics)
            branch_values[branch].append(friction)
            joint_counts[cohort, branch] += 1
            self.assertEqual(physics.sliding_friction_distribution, "uniform")
            groups[cohort].append(
                (
                    scale,
                    bt._independent_uniform(seed, 0x4D415353, physics.mass_kg_range),
                    bt._independent_uniform(seed, 0x494E4552, physics.inertia_ratio_range),
                    friction,
                )
            )
            if cohort == "varied":
                colors.add(tuple(ball))
                self.assertGreaterEqual(np.linalg.norm(np.subtract(ball[:3], tray[:3])), 0.4)
        self.assertGreaterEqual(len(colors), 7)
        for cohort, probability in zip(bt._MIXTURE_COHORTS, (0.4, 0.4, 0.2), strict=True):
            values = np.asarray(groups[cohort])
            self.assertLess(abs(len(values) / 10000 - probability), 0.02)
            physics = MIXTURE.physics_for(cohort)
            bounds = (
                bt._mixture_scale_range(MIXTURE, cohort, 0.022),
                physics.mass_kg_range,
                physics.inertia_ratio_range,
            )
            for column, interval in enumerate(bounds):
                samples = values[:, column]
                self.assertTrue(np.all((samples >= interval[0]) & (samples <= interval[1])))
                counts, _ = np.histogram(samples, bins=4, range=interval)
                self.assertTrue(np.all(np.abs(counts / len(values) - 0.25) < 0.05), counts)
            self.assertLess(np.max(np.abs(np.corrcoef(values, rowvar=False) - np.eye(4))), 0.08)
            self.assertLess(abs(joint_counts[cohort, "lower"] / len(values) - 0.2), 0.03)
        for branch, probability in (("main", 0.8), ("lower", 0.2)):
            values = np.asarray(branch_values[branch])
            bounds = getattr(MIXTURE, f"{branch}_sliding_friction_range")
            self.assertLess(abs(len(values) / 10000 - probability), 0.02)
            self.assertTrue(np.all((values >= bounds[0]) & (values <= bounds[1])))
            counts, _ = np.histogram(values, bins=4, range=bounds)
            self.assertTrue(np.all(np.abs(counts / len(values) - 0.25) < 0.05), counts)

    def test_seeded_revision_fixtures(self):
        expected = {
            0: ("varied", 2.237928172681422),
            1: ("pingpong", 0.9107689420736551),
            6: ("pickleball", 1.6737837464668137),
        }
        for seed in (6, 1, 0, 1, 6):
            self.assertEqual(bt._sample_mixture(seed, MIXTURE, 0.022)[:2], expected[seed])


class MixtureResetTest(unittest.TestCase):
    def setUp(self):
        self.model = mujoco.MjModel.from_xml_string(fixture_xml())
        self.data = mujoco.MjData(self.model)
        self.randomizer = bt.BallTrayBalancingRandomizer()

    def sample(self, seed, request=REQUEST):
        mujoco.mj_resetData(self.model, self.data)
        return self.randomizer.randomize(self.model, self.data, seed, request)

    def arrays(self):
        return {
            name: getattr(self.model, name).copy()
            for name in (
                "body_mass",
                "body_inertia",
                "geom_size",
                "geom_pos",
                "site_size",
                "site_pos",
                "mat_rgba",
                "pair_friction",
                "pair_solref",
                "pair_solimp",
            )
        }

    def test_native_size_mass_inertia_and_appearance(self):
        seen = Counter()
        self.assertEqual(self.model.geom("ball_tray_ball_geom").size[0], 0.022)
        for seed in range(128):
            state = self.sample(seed)
            cohort = state.metadata["ball_mixture"]["cohort"]
            seen[cohort] += 1
            geom, body = self.model.geom("ball_tray_ball_geom"), self.model.body("ball_tray_ball")
            physics = state.metadata["ball_physics"]
            self.assertEqual(state.metadata["ball_size_mode"], "focused_mixture")
            self.assertEqual(geom.size[0], state.metadata["ball_radius_m"])
            self.assertEqual(body.mass[0], physics["mass_kg"])
            np.testing.assert_array_equal(
                body.inertia, [physics["inertia_ratio"] * body.mass[0] * geom.size[0] ** 2] * 3
            )
            for name, key in (("ball_tray_material", "tray_rgba"), ("ball_tray_ball_material", "ball_rgba")):
                np.testing.assert_array_equal(self.model.mat(name).rgba, np.asarray(state.metadata[key], np.float32))
            np.testing.assert_array_equal(
                self.model.mat("ball_tray_handle_material").rgba[:3],
                (np.asarray(state.metadata["tray_rgba"][:3]) * 0.72).astype(np.float32),
            )
            record = state.metadata["ball_mixture"]
            self.assertEqual(record["friction_calibration"], "user_provided_generic_PLA_estimate_not_pair_calibrated")
            self.assertEqual(record["sliding_friction"], physics["ball_floor_contact"]["friction"][0])
            self.assertEqual(physics["sampling"]["sliding_friction_distribution"], "uniform")
            self.assertEqual(
                physics["sampling"]["sliding_friction_range"],
                getattr(MIXTURE, f"{record['friction_cohort']}_sliding_friction_range"),
            )
            if cohort != "varied":
                self.assertEqual(state.metadata["tray_rgba"], [0.08, 0.42, 0.70, 1.0])
                color = [0.95, 0.95, 0.95, 1.0] if cohort == "pingpong" else [0.20, 0.72, 0.22, 1.0]
                self.assertEqual(state.metadata["ball_rgba"], color)
            bounds = getattr(MIXTURE, f"{cohort}_diameter_m_range")
            self.assertTrue(bounds[0] <= 2 * geom.size[0] <= bounds[1])
        self.assertEqual(set(seen), set(bt._MIXTURE_COHORTS))

    def test_pose_hold_and_spawn_chronology_unchanged(self):
        for seed in range(32):
            default = self.sample(seed, None)
            tray_mass = self.model.body("ball_tray").mass.copy()
            focused = self.sample(seed)
            np.testing.assert_array_equal(self.model.body("ball_tray").mass, tray_mass)
            for key in ("tray_scale", "tray_position", "hold_duration_s", "prompt", "balance_duration_s"):
                self.assertEqual(default.metadata[key], focused.metadata[key])
            for joint in (bt._BALL_TRAY_TRAY_JOINT, bt._BALL_TRAY_BALL_JOINT):
                self.assertEqual(default.object_states[joint]["quat"], focused.object_states[joint]["quat"])
                self.assertEqual(default.object_states[joint]["pos"][:2], focused.object_states[joint]["pos"][:2])
            self.assertEqual(focused.metadata["spawn_local_pos"][:2], [0.0, 0.0])
            self.assertEqual(focused.metadata["spawn_local_pos"][2], focused.metadata["ball_radius_m"] + 0.001)

    def test_physical_bounds_do_not_shift_cohort_pose_or_other_streams(self):
        bigger = replace(MIXTURE, pingpong_diameter_m_range=(0.06, 0.06), pickleball_diameter_m_range=(0.09, 0.09))
        heavier = replace(
            MIXTURE,
            pingpong_mass_kg_range=(0.005, 0.005),
            pickleball_mass_kg_range=(0.03, 0.03),
            varied_mass_kg_range=(0.03, 0.03),
        )
        for seed in range(24):
            original = self.sample(seed)
            larger = self.sample(seed, replace(REQUEST, mixture=bigger))
            heavy = self.sample(seed, replace(REQUEST, mixture=heavier))
            for other in (larger, heavy):
                for key in ("ball_mixture", "tray_position", "hold_duration_s", "ball_rgba", "tray_rgba"):
                    self.assertEqual(original.metadata[key], other.metadata[key])
                for key in ("inertia_ratio", "ball_floor_contact"):
                    self.assertEqual(original.metadata["ball_physics"][key], other.metadata["ball_physics"][key])
            self.assertEqual(original.metadata["ball_physics"]["mass_kg"], larger.metadata["ball_physics"]["mass_kg"])
            self.assertEqual(original.metadata["ball_radius_m"], heavy.metadata["ball_radius_m"])

    def test_absolute_diameters_use_actual_base_radius(self):
        xml = fixture_xml().replace('size="0.022"', 'size="0.03"')
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.assertEqual(self.model.geom("ball_tray_ball_geom").size[0], 0.03)
        fixed = replace(MIXTURE, pingpong_diameter_m_range=(0.040, 0.040), pickleball_diameter_m_range=(0.074, 0.074))
        for seed in range(24):
            state = self.sample(seed, replace(REQUEST, mixture=fixed))
            cohort = state.metadata["ball_mixture"]["cohort"]
            self.assertEqual(state.metadata["ball_mixture"]["base_radius_m"], 0.03)
            if cohort != "varied":
                diameter = 0.040 if cohort == "pingpong" else 0.074
                self.assertAlmostEqual(2 * state.metadata["ball_radius_m"], diameter, places=15)
                self.assertEqual(state.metadata["ball_scale"], diameter / 0.06)
            else:
                self.assertTrue(0.04 <= 2 * state.metadata["ball_radius_m"] <= 0.12)
                self.assertAlmostEqual(state.metadata["ball_scale"], state.metadata["ball_radius_m"] / 0.03)

    def test_varied_size_is_one_to_three_times_40mm_not_xml_diameter(self):
        for diameter in (0.04, 0.12):
            fixed = replace(MIXTURE, varied_diameter_m_range=(diameter, diameter))
            state = self.sample(0, replace(REQUEST, mixture=fixed))
            self.assertEqual(state.metadata["ball_mixture"]["cohort"], "varied")
            self.assertAlmostEqual(state.metadata["ball_radius_m"], diameter / 2, places=15)
            self.assertEqual(state.metadata["ball_scale"], diameter / 0.044)
            if diameter == 0.04:
                mass = state.metadata["ball_physics"]["mass_kg"]
            else:
                self.assertEqual(state.metadata["ball_physics"]["mass_kg"], mass)

    def test_replay_all_cohorts_is_exact_without_rng(self):
        seen = set()
        for seed in range(128):
            saved = self.sample(seed)
            cohort = (
                saved.metadata["ball_mixture"]["cohort"],
                saved.metadata["ball_mixture"]["friction_cohort"],
            )
            if cohort in seen:
                continue
            seen.add(cohort)
            raw = json.loads(json.dumps(saved.to_dict()))
            arrays, qpos, qvel = self.arrays(), self.data.qpos.copy(), self.data.qvel.copy()
            for fresh in (False, True):
                if fresh:
                    self.setUp()
                else:
                    self.sample(seed + 100)
                with patch.object(np.random, "default_rng", side_effect=AssertionError("replay drew RNG")):
                    restored = RandomizationState.from_dict(deepcopy(raw))
                    self.randomizer.apply(self.model, self.data, restored)
                    self.randomizer.apply(self.model, self.data, restored)
                for name, values in arrays.items():
                    np.testing.assert_array_equal(getattr(self.model, name), values, err_msg=name)
                np.testing.assert_array_equal(self.data.qpos, qpos)
                np.testing.assert_array_equal(self.data.qvel, qvel)
                self.assertEqual(restored.to_dict(), raw)
            self.assertEqual(self.sample(seed).to_dict(), saved.to_dict())
            if len(seen) == 6:
                break
        self.assertEqual(seen, {(cohort, branch) for cohort in bt._MIXTURE_COHORTS for branch in ("main", "lower")})

    def test_friction_endpoints_do_not_shift_size_mass_or_pose(self):
        for seed in range(16):
            main = self.sample(seed, replace(REQUEST, mixture=replace(MIXTURE, lower_probability=0)))
            lower = self.sample(seed, replace(REQUEST, mixture=replace(MIXTURE, lower_probability=1)))
            for key in ("ball_scale", "ball_radius_m", "ball_rgba", "tray_rgba", "tray_position", "hold_duration_s"):
                self.assertEqual(main.metadata[key], lower.metadata[key])
            for key in ("mass_kg", "inertia_ratio", "inertia_kg_m2"):
                self.assertEqual(main.metadata["ball_physics"][key], lower.metadata["ball_physics"][key])
            for state, branch in ((main, "main"), (lower, "lower")):
                self.assertEqual(state.metadata["ball_mixture"]["friction_cohort"], branch)
                lo, hi = getattr(MIXTURE, f"{branch}_sliding_friction_range")
                self.assertTrue(lo <= state.metadata["ball_mixture"]["sliding_friction"] <= hi)

    def test_native_contact_uses_recorded_branch_endpoints(self):
        for branch, probability in (("main", 0.0), ("lower", 1.0)):
            field = f"{branch}_sliding_friction_range"
            for friction in getattr(MIXTURE, field):
                mixture = replace(MIXTURE, lower_probability=probability, **{field: (friction, friction)})
                state = self.sample(6, replace(REQUEST, mixture=mixture))
                tray = self.data.joint(bt._BALL_TRAY_TRAY_JOINT).qpos
                tray[:3] = [0, 0, self.model.geom("ball_tray_floor_collision").size[2] - 0.001]
                self.data.joint(bt._BALL_TRAY_BALL_JOINT).qpos[:3] = [
                    0,
                    0,
                    tray[2]
                    + self.model.geom("ball_tray_floor_collision").size[2]
                    + state.metadata["ball_radius_m"]
                    - 0.0001,
                ]
                mujoco.mj_forward(self.model, self.data)
                contact = contact_values(self.model, self.data, "ball_tray_ball_geom", "ball_tray_floor_collision")[0]
                self.assertEqual(contact["friction"][:2], [friction, friction])
                self.assertEqual(state.metadata["ball_mixture"]["sliding_friction"], friction)
                self.assertEqual(state.metadata["ball_mixture"]["friction_cohort"], branch)

    def test_legacy_resets_unchanged_after_mixture_and_replay(self):
        original = self.sample(42, None).to_dict()
        original_arrays = self.arrays()
        for seed in range(20):
            state = self.sample(seed)
            self.randomizer.apply(self.model, self.data, state)
        self.assertEqual(self.sample(42, None).to_dict(), original)
        for name, values in original_arrays.items():
            np.testing.assert_array_equal(getattr(self.model, name), values)
        self.assertNotIn("ball_mixture", original["metadata"])

    def test_corrupt_mixture_rejected_before_mutation(self):
        raw = self.sample(4).to_dict()
        self.assertEqual(raw["metadata"]["ball_mixture"]["cohort"], "pingpong")
        edits = (
            lambda m: m.pop("ball_mixture"),
            lambda m: m["ball_mixture"].update(cohort="unknown"),
            lambda m: m["ball_mixture"].update(cohort=[]),
            lambda m: m["ball_mixture"].update(cohort="pickleball"),
            lambda m: m["ball_mixture"].update(probabilities=[0.5, 0.3, 0.2]),
            lambda m: m["ball_mixture"].update(revision="other"),
            lambda m: m["ball_mixture"].update(base_radius_m=0.02),
            lambda m: m["ball_mixture"].update(friction_calibration="calibrated"),
            lambda m: m["ball_mixture"].update(friction_cohort="unknown"),
            lambda m: m["ball_mixture"].update(sliding_friction=float("nan")),
            lambda m: m["ball_mixture"].update(sliding_friction=0.99),
            lambda m: m["ball_mixture"].update(
                friction_cohort="main" if m["ball_mixture"]["friction_cohort"] == "lower" else "lower"
            ),
            lambda m: m.update(ball_rgba=[0.2, 0.72, 0.22, 1.0]),
            lambda m: m.update(tray_rgba=[0, 0, 0, 1]),
            lambda m: m.update(tray_rgba=[float("nan"), 0, 0, 1]),
            lambda m: m.update(ball_rgba=[1, 1, 1]),
            lambda m: m["ball_physics"].update(sampling=None),
            lambda m: m["ball_sampling"]["mixture"].update(pingpong_mass_kg_range=[0.1, 0.2]),
            lambda m: m["ball_sampling"]["mixture"].update(pingpong_diameter_m_range=[0.1, 0.2]),
        )
        for edit in edits:
            state = RandomizationState.from_dict(deepcopy(raw))
            edit(state.metadata)
            arrays, qpos, qvel = self.arrays(), self.data.qpos.copy(), self.data.qvel.copy()
            with self.subTest(edit=edit), self.assertRaises((ValueError, TypeError)):
                self.randomizer.apply(self.model, self.data, state)
            for name, values in arrays.items():
                np.testing.assert_array_equal(getattr(self.model, name), values)
            np.testing.assert_array_equal(self.data.qpos, qpos)
            np.testing.assert_array_equal(self.data.qvel, qvel)


if __name__ == "__main__":
    unittest.main()

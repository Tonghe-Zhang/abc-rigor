"""CPU checks of the opt-in homogenized tray print mass properties."""

import hashlib
import json
import unittest
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState
from abc_sim.randomization.requests import BallTrayMixtureRequest, BallTrayPrintRequest, BallTrayResetRequest
from abc_sim.randomization.tasks import ball_tray as bt

from tests.test_ball_tray_physics import fixture_xml

PRINT = BallTrayPrintRequest()
REQUEST = BallTrayResetRequest(None, mixture=BallTrayMixtureRequest(tray_print=PRINT))


class TrayPrintPropertiesTest(unittest.TestCase):
    def test_request_round_trip_and_default_opt_out(self):
        self.assertEqual(BallTrayResetRequest.from_value(json.loads(json.dumps(asdict(REQUEST)))), REQUEST)
        self.assertEqual(BallTrayMixtureRequest(tray_print={}).tray_print, PRINT)
        self.assertIsNone(BallTrayMixtureRequest().tray_print)
        self.assertIsNone(BallTrayResetRequest().mixture)
        self.assertEqual(BallTrayPrintRequest(infill_fraction_range=[0, 1]).infill_fraction_range, (0, 1))

    def test_invalid_requests(self):
        for value in (False, [], "PLA", {"unknown": 1}, {"profile_revision": "unknown"}):
            with self.subTest(value=value), self.assertRaises((TypeError, ValueError)):
                BallTrayMixtureRequest(tray_print=value)
        for field, intervals in (
            ("density_kg_m3_range", ([0, 1302], [1302, 1178], [True, 1302], ["1178", 1302], [1178, float("nan")])),
            ("infill_fraction_range", ([-0.1, 0.4], [0.25, 1.1], [0.4, 0.25], [False, 0.4], [0.25, float("inf")])),
        ):
            for interval in intervals:
                with self.subTest(field=field, interval=interval), self.assertRaises(ValueError):
                    replace(PRINT, **{field: interval})
        with self.assertRaises(ValueError):
            BallTrayResetRequest.from_value({"tray_print": {}})

    def test_pinned_profile_and_nominal_properties(self):
        profile_path = Path(bt.__file__).with_name("ball_tray_print_profile.json")
        self.assertEqual(hashlib.sha256(profile_path.read_bytes()).hexdigest(), bt._TRAY_PRINT_PROFILE_SHA256)
        request = BallTrayPrintRequest((1240, 1240), (0, 1))
        expected = (
            (
                0.25,
                0.560542249984,
                0.012588974443673802,
                [0.0072022784934115255, 0.004195722326885006, 0.010556066783097656],
            ),
            (
                0.4,
                0.6967194959872001,
                0.012527936562692011,
                [0.008892795174631242, 0.0051755169946900255, 0.013024484274307458],
            ),
            (1.0, 1.24142848, 0.012417694815572465, [0.01565483845865215, 0.009094672225052143, 0.022898154239146668]),
        )
        for infill, mass, com_z, inertia in expected:
            properties = bt._tray_print_properties(request, 1240, infill, 1.0)
            self.assertAlmostEqual(properties["mass_kg"], mass, places=14)
            self.assertAlmostEqual(properties["com_m"][2], com_z, places=15)
            np.testing.assert_allclose(properties["inertia_kg_m2"], inertia, rtol=2e-15, atol=0)
            np.testing.assert_array_equal(properties["inertia_tensor_kg_m2"], np.diag(properties["inertia_kg_m2"]))
            self.assertEqual(properties["estimate"], "homogenized_slicer_estimate_not_weighed_or_sliced")
            self.assertEqual(
                properties["source_geometry_sha256"], "e3013bec93c42f662e55041b6b61f6add19b391f7ed8b961ccb40a5594baf062"
            )
            self.assertEqual(properties["assumptions"]["wall_thickness_m"], 0.00168)
            self.assertEqual(properties["assumptions"]["top_bottom_thickness_m"], 0.001)

    def test_scale_and_density_laws(self):
        base = bt._tray_print_properties(PRINT, 1240, 0.3, 1.0)
        for scale in (0.95, 0.97, 1.05):
            result = bt._tray_print_properties(PRINT, 1240, 0.3, scale)
            self.assertAlmostEqual(result["mass_kg"], base["mass_kg"] * scale**3, places=15)
            np.testing.assert_allclose(result["com_m"], np.asarray(base["com_m"]) * scale, rtol=1e-15)
            np.testing.assert_allclose(
                result["inertia_kg_m2"], np.asarray(base["inertia_kg_m2"]) * scale**5, rtol=1e-15
            )
        denser = bt._tray_print_properties(PRINT, 1302, 0.3, 1.0)
        self.assertAlmostEqual(denser["mass_kg"], base["mass_kg"] * 1.05, places=15)
        np.testing.assert_array_equal(denser["com_m"], base["com_m"])
        np.testing.assert_allclose(denser["inertia_kg_m2"], np.asarray(base["inertia_kg_m2"]) * 1.05, rtol=1e-15)

    def test_nonphysical_or_unaligned_moments_fail_without_clamping(self):
        for index, value in ((0, -1), (6, -1), (7, 1e-5)):
            profile = deepcopy(bt._tray_print_profile())
            profile["shell_unit_density_moments"][index] = value
            with patch.object(bt, "_tray_print_profile", return_value=profile), self.assertRaises(ValueError):
                bt._tray_print_properties(PRINT, 1240, 0.3, 1.0)
        for density, infill, scale in ((True, 0.3, 1), (1240, float("nan"), 1), (1240, 0.5, 1), (1240, 0.3, 2)):
            with self.subTest(values=(density, infill, scale)), self.assertRaises(ValueError):
                bt._tray_print_properties(PRINT, density, infill, scale)

    def test_profile_metadata_does_not_mutate_cached_artifact(self):
        result = bt._tray_print_properties(PRINT, 1240, 0.3, 1.0)
        result["assumptions"]["density_kg_m3_range"][0] = 1
        self.assertEqual(bt._tray_print_profile()["assumptions"]["density_kg_m3_range"], [1178, 1302])


class TrayPrintResetTest(unittest.TestCase):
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
                "body_ipos",
                "body_inertia",
                "body_iquat",
                "geom_size",
                "geom_pos",
                "mat_rgba",
                "pair_friction",
            )
        }

    def test_native_mass_com_and_inertia_match_recorded_properties(self):
        for seed in range(24):
            state = self.sample(seed)
            record = state.metadata["tray_physics"]
            body = self.model.body("ball_tray")
            self.assertEqual(body.mass[0], record["mass_kg"])
            np.testing.assert_array_equal(body.ipos, record["com_m"])
            np.testing.assert_array_equal(body.inertia, record["inertia_kg_m2"])
            np.testing.assert_array_equal(body.iquat, [1, 0, 0, 0])
            np.testing.assert_array_equal(record["inertia_tensor_kg_m2"], np.diag(body.inertia))
            self.assertEqual(record["scale"], state.metadata["tray_scale"])
            self.assertEqual(record["profile_sha256"], bt._TRAY_PRINT_PROFILE_SHA256)
            for _ in range(3):
                mujoco.mj_step(self.model, self.data)
            self.assertTrue(np.all(np.isfinite(self.data.qpos)))
            self.assertTrue(np.all(np.isfinite(self.data.qvel)))

    def test_independent_density_infill_and_scale_coverage(self):
        values = []
        for seed in range(1024):
            record = self.sample(seed).metadata["tray_physics"]
            values.append([record["density_kg_m3"], record["infill_fraction"], record["scale"]])
        values = np.asarray(values)
        for column, bounds in enumerate(((1178, 1302), (0.25, 0.4), (0.95, 1.05))):
            self.assertTrue(np.all((values[:, column] >= bounds[0]) & (values[:, column] <= bounds[1])))
            counts, _ = np.histogram(values[:, column], bins=4, range=bounds)
            self.assertTrue(np.all((counts > 200) & (counts < 315)), counts)
        self.assertLess(np.max(np.abs(np.corrcoef(values, rowvar=False) - np.eye(3))), 0.1)

    def test_ball_pose_hold_and_friction_are_unchanged(self):
        plain = replace(REQUEST, mixture=replace(REQUEST.mixture, tray_print=None))
        for seed in range(16):
            old = self.sample(seed, plain)
            printed = self.sample(seed)
            self.assertEqual(old.object_states, printed.object_states)
            self.assertEqual(old.scale_states, printed.scale_states)
            for key in ("ball_physics", "ball_mixture", "ball_rgba", "tray_rgba", "prompt", "hold_duration_s"):
                self.assertEqual(old.metadata[key], printed.metadata[key])
            heavier = self.sample(
                seed,
                replace(
                    REQUEST,
                    mixture=replace(REQUEST.mixture, tray_print=replace(PRINT, density_kg_m3_range=(1302, 1302))),
                ),
            )
            self.assertEqual(
                printed.metadata["tray_physics"]["infill_fraction"], heavier.metadata["tray_physics"]["infill_fraction"]
            )
            self.assertEqual(printed.metadata["ball_physics"], heavier.metadata["ball_physics"])

    def test_replay_restores_exact_properties_without_rng(self):
        saved = self.sample(6)
        arrays, qpos, qvel = self.arrays(), self.data.qpos.copy(), self.data.qvel.copy()
        raw = json.loads(json.dumps(saved.to_dict()))
        for fresh in (False, True):
            if fresh:
                self.setUp()
            else:
                self.sample(99)
            state = RandomizationState.from_dict(deepcopy(raw))
            with patch.object(np.random, "default_rng", side_effect=AssertionError("replay drew RNG")):
                self.randomizer.apply(self.model, self.data, state)
                self.randomizer.apply(self.model, self.data, state)
            for name, values in arrays.items():
                np.testing.assert_array_equal(getattr(self.model, name), values, err_msg=name)
            np.testing.assert_array_equal(self.data.qpos, qpos)
            np.testing.assert_array_equal(self.data.qvel, qvel)
            self.assertEqual(state.to_dict(), raw)
            self.assertEqual(self.sample(6).to_dict(), saved.to_dict())

    def test_omitted_profile_restores_legacy_mass_com_tensor_and_orientation(self):
        body = self.model.body("ball_tray")
        self.assertEqual(body.mass[0], 0.18)
        body.iquat[:] = [np.cos(np.pi / 8), np.sin(np.pi / 8), 0, 0]
        mujoco.mj_setConst(self.model, self.data)
        default = self.sample(7, None)
        before = self.arrays()
        self.assertAlmostEqual(body.mass[0], 0.18 * default.metadata["tray_scale"] ** 3)
        self.sample(13)
        np.testing.assert_array_equal(body.iquat, [1, 0, 0, 0])
        self.assertEqual(self.sample(7, None).to_dict(), default.to_dict())
        for name, values in before.items():
            np.testing.assert_array_equal(getattr(self.model, name), values, err_msg=name)
        plain = self.sample(7, replace(REQUEST, mixture=replace(REQUEST.mixture, tray_print=None)))
        self.assertNotIn("tray_physics", plain.metadata)
        self.assertAlmostEqual(body.mass[0], 0.18 * plain.metadata["tray_scale"] ** 3)

    def test_invalid_replay_rejected_before_model_or_state_mutation(self):
        original = self.sample(3).to_dict()
        edits = (
            lambda m: m.pop("tray_physics"),
            lambda m: m["tray_physics"].update(profile_sha256="0" * 64),
            lambda m: m["tray_physics"].update(source_geometry_sha256="0" * 64),
            lambda m: m["tray_physics"].update(estimate="weighed"),
            lambda m: m["tray_physics"].update(density_kg_m3=True),
            lambda m: m["tray_physics"].update(density_kg_m3=5000),
            lambda m: m["tray_physics"].update(infill_fraction=float("nan")),
            lambda m: m["tray_physics"].update(mass_kg=0.18),
            lambda m: m["tray_physics"].update(com_m=[0, 0, 0]),
            lambda m: m["tray_physics"].update(inertia_kg_m2=[0.01, 0.01, 0.01]),
            lambda m: m["tray_physics"].update(inertial_quaternion_wxyz=[0, 1, 0, 0]),
            lambda m: m["tray_physics"].update(inertial_quaternion_wxyz=[True, False, False, False]),
            lambda m: m["tray_physics"].update(unknown=1),
            lambda m: m["tray_physics"].pop("assumptions"),
            lambda m: m["ball_sampling"]["mixture"].update(tray_print=None),
        )
        for edit in edits:
            state = RandomizationState.from_dict(deepcopy(original))
            edit(state.metadata)
            before, qpos, qvel = self.arrays(), self.data.qpos.copy(), self.data.qvel.copy()
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                self.randomizer.apply(self.model, self.data, state)
            for name, values in before.items():
                np.testing.assert_array_equal(getattr(self.model, name), values, err_msg=name)
            np.testing.assert_array_equal(self.data.qpos, qpos)
            np.testing.assert_array_equal(self.data.qvel, qvel)


if __name__ == "__main__":
    unittest.main()

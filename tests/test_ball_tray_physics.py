"""CPU ball physics tests using task XML components and native MuJoCo contacts."""

import json
import unittest
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from abc_sim.physics import apply_physics_profile
from abc_sim.randomization.core import RandomizationState
from abc_sim.randomization.requests import BallTrayPhysicsRequest, BallTrayResetRequest
from abc_sim.randomization.tasks import ball_tray as bt

SCENE = Path(bt.__file__).parents[2] / "models/yam_ball_tray_balancing_scene.xml"
# Test-only ranges, not a proposed production distribution.
PHYSICS = BallTrayPhysicsRequest((0.002, 0.012), (0.005, 0.07))
UNIFORM = BallTrayResetRequest(
    large_ball_probability=None, ball_scale_range=(1, 3), ball_color_mode="varied", physics=PHYSICS
)


def fixture_xml(*, pair=True):
    source = ET.parse(SCENE).getroot()
    root = ET.Element("mujoco")
    compiler = deepcopy(source.find("compiler"))
    compiler.attrib.pop("meshdir")
    root.append(compiler)
    defaults = ET.SubElement(root, "default")
    defaults.append(deepcopy(source.find("./default/default[@class='ball_tray_ball']")))
    assets = ET.SubElement(root, "asset")
    for name in ("ball_tray_material", "ball_tray_handle_material", "ball_tray_ball_material"):
        assets.append(deepcopy(source.find(f"./asset/material[@name='{name}']")))
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "geom", name="table_plane", type="plane", size="1 1 .1", friction=".6 .02 .003")
    for name, position in (("ball_tray", "0 0 .003"), ("ball_tray_ball", "0 0 .028")):
        body = deepcopy(source.find(f"./worldbody/body[@name='{name}']"))
        body.set("pos", position)
        world.append(body)
    robot = ET.SubElement(world, "body", name="robot", pos="0 .154 .087")
    ET.SubElement(robot, "freejoint", name="robot_joint")
    ET.SubElement(robot, "geom", name="robot_finger", type="sphere", size=".01", mass=".1", friction="1 .03 .004")
    if pair:
        root.append(deepcopy(source.find("contact")))
    return ET.tostring(root, encoding="unicode")


def contact_values(model, data, first, second):
    ids = {model.geom(first).id, model.geom(second).id}
    matches = [c for c in data.contact if {int(c.geom1), int(c.geom2)} == ids]
    if not matches:
        raise AssertionError(f"No native contact: {first}, {second}")
    return [
        {
            "dim": int(c.dim),
            "friction": c.friction.tolist(),
            "solref": c.solref.tolist(),
            "solreffriction": c.solreffriction.tolist(),
            "solimp": c.solimp.tolist(),
            "includemargin": float(c.includemargin),
        }
        for c in matches
    ]


class BallTrayPhysicsRequestTest(unittest.TestCase):
    def test_json_intervals_and_required_fields(self):
        request = BallTrayResetRequest.from_value(json.loads(json.dumps(asdict(UNIFORM))))
        self.assertEqual(request, UNIFORM)
        self.assertIsInstance(request.ball_scale_range, tuple)
        self.assertIsInstance(request.physics.mass_kg_range, tuple)
        self.assertEqual(BallTrayResetRequest(), BallTrayResetRequest(0.25, "legacy"))
        for missing in ({}, {"mass_kg_range": [0.01, 0.02]}, {"sliding_friction_range": [0, 0.08]}):
            with self.subTest(missing=missing), self.assertRaises(TypeError):
                BallTrayPhysicsRequest.from_value(missing)

    def test_exactly_one_size_mode(self):
        for args in (
            {"large_ball_probability": None},
            {"ball_scale_range": (1, 3)},
            {"large_ball_probability": 0.25, "ball_scale_range": (1, 3)},
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                BallTrayResetRequest(**args)
        self.assertEqual(BallTrayResetRequest(None, "varied", [1, 3]).ball_scale_range, (1.0, 3.0))

    def test_strict_intervals(self):
        invalid = (
            None,
            True,
            "1,3",
            [],
            [1],
            [1, 2, 3],
            [True, 1],
            [1, False],
            ["1", 2],
            [1, float("nan")],
            [1, float("inf")],
            [-1, 1],
            [2, 1],
        )
        for name in ("mass_kg_range", "sliding_friction_range", "inertia_ratio_range"):
            for interval in invalid:
                fields = asdict(PHYSICS)
                fields[name] = interval
                with self.subTest(name=name, interval=interval), self.assertRaises(ValueError):
                    BallTrayPhysicsRequest(**fields)
        for interval in (*invalid, [0, 1]):
            with self.subTest(scale=interval), self.assertRaises(ValueError):
                BallTrayResetRequest(None, "varied", interval)
        for interval in ([0, 0.4], [0.4, 0.7]):
            with self.subTest(ratio=interval), self.assertRaises(ValueError):
                BallTrayPhysicsRequest((0.01, 0.01), (0, 0), interval, "uniform")
        with self.assertRaises(ValueError):
            BallTrayPhysicsRequest.from_value({**asdict(PHYSICS), "density": 450})
        with self.assertRaises(TypeError):
            BallTrayResetRequest(physics=True)

    def test_friction_distribution_validation(self):
        self.assertEqual(PHYSICS.sliding_friction_distribution, "log_uniform")
        for value in ("linear", "", True, None, 2):
            with self.subTest(distribution=value), self.assertRaises(ValueError):
                BallTrayPhysicsRequest((0.01, 0.01), (0.01, 0.08), sliding_friction_distribution=value)
        for interval in ((0, 0), (0, 0.08)):
            with self.subTest(interval=interval), self.assertRaises(ValueError):
                BallTrayPhysicsRequest((0.01, 0.01), interval)
        fixed = BallTrayPhysicsRequest((0.01, 0.01), (0, 0), sliding_friction_distribution="uniform")
        self.assertEqual(bt._sample_sliding_friction(0, fixed), 0)

    def test_log_uniform_bias_and_reproducibility(self):
        uniform = BallTrayPhysicsRequest((0.01, 0.01), (0.001, 0.1), sliding_friction_distribution="uniform")
        logarithmic = BallTrayPhysicsRequest((0.01, 0.01), (0.001, 0.1))
        linear_values = np.array([bt._sample_sliding_friction(seed, uniform) for seed in range(4096)])
        log_values = np.array([bt._sample_sliding_friction(seed, logarithmic) for seed in range(4096)])
        np.testing.assert_array_equal(
            log_values, [bt._sample_sliding_friction(seed, logarithmic) for seed in range(4096)]
        )
        self.assertTrue(np.all((log_values >= 0.001) & (log_values <= 0.1)))
        self.assertTrue(0.46 < np.mean(log_values < 0.01) < 0.54)
        self.assertTrue(0.07 < np.mean(linear_values < 0.01) < 0.12)
        self.assertLess(np.mean(log_values), 0.6 * np.mean(linear_values))


class BallTrayPhysicsTest(unittest.TestCase):
    def setUp(self):
        self.model = mujoco.MjModel.from_xml_string(fixture_xml())
        self.data = mujoco.MjData(self.model)
        self.randomizer = bt.BallTrayBalancingRandomizer()

    def sample(self, seed, request=None):
        mujoco.mj_resetData(self.model, self.data)
        return self.randomizer.randomize(self.model, self.data, seed, request)

    def physics_arrays(self):
        return {
            name: getattr(self.model, name).copy()
            for name in (
                "body_mass",
                "body_inertia",
                "body_ipos",
                "geom_size",
                "geom_pos",
                "geom_friction",
                "pair_friction",
                "pair_solref",
                "pair_solreffriction",
                "pair_solimp",
                "mat_rgba",
            )
        }

    def arrange_contacts(self):
        tray = self.data.joint(bt._BALL_TRAY_TRAY_JOINT).qpos
        radius = self.model.geom("ball_tray_ball_geom").size[0]
        floor_half_z = self.model.geom("ball_tray_floor_collision").size[2]
        tray[:3] = [0, 0, floor_half_z - 0.001]
        self.data.joint(bt._BALL_TRAY_BALL_JOINT).qpos[:3] = [
            0,
            0,
            tray[2] + floor_half_z + radius - 0.0001,
        ]
        handle = self.model.geom("ball_tray_left_handle_collision").pos
        self.data.joint("robot_joint").qpos[:3] = tray[:3] + handle
        mujoco.mj_forward(self.model, self.data)

    def bind_fixture_env(self):
        env = SimpleNamespace(model=self.model, data=self.data, _scene_xml=SCENE, _scene_xml_string=fixture_xml())
        self.randomizer.bind_env(env)
        return env

    def test_factory_prepare_env_corrects_fresh_nominal_ball(self):
        before = self.physics_arrays()
        ball = self.model.body(bt._BALL_TRAY_BALL_BODY).id
        np.testing.assert_array_equal(before["body_inertia"][ball], [0.001] * 3)
        self.randomizer = self.randomizer.clone()
        self.bind_fixture_env()
        # Same hook order as make_env followed by reset(randomize=False).
        self.randomizer.prepare_env()
        self.randomizer.prepare_reset(randomize=False)
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        radius = self.model.geom("ball_tray_ball_geom").size[0]
        expected = 0.4 * self.model.body_mass[ball] * radius**2
        before["body_inertia"][ball] = expected
        for name, value in before.items():
            np.testing.assert_array_equal(getattr(self.model, name), value, err_msg=name)
        self.assertIs(self.randomizer._physics_model, self.model)

    def test_first_nominal_reset_initializes_without_prepare_env_call(self):
        self.bind_fixture_env()
        self.randomizer.prepare_reset(randomize=False)
        ball = self.model.body(bt._BALL_TRAY_BALL_BODY).id
        radius = self.model.geom("ball_tray_ball_geom").size[0]
        np.testing.assert_array_equal(self.model.body_inertia[ball], [0.4 * self.model.body_mass[ball] * radius**2] * 3)

    def test_nominal_reset_preserves_sampled_physics_on_initialized_model(self):
        physics = BallTrayPhysicsRequest((0.004, 0.004), (0.01, 0.01), (0.6, 0.6))
        recorded = self.sample(5, BallTrayResetRequest(None, "varied", (3, 3), physics))
        before, record = self.physics_arrays(), deepcopy(recorded.to_dict())
        self.bind_fixture_env()
        for _ in range(2):
            self.randomizer.prepare_env()
            self.randomizer.prepare_reset(randomize=False)
            mujoco.mj_resetData(self.model, self.data)
            mujoco.mj_forward(self.model, self.data)
            for name, value in before.items():
                np.testing.assert_array_equal(getattr(self.model, name), value, err_msg=name)
        self.assertEqual(recorded.to_dict(), record)

    def test_nominal_reset_preserves_restored_physics(self):
        recorded = RandomizationState.from_dict(json.loads(json.dumps(self.sample(4, UNIFORM).to_dict())))
        before = self.physics_arrays()
        self.setUp()
        self.randomizer.apply(self.model, self.data, recorded)
        self.bind_fixture_env()
        self.randomizer.prepare_reset(randomize=False)
        for name, value in before.items():
            np.testing.assert_array_equal(getattr(self.model, name), value, err_msg=name)

    def test_replaced_model_is_initialized_without_mutating_previous_model(self):
        self.sample(6, UNIFORM)
        old_model, old_arrays = self.model, self.physics_arrays()
        env = self.bind_fixture_env()
        env.model = mujoco.MjModel.from_xml_string(fixture_xml())
        env.data = mujoco.MjData(env.model)
        self.randomizer.prepare_reset(randomize=False)
        ball = env.model.body(bt._BALL_TRAY_BALL_BODY).id
        radius = env.model.geom("ball_tray_ball_geom").size[0]
        np.testing.assert_array_equal(env.model.body_inertia[ball], [0.4 * env.model.body_mass[ball] * radius**2] * 3)
        self.assertIs(self.randomizer._physics_model, env.model)
        for name, value in old_arrays.items():
            np.testing.assert_array_equal(getattr(old_model, name), value, err_msg=name)

    def test_randomized_reset_preparation_does_not_apply_nominal_physics(self):
        before = self.physics_arrays()
        self.bind_fixture_env()
        self.randomizer.prepare_reset(randomize=True, request=UNIFORM, seed=3)
        for name, value in before.items():
            np.testing.assert_array_equal(getattr(self.model, name), value, err_msg=name)
        self.assertIsNone(self.randomizer._physics_model)

    def test_nominal_preparation_requires_bound_environment(self):
        with self.assertRaisesRegex(RuntimeError, "Bind"):
            self.randomizer.prepare_env()

    def test_explicit_pair_matches_automatic_contact_parameters(self):
        values = []
        for pair in (False, True):
            model = mujoco.MjModel.from_xml_string(fixture_xml(pair=pair))
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            values.append(contact_values(model, data, "ball_tray_ball_geom", "ball_tray_floor_collision"))
        self.assertEqual(values[0], values[1])
        self.assertEqual(values[0][0]["dim"], 6)
        self.assertEqual(values[0][0]["friction"], [0.08, 0.08, 1e-5, 1e-5, 1e-5])

    def test_default_corrects_only_ball_inertia_with_legacy_mass_scaling(self):
        body = self.model.body(bt._BALL_TRAY_BALL_BODY).id
        initial_mass = self.model.body_mass[body]
        initial_other = self.physics_arrays()
        np.testing.assert_array_equal(self.model.body_inertia[body], [0.001] * 3)
        state = self.sample(6)
        scale = state.scale_states[bt._BALL_TRAY_BALL_JOINT]
        radius = self.model.geom("ball_tray_ball_geom").size[0]
        self.assertEqual(self.model.body_mass[body], initial_mass * scale**3)
        np.testing.assert_array_equal(self.model.body_inertia[body], [0.4 * initial_mass * scale**3 * radius**2] * 3)
        np.testing.assert_array_equal(self.model.geom_friction, initial_other["geom_friction"])
        np.testing.assert_array_equal(self.model.pair_friction, initial_other["pair_friction"])
        robot = self.model.body("robot").id
        for name in ("body_mass", "body_inertia", "body_ipos"):
            np.testing.assert_array_equal(getattr(self.model, name)[robot], initial_other[name][robot])

    def test_uniform_size_and_independent_physics_coverage(self):
        values = []
        for seed in range(1024):
            state = self.sample(seed, UNIFORM)
            phys = state.metadata["ball_physics"]
            values.append(
                [
                    state.metadata["ball_scale"],
                    phys["mass_kg"],
                    phys["inertia_ratio"],
                    phys["ball_floor_contact"]["friction"][0],
                ]
            )
            self.assertEqual(state.metadata["ball_size_mode"], "uniform")
            self.assertEqual(state.metadata["large_ball"], values[-1][0] >= 2)
        values = np.asarray(values)
        for column, interval in enumerate(
            ((1, 3), PHYSICS.mass_kg_range, PHYSICS.inertia_ratio_range, PHYSICS.sliding_friction_range)
        ):
            self.assertTrue(np.all((values[:, column] >= interval[0]) & (values[:, column] <= interval[1])))
            samples, bounds = (
                (np.log(values[:, column]), np.log(interval)) if column == 3 else (values[:, column], interval)
            )
            counts, _ = np.histogram(samples, bins=4, range=bounds)
            self.assertTrue(np.all((counts > 200) & (counts < 315)), counts)
        corr = np.corrcoef(values, rowvar=False)
        self.assertLess(np.max(np.abs(corr - np.eye(4))), 0.1)
        self.assertLess(values[:, 0].min(), 1.02)
        self.assertGreater(values[:, 0].max(), 2.98)

    def test_equal_bounds_and_independent_streams(self):
        for seed in range(16):
            small = self.sample(seed, BallTrayResetRequest(None, "varied", (1, 1), PHYSICS))
            large = self.sample(seed, BallTrayResetRequest(None, "varied", (3, 3), PHYSICS))
            for key in ("mass_kg", "inertia_ratio", "ball_floor_contact"):
                self.assertEqual(small.metadata["ball_physics"][key], large.metadata["ball_physics"][key])
            for key in ("tray_position", "hold_duration_s", "ball_rgba", "tray_rgba"):
                self.assertEqual(small.metadata[key], large.metadata[key])
            fixed = BallTrayPhysicsRequest((0.004, 0.004), (0.01, 0.01), (0.4, 0.4))
            state = self.sample(seed, BallTrayResetRequest(None, "varied", (2, 2), fixed))
            self.assertEqual(state.metadata["ball_physics"]["mass_kg"], 0.004)
            self.assertEqual(state.metadata["ball_scale"], 2)
            self.assertEqual(state.metadata["ball_physics"]["inertia_ratio"], 0.4)
            self.assertEqual(
                state.to_dict(), self.sample(seed, BallTrayResetRequest(None, "varied", (2, 2), fixed)).to_dict()
            )

    def test_mass_stream_does_not_change_ratio_or_friction(self):
        original = self.sample(7, UNIFORM).metadata["ball_physics"]
        changed = BallTrayPhysicsRequest((0.02, 0.02), PHYSICS.sliding_friction_range)
        result = self.sample(7, BallTrayResetRequest(None, "varied", (1, 3), changed)).metadata["ball_physics"]
        self.assertEqual(original["inertia_ratio"], result["inertia_ratio"])
        self.assertEqual(original["ball_floor_contact"], result["ball_floor_contact"])

    def test_effective_low_friction_and_other_contacts_unchanged(self):
        unrelated = []
        for friction in (0.01, 0.07):
            request = BallTrayResetRequest(
                None, "varied", (2, 2), BallTrayPhysicsRequest((0.004, 0.004), (friction, friction))
            )
            state = self.sample(3, request)
            self.arrange_contacts()
            actual = contact_values(self.model, self.data, "ball_tray_ball_geom", "ball_tray_floor_collision")[0]
            self.assertEqual(actual["friction"][:2], [friction, friction])
            self.assertEqual(
                actual["friction"], state.metadata["ball_physics"]["ball_floor_contact"]["effective_friction"]
            )
            for name in ("ball_tray_ball_geom", "ball_tray_floor_collision"):
                self.assertEqual(self.model.geom(name).friction.tolist(), [0.08, 1e-5, 1e-6])
            unrelated.append(
                (
                    contact_values(self.model, self.data, "ball_tray_floor_collision", "table_plane"),
                    contact_values(self.model, self.data, "ball_tray_left_handle_collision", "robot_finger"),
                    actual["dim"],
                    actual["solref"],
                    actual["solimp"],
                    actual["friction"][2:],
                )
            )
        self.assertEqual(unrelated[0], unrelated[1])

    def test_profile_does_not_override_sampled_low_friction(self):
        apply_physics_profile(self.model, "round2_low_friction_v1")
        state = self.sample(6, UNIFORM)
        self.arrange_contacts()
        contact = contact_values(self.model, self.data, "ball_tray_ball_geom", "ball_tray_floor_collision")[0]
        self.assertEqual(
            contact["friction"], state.metadata["ball_physics"]["ball_floor_contact"]["effective_friction"]
        )

    def test_uniform_zero_records_configured_and_effective_friction(self):
        physics = BallTrayPhysicsRequest((0.004, 0.004), (0, 0), sliding_friction_distribution="uniform")
        state = self.sample(0, BallTrayResetRequest(None, "varied", (1, 1), physics))
        self.arrange_contacts()
        contact = contact_values(self.model, self.data, "ball_tray_ball_geom", "ball_tray_floor_collision")[0]
        recorded = state.metadata["ball_physics"]["ball_floor_contact"]
        self.assertEqual(recorded["friction"][:2], [0, 0])
        self.assertEqual(contact["friction"], recorded["effective_friction"])
        self.assertEqual(contact["friction"][:2], [mujoco.mjMINMU] * 2)

    def test_repeated_reset_restores_default_physics_without_drift(self):
        expected = self.sample(12).to_dict()
        arrays = self.physics_arrays()
        for seed in range(12):
            self.sample(seed, UNIFORM)
        self.assertEqual(self.sample(12).to_dict(), expected)
        for name, value in arrays.items():
            np.testing.assert_array_equal(getattr(self.model, name), value)

    def test_serialized_restore_uses_exact_physics_and_no_rng(self):
        saved = self.sample(5, UNIFORM)
        arrays, qpos, qvel = self.physics_arrays(), self.data.qpos.copy(), self.data.qvel.copy()
        raw = json.loads(json.dumps(saved.to_dict()))
        self.assertEqual(raw["metadata"]["ball_physics"]["sampling"], json.loads(json.dumps(asdict(PHYSICS))))
        self.sample(9)
        for fresh in (False, True):
            if fresh:
                self.setUp()
            restored = RandomizationState.from_dict(deepcopy(raw))
            with patch.object(np.random, "default_rng", side_effect=AssertionError("resampled")):
                for _ in range(2):
                    self.randomizer.apply(self.model, self.data, restored)
            for name, value in arrays.items():
                np.testing.assert_array_equal(getattr(self.model, name), value, err_msg=name)
            np.testing.assert_array_equal(self.data.qpos, qpos)
            np.testing.assert_array_equal(self.data.qvel, qvel)
            self.assertEqual(restored.to_dict(), raw)

    def test_uniform_distribution_restores_without_resampling(self):
        physics = BallTrayPhysicsRequest((0.002, 0.01), (0, 0.07), sliding_friction_distribution="uniform")
        raw = json.loads(json.dumps(self.sample(15, BallTrayResetRequest(None, "varied", (1, 3), physics)).to_dict()))
        arrays = self.physics_arrays()
        self.sample(10, UNIFORM)
        with patch.object(np.random, "default_rng", side_effect=AssertionError("resampled")):
            self.randomizer.apply(self.model, self.data, RandomizationState.from_dict(raw))
        for name, value in arrays.items():
            np.testing.assert_array_equal(getattr(self.model, name), value)
        self.assertEqual(raw["metadata"]["ball_physics"]["sampling"]["sliding_friction_distribution"], "uniform")

    def test_invalid_or_legacy_restore_rejected_before_mutation(self):
        raw = json.loads(json.dumps(self.sample(3, UNIFORM).to_dict()))
        edits = (
            lambda p: p.pop("revision"),
            lambda p: p.pop("sampling"),
            lambda p: p.update(mass_kg=float("nan")),
            lambda p: p.update(mass_kg=True),
            lambda p: p.update(inertia_ratio=0.8),
            lambda p: p.update(inertia_kg_m2=[0.001] * 3),
            lambda p: p["ball_floor_contact"].update(solref=[0.1, 1]),
            lambda p: p["ball_floor_contact"].update(friction=[0.01, 0.02, 1e-5, 1e-6, 1e-6]),
            lambda p: p["ball_floor_contact"].update(effective_friction=[0] * 5),
        )
        for edit in edits:
            state = RandomizationState.from_dict(deepcopy(raw))
            edit(state.metadata["ball_physics"])
            before = self.physics_arrays()
            with self.assertRaises((ValueError, TypeError)):
                self.randomizer.apply(self.model, self.data, state)
            for name, value in before.items():
                np.testing.assert_array_equal(getattr(self.model, name), value)
        state = RandomizationState.from_dict(deepcopy(raw))
        state.metadata.pop("ball_physics")
        with self.assertRaisesRegex(ValueError, "legacy inertia"):
            self.randomizer.apply(self.model, self.data, state)

    def test_duplicate_pair_and_invalid_size_metadata_rejected(self):
        tree = ET.fromstring(fixture_xml())
        duplicate = deepcopy(tree.find("./contact/pair"))
        duplicate.set("name", "duplicate_ball_floor")
        tree.find("contact").append(duplicate)
        model = mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
        with self.assertRaisesRegex(ValueError, "exactly one"):
            bt.BallTrayBalancingRandomizer().randomize(model, mujoco.MjData(model), 1, UNIFORM)
        raw = self.sample(3, UNIFORM).to_dict()
        raw["metadata"]["ball_size_mode"] = "legacy_mixture"
        with self.assertRaisesRegex(ValueError, "size mode"):
            self.randomizer.apply(self.model, self.data, RandomizationState.from_dict(raw))

    def test_missing_pair_and_contact_override_fail_closed(self):
        model = mujoco.MjModel.from_xml_string(fixture_xml(pair=False))
        mass = model.body_mass.copy()
        with self.assertRaisesRegex(ValueError, "named"):
            bt.BallTrayBalancingRandomizer().randomize(model, mujoco.MjData(model), 0, UNIFORM)
        np.testing.assert_array_equal(model.body_mass, mass)
        self.model.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_OVERRIDE
        with self.assertRaisesRegex(ValueError, "overrides"):
            self.sample(0, UNIFORM)


if __name__ == "__main__":
    unittest.main()

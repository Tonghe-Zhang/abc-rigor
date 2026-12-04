"""Material changes reach compiled physics and replay without leaking resets."""

import copy
import gc
import json
import unittest
import weakref

import mujoco
import numpy as np

import abc_sim
from abc_sim.physics import PhysicsProfile
from abc_sim.randomization.assets.drawer_properties import (
    DRAWER_MATERIALS,
    HANDLE_MATERIALS,
    SLIDE_PROFILES,
    DrawerPropertiesCfg,
    _NATIVE_PROPERTIES,
    apply_properties,
    bind_properties,
    validate_properties,
)
from abc_sim.randomization.core import RandomizationState
from abc_sim.randomization.requests import MultiDrawerSearchResetRequest
from abc_sim.randomization.tasks.multi_drawer_search import MultiDrawerSearchRandomizer
from abc_sim.task_specs import get_task_spec


def toy_model():
    """A slide and a high-grip finger proxy exercise resolved physical forces."""
    model = mujoco.MjModel.from_xml_string("""
      <mujoco><option timestep=".001" gravity="0 0 0" integrator="implicitfast"/>
      <asset><material name="short_cabinet_wood"/>
        <material name="short_cabinet_handle"/></asset>
      <worldbody>
        <body name="drawer_stack_1" pos="0 0 0">
          <joint name="slide" type="slide" axis="1 0 0" range="0 .216"
            frictionloss=".15" damping="3.5"/>
          <inertial pos="0 0 0" mass=".38" diaginertia=".002 .002 .002"/>
          <geom name="drawer_stack_1_surface" type="sphere" size=".01"
            pos="0 0 .1" material="short_cabinet_wood" friction="1.5 .1 .01"/>
          <geom name="drawer_stack_1_handle_collision" type="sphere" size=".01"
            material="short_cabinet_handle" friction="3 .1 .01" priority="2"/>
        </body>
        <body name="finger" pos="0 .018 0"><freejoint/>
          <geom name="finger_contact" type="sphere" size=".01"
            mass=".01" friction="4 .1 .01" priority="2"/>
        </body>
      </worldbody></mujoco>""")
    bind_properties(model, ("slide",))
    return model


def parameters(model):
    return {
        key: getattr(model, key).copy()
        for key in (
            "body_mass",
            "body_inertia",
            "body_invweight0",
            "dof_M0",
            "dof_damping",
            "dof_frictionloss",
            "geom_friction",
            "geom_priority",
            "mat_rgba",
            "mat_texid",
            "mat_specular",
            "mat_shininess",
            "mat_reflectance",
        )
    }


class DrawerPropertiesTest(unittest.TestCase):
    def test_task_material_defaults_do_not_alias_caller_options(self):
        spec = get_task_spec("multi_drawer_search_2_shaped")
        typed = spec.resolve_reset_request(MultiDrawerSearchResetRequest())
        self.assertEqual(typed["drawer_properties"]["slide_profile"], "medium")
        explicit_native = spec.resolve_reset_request({"drawer_properties": None})
        self.assertIsNone(explicit_native["drawer_properties"])
        for request in (spec.reset_request_options(), spec.resolve_reset_request({})):
            request["drawer_properties"]["slide_profile"] = "firm"
            self.assertEqual(
                spec.resolve_reset_request(None)["drawer_properties"]["slide_profile"],
                "medium",
            )

    def test_settings_are_strict_and_records_do_not_alias_presets(self):
        for kwargs in (
            {"drawer_material": "stone"},
            {"handle_material": True},
            {"slide_profile": 1},
            {"slide_profile": "randomized"},
        ):
            with self.assertRaises(ValueError):
                DrawerPropertiesCfg(**kwargs)
        with self.assertRaises(TypeError):
            MultiDrawerSearchResetRequest(drawer_properties="wood")
        cfg = DrawerPropertiesCfg("plastic", "metal", "medium")
        parsed = MultiDrawerSearchResetRequest.from_value(
            {"drawer_properties": vars(cfg)}
        )
        self.assertEqual(parsed.drawer_properties, cfg)
        record = cfg.sample(7)
        record["drawer_parameters"]["rgba"][0] = 0
        with self.assertRaises(ValueError):
            validate_properties(record)
        self.assertEqual(cfg.sample(7)["drawer_parameters"]["rgba"][0], 0.83)
        record = DrawerPropertiesCfg(slide_profile="firm").sample(0)
        record["slide_parameters"]["frictionloss_N"] = True
        with self.assertRaises(ValueError):
            validate_properties(record)

    def test_random_presets_are_deterministic_and_cover_every_family(self):
        cfg = DrawerPropertiesCfg("random", "random", "random")
        records = [cfg.sample(seed) for seed in range(64)]
        self.assertEqual(records, [cfg.sample(seed) for seed in range(64)])
        for key, expected in (
            ("drawer_material", DRAWER_MATERIALS),
            ("handle_material", HANDLE_MATERIALS),
            ("slide_profile", SLIDE_PROFILES),
        ):
            self.assertEqual({record[key] for record in records}, set(expected))
        for record in records:
            validate_properties(json.loads(json.dumps(record)))

    def test_material_contact_coefficient_wins_over_high_grip_finger(self):
        model = toy_model()
        data = mujoco.MjData(model)
        for material, values in HANDLE_MATERIALS.items():
            apply_properties(
                model, DrawerPropertiesCfg(handle_material=material).sample(0), None
            )
            mujoco.mj_forward(model, data)
            contacts = [
                contact
                for contact in data.contact[: data.ncon]
                if set(contact.geom)
                == {
                    model.geom("drawer_stack_1_handle_collision").id,
                    model.geom("finger_contact").id,
                }
            ]
            self.assertEqual(len(contacts), 1)
            np.testing.assert_allclose(contacts[0].friction[:2], values["friction"])
        cap = PhysicsProfile("test_cap", 0.4)
        apply_properties(
            model, DrawerPropertiesCfg(handle_material="rubber").sample(0), cap
        )
        mujoco.mj_forward(model, data)
        np.testing.assert_allclose(data.contact[0].friction[:2], 0.4)

    def test_slide_presets_produce_the_declared_force_and_breakaway(self):
        model = toy_model()
        model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
        dof = model.joint("slide").dofadr[0]
        adr = model.joint("slide").qposadr[0]
        for profile, values in SLIDE_PROFILES.items():
            apply_properties(
                model, DrawerPropertiesCfg(slide_profile=profile).sample(0), None
            )
            data = mujoco.MjData(model)
            data.qpos[adr], data.qvel[dof] = 0.1, 0.1
            resistance = values["frictionloss_N"] + values["damping_Ns_per_m"] * 0.1
            data.qfrc_applied[dof] = resistance
            mujoco.mj_forward(model, data)
            self.assertAlmostEqual(
                data.qfrc_passive[dof], -values["damping_Ns_per_m"] * 0.1
            )
            self.assertAlmostEqual(
                data.qfrc_constraint[dof], -values["frictionloss_N"], places=5
            )
            self.assertAlmostEqual(data.qacc[dof], 0, places=4)
            data = mujoco.MjData(model)
            data.qpos[adr] = 0.1
            data.qfrc_applied[dof] = values["frictionloss_N"] * 0.5
            for _ in range(200):
                mujoco.mj_step(model, data)
            self.assertLess(abs(data.qpos[adr] - 0.1), 0.001)
            data.qfrc_applied[dof] = values["frictionloss_N"] + 0.5
            for _ in range(200):
                mujoco.mj_step(model, data)
            self.assertGreater(data.qpos[adr] - 0.1, 0.005)

    def test_native_cache_does_not_keep_models_alive(self):
        model = toy_model()
        ref = weakref.ref(model)
        count = len(_NATIVE_PROPERTIES)
        del model
        gc.collect()
        self.assertIsNone(ref())
        self.assertLess(len(_NATIVE_PROPERTIES), count)

    def test_actual_scene_replay_and_native_restore_preserve_layout(self):
        env = abc_sim.make_env("multi_drawer_search_2_shaped", render_cameras=False)
        fresh = abc_sim.make_env("multi_drawer_search_2_shaped", render_cameras=False)
        try:
            _, info = env.reset(
                seed=0, options={"randomization": {"drawer_properties": None}}
            )
            native_record = copy.deepcopy(info["randomization"].to_dict())
            native = parameters(env.model)
            qpos = env.data.qpos.copy()
            cfg = {
                "drawer_material": "painted_metal",
                "handle_material": "rubber",
                "slide_profile": "firm",
            }
            _, info = env.reset(
                seed=0, options={"randomization": {"drawer_properties": cfg}}
            )
            record = json.loads(json.dumps(info["randomization"].to_dict()))
            properties = record["metadata"].pop("drawer_properties")
            self.assertEqual(record, json.loads(json.dumps(native_record)))
            record["metadata"]["drawer_properties"] = properties
            np.testing.assert_array_equal(env.data.qpos, qpos)
            changed = parameters(env.model)
            for name in info["randomization"].metadata["drawer_joints"]:
                joint = env.model.joint(name)
                body = int(env.model.jnt_bodyid[joint.id])
                self.assertAlmostEqual(env.model.body_mass[body], 0.57)
                np.testing.assert_allclose(
                    env.model.body_inertia[body], 1.5 * native["body_inertia"][body]
                )
                self.assertEqual(env.model.dof_frictionloss[joint.dofadr[0]], 1.0)
            self.assertTrue(
                (
                    env.model.mat_texid[env.model.material("short_cabinet_wood").id]
                    == -1
                ).all()
            )
            saved = RandomizationState.from_dict(record)
            fresh._task_randomizer.apply(fresh.model, fresh.data, saved)
            for key, expected in changed.items():
                np.testing.assert_allclose(
                    getattr(fresh.model, key), expected, err_msg=key
                )
            env.reset(randomize=False)
            for key, expected in changed.items():
                np.testing.assert_allclose(
                    getattr(env.model, key), expected, err_msg=key
                )
            # A new replay owner must still restore the model's original values.
            restorer = MultiDrawerSearchRandomizer()
            restorer.bind_env(env)
            restorer.apply(
                env.model, env.data, RandomizationState.from_dict(native_record)
            )
            for key, expected in native.items():
                np.testing.assert_allclose(
                    getattr(env.model, key), expected, err_msg=key
                )
            np.testing.assert_array_equal(env.data.qpos, qpos)
        finally:
            env.close()
            fresh.close()

    def test_shaped_defaults_vary_materials_with_medium_resistance_on_every_drawer(
        self,
    ):
        env = abc_sim.make_env("multi_drawer_search_2_shaped", render_cameras=False)
        seen_drawers, seen_handles = set(), set()
        try:
            for seed in range(12):
                _, info = env.reset(seed=seed)
                metadata = info["randomization"].metadata
                self.assertEqual(metadata["stack_count"], 2)
                self.assertEqual(metadata["drawer_count"], 6)
                record = metadata["drawer_properties"]
                self.assertEqual(record["slide_profile"], "medium")
                seen_drawers.add(record["drawer_material"])
                seen_handles.add(record["handle_material"])
                for name in metadata["drawer_joints"]:
                    dof = env.model.joint(name).dofadr[0]
                    self.assertEqual(env.model.dof_frictionloss[dof], 0.5)
                    self.assertEqual(env.model.dof_damping[dof], 3.5)
            self.assertEqual(seen_drawers, set(DRAWER_MATERIALS))
            self.assertEqual(seen_handles, set(HANDLE_MATERIALS))
        finally:
            env.close()

    def test_bad_property_record_is_rejected_before_physics_changes(self):
        env = abc_sim.make_env("multi_drawer_search_2_shaped", render_cameras=False)
        try:
            _, info = env.reset(
                seed=0,
                options={
                    "randomization": {"drawer_properties": {"slide_profile": "medium"}}
                },
            )
            bad = copy.deepcopy(info["randomization"])
            bad.metadata["drawer_properties"]["slide_parameters"][
                "damping_Ns_per_m"
            ] = 0.0
            original, qpos = parameters(env.model), env.data.qpos.copy()
            with self.assertRaises(ValueError):
                env._task_randomizer.apply(env.model, env.data, bad)
            for key, expected in original.items():
                np.testing.assert_array_equal(getattr(env.model, key), expected)
            np.testing.assert_array_equal(env.data.qpos, qpos)
        finally:
            env.close()

    def test_missing_material_assets_reject_replay_before_model_or_data_changes(self):
        from tests.test_multi_drawer_scene import _env

        env = _env()
        try:
            _, info = env.reset(seed=0)
            record = copy.deepcopy(info["randomization"])
            record.metadata["drawer_properties"] = DrawerPropertiesCfg(
                "plastic", "rubber", "medium"
            ).sample(0)
            original, qpos = parameters(env.model), env.data.qpos.copy()
            env.data.time = 12.0
            with self.assertRaises(KeyError):
                env._task_randomizer.apply(env.model, env.data, record)
            self.assertEqual(env.data.time, 12.0)
            for key, expected in original.items():
                np.testing.assert_array_equal(getattr(env.model, key), expected)
            np.testing.assert_array_equal(env.data.qpos, qpos)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()

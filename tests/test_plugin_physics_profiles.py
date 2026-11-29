"""Factory physics profiles are applied before dynamics and survive model cache/rebuild paths."""

from __future__ import annotations

import importlib
import sys
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from abc_sim.physics import PhysicsProfile, apply_physics_profile

XML = """
<mujoco><worldbody>
  <body name="fixture" pos="0 0 1"><freejoint name="fixture_free"/>
    <geom name="fixture_geom" type="sphere" size=".03" friction="3 .2 .03"/>
  </body>
  <body name="container" pos="0 0 2"><freejoint name="container_free"/>
    <geom name="container_geom" type="sphere" size=".03" friction="4 .3 .04"/>
  </body>
</worldbody>
<contact><pair geom1="fixture_geom" geom2="container_geom" friction="4 5 .6 .07 .08"/></contact>
</mujoco>
"""


@pytest.fixture
def plugins(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "plugins"))
    return importlib.import_module("abc_tongs_tasks"), importlib.import_module("abc_cap_tasks")


@pytest.mark.parametrize("profile", [None, "round2_low_friction_v1", PhysicsProfile("custom", 0.8)])
def test_factories_forward_and_report_physics_profile(plugins, monkeypatch, profile):
    tongs, cap = plugins
    monkeypatch.setattr(tongs.TongsAbcEnv, "_build", lambda *args: None)
    monkeypatch.setattr(cap.CapAbcEnv, "_build", lambda *args: None)
    for factory in (tongs._factory("pp"), cap._make):
        env = factory(physics_profile=profile)
        expected = (
            None
            if profile is None
            else (
                profile.to_dict()
                if isinstance(profile, PhysicsProfile)
                else {"name": "round2_low_friction_v1", "sliding_friction_cap": 1.5}
            )
        )
        assert env.physics_profile_metadata() == expected


def test_tongs_profile_follows_asset_draws_and_none_restores_native_behavior(plugins, monkeypatch):
    tongs, _ = plugins

    class BreadEnvV3:
        def _apply_friction(self):
            self.model.geom_friction[:, 0] = 3.0

    monkeypatch.setitem(sys.modules, "bread_env_v3", SimpleNamespace(BreadEnvV3=BreadEnvV3))
    env = BreadEnvV3()
    env.model = mujoco.MjModel.from_xml_string(XML)
    original_geom_tail = env.model.geom_friction[:, 1:].copy()
    original_pair_tail = env.model.pair_friction[:, 2:].copy()
    tongs._install_physics_hook("round2_low_friction_v1")
    env._apply_friction()
    assert np.all(env.model.geom_friction[:, 0] == 1.5)
    assert np.all(env.model.pair_friction[:, :2] == 1.5)
    np.testing.assert_array_equal(env.model.geom_friction[:, 1:], original_geom_tail)
    np.testing.assert_array_equal(env.model.pair_friction[:, 2:], original_pair_tail)
    # Another episode must unwrap the old hook instead of retaining its previous profile.
    env.model = mujoco.MjModel.from_xml_string(XML)
    tongs._install_physics_hook(None)
    env._apply_friction()
    assert np.all(env.model.geom_friction[:, 0] == 3)
    np.testing.assert_array_equal(env.model.pair_friction[0], [4, 5, 0.6, 0.07, 0.08])


@pytest.mark.parametrize("source_arena", [21 << 20, 256 << 20])
def test_cap_cache_is_profile_specific_and_allocates_before_composition(plugins, monkeypatch, tmp_path, source_arena):
    _, cap = plugins
    port = tmp_path / "portable"
    (port / "variants").mkdir(parents=True)
    (port / "variants/catalog.json").write_text("{}")
    (port / "variants/audit.json").write_text("[]")
    composed = []
    jarvar = SimpleNamespace(rebuild=lambda model: mujoco.MjSpec.from_string(XML))

    def compose(spec, variant, *, physical_gripper):
        composed.append(spec.memory)
        assert physical_gripper == "linear"
        assert spec.memory == max(source_arena, cap.CAP_ARENA_BYTES)
        return spec

    def build_scene(directory, **kwargs):
        spec = jarvar.rebuild(SimpleNamespace(narena=source_arena))
        model = spec.compile()
        np.savez(Path(directory) / "replay.npz", qpos0=model.qpos0)
        return model, {}

    jarvar.build_scene = build_scene
    monkeypatch.setattr(cap, "_CACHE", OrderedDict())
    monkeypatch.setattr(cap, "_work_port", lambda: str(port))
    monkeypatch.setattr(cap, "_jarvar", lambda port: jarvar)
    monkeypatch.setattr(cap, "sample_layout", lambda *args: ([], []))
    monkeypatch.setattr(cap.abc_hw, "compose", compose)
    native = cap.build(0)
    capped = cap.build(0, physics_profile="round2_low_friction_v1")
    assert cap.build(0, physics_profile="round2_low_friction_v1") is capped
    assert native is not capped and len(composed) == 2
    assert np.all(native["model"].geom_friction[:, 0] > 1.5)
    assert np.all(capped["model"].geom_friction[:, 0] == 1.5)
    assert np.all(capped["model"].pair_friction[:, :2] == 1.5)
    np.testing.assert_array_equal(capped["model"].pair_friction[:, 2:], native["model"].pair_friction[:, 2:])
    assert capped["model"].narena >= max(source_arena, cap.CAP_ARENA_BYTES)


def test_cap_fixture_recompile_retains_profile_before_new_data(plugins, monkeypatch):
    _, cap = plugins
    profile = PhysicsProfile("fixture", 1.2)
    spec = mujoco.MjSpec.from_string(XML)
    model = spec.compile()
    apply_physics_profile(model, profile)
    body = model.body("fixture").id
    geom = model.geom("fixture_geom").id
    group = SimpleNamespace(roots=[body], bodies=[body], geoms=[geom], names=["fixture"])
    monkeypatch.setattr(cap, "_fixture_group", lambda *args: group)
    scene = dict(
        model=model,
        spec=spec,
        R={"qpos0": model.qpos0.copy(), "actuator_ids": np.zeros(0, int)},
        physics_profile=profile,
    )
    rebuilt = cap.without_fixture(scene, root="fixture")
    assert rebuilt is cap.without_fixture(scene, root="fixture")
    assert np.all(rebuilt["model"].geom_friction[:, 0] == 1.2)
    np.testing.assert_array_equal(rebuilt["model"].geom_friction[0, 1:], [0.3, 0.04])

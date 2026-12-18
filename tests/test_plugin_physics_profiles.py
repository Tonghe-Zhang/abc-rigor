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
    env.tongs_model = "legacy"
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


def _fleet_env(monkeypatch):
    class BreadEnvV3:
        def _apply_friction(self):
            pass

    monkeypatch.setitem(sys.modules, "bread_env_v3", SimpleNamespace(BreadEnvV3=BreadEnvV3))
    pads = [f"{arm}_tip_{side}_pad" for arm in ("left", "right") for side in ("left", "right")]
    geoms = "".join(f'<geom name="{name}" type="sphere" size=".01"/>' for name in pads)
    pairs = "".join(
        f'<pair geom1="{name}" geom2="tongs_arm" condim="6" friction="1.3 1.3 .05 .0001 .0001"/>' for name in pads
    )
    env = BreadEnvV3()
    env.model = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody>"
        + geoms
        + '<geom name="tongs_arm" type="sphere" size=".01"/>'
        + '<geom name="tongs_visual" type="sphere" size=".01" contype="0" conaffinity="0"/>'
        + '<geom name="table" type="plane" size="1 1 .1"/></worldbody><contact>'
        + pairs
        + '<pair geom1="left_tip_left_pad" geom2="table" friction="2 2 .2 .03 .03"/>'
        + "</contact></mujoco>"
    )
    env.pad_geoms = pads
    env.tongs_model = "r3c4"
    env.tongs_physics = "fleet"
    env.tphys = {"contact_cal": {"gripper_pad_tongs_pair_mu": 1.2383}}
    return env


def test_tongs_fleet_draw_reaches_all_explicit_pairs_before_profile(plugins, monkeypatch):
    tongs, _ = plugins
    env = _fleet_env(monkeypatch)
    baseline = env.model.pair_friction.copy()
    tongs._install_physics_hook(None)
    env._apply_friction()
    ids = tongs._pad_tongs_pairs(env)
    assert len(ids) == 4
    np.testing.assert_allclose(env.model.pair_friction[ids, :2], 1.2383)
    np.testing.assert_array_equal(env.model.pair_friction[:, 2:], baseline[:, 2:])
    other = np.setdiff1d(np.arange(env.model.npair), ids)
    np.testing.assert_array_equal(env.model.pair_friction[other], baseline[other])
    # The second draw must replace the first; the global profile runs last.
    env.tphys["contact_cal"]["gripper_pad_tongs_pair_mu"] = 1.45
    tongs._install_physics_hook(PhysicsProfile("fixture", 1.2))
    env._apply_friction()
    np.testing.assert_allclose(env.model.pair_friction[ids, :2], 1.2)
    np.testing.assert_array_equal(env.model.pair_friction[:, 2:], baseline[:, 2:])


@pytest.mark.parametrize("mode", ["variant", "legacy"])
def test_tongs_nonfleet_preserves_asset_contacts(plugins, monkeypatch, mode):
    tongs, _ = plugins
    env = _fleet_env(monkeypatch)
    env.tongs_physics = "variant"
    env.tphys = {}
    if mode == "legacy":
        env.tongs_model = "legacy"
        env.tphys = None
    before = env.model.pair_friction.copy()
    tongs._install_physics_hook(None)
    env._apply_friction()
    np.testing.assert_array_equal(env.model.pair_friction, before)


@pytest.mark.parametrize("problem", ["missing_draw", "invalid_draw", "missing_pad_pair"])
def test_tongs_fleet_rejects_incomplete_calibration(plugins, monkeypatch, problem):
    tongs, _ = plugins
    env = _fleet_env(monkeypatch)
    error = {"missing_draw": KeyError, "invalid_draw": ValueError, "missing_pad_pair": RuntimeError}[problem]
    if problem == "missing_draw":
        env.tphys = {}
    elif problem == "invalid_draw":
        env.tphys["contact_cal"]["gripper_pad_tongs_pair_mu"] = float("nan")
    else:
        env.model.pair_geom2[0] = env.model.geom("table").id
    tongs._install_physics_hook(None)
    with pytest.raises(error):
        env._apply_friction()


def test_tongs_metadata_reports_compiled_contacts(plugins, monkeypatch):
    tongs, _ = plugins
    env = _fleet_env(monkeypatch)
    import abc_sim.plugins

    monkeypatch.setattr(abc_sim.plugins, "robot_hardware_metadata", lambda *args: {})
    wrapper = object.__new__(tongs.TongsAbcEnv)
    wrapper.task = SimpleNamespace(env=env, model=env.model)
    tongs._install_physics_hook(PhysicsProfile("fixture", 1.2))
    env._apply_friction()
    contacts = wrapper.hardware_metadata()["tongs_pad_contacts"]
    assert contacts["pad_count"] == 4
    assert contacts["pair_count"] == 4
    assert contacts["housing_pair_count"] == contacts["receiver_pair_count"] == 0
    assert contacts["condim"] == [6]
    np.testing.assert_allclose(contacts["friction"], [[1.2, 1.2, 0.05, 0.0001, 0.0001]])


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

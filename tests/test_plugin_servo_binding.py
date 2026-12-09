"""Declared servo inheritance into plugin build and post-build native settings."""

from functools import partial
from types import SimpleNamespace

import mujoco
import numpy as np

from .test_plugin_gripper_hardware import plugins as plugins
from .test_plugin_gripper_hardware import station


def factory(**kwargs):
    return kwargs


def declaration(**changes):
    values = dict(kp=400, kv=14, force_limit=100, command_delay_s=2 / 30)
    return {"environment_factory": partial(factory, gripper_cfg=SimpleNamespace(**(values | changes)))}


def test_plugin_options_keep_defaults_and_explicit_task_precedence(plugins):
    hw, _, _ = plugins
    assert hw.linear_gripper_options({}, {"preset": "tray"}) == {"preset": "tray"}
    assert hw.linear_gripper_options(declaration(), {"preset": "tray", "grip_kp": 450}) == {
        "preset": "tray",
        "grip_kp": 450,
        "grip_kv": 14,
        "grip_force": 100,
        "grip_delay_s": 2 / 30,
    }
    assert (hw.GRIP_KP, hw.GRIP_KV, hw.GRIP_FORCE, hw.GRIP_DELAY_S) == (5000, 50, 100, 2 / 30)


def test_tongs_passes_declared_servo_before_asset_construction_and_reuses_after_build(plugins, monkeypatch):
    hw, tongs, _ = plugins
    env = tongs.TongsAbcEnv.__new__(tongs.TongsAbcEnv)
    env._hw_kwargs, env.task_kwargs = declaration(), {}
    monkeypatch.setattr(tongs, "_install_station_hook", lambda *args: None)
    monkeypatch.setattr(tongs, "_install_gripper_hook", lambda: None)
    for _ in range(2):
        kw = {}
        env._prepare_hardware(kw, 3)
        assert kw == dict(robot="linear", grip_kp=400, grip_kv=14, grip_force=100, grip_delay_s=2 / 30)
        model = mujoco.MjModel.from_xml_string(station())
        before_ranges = model.actuator_ctrlrange.copy()
        env.task = SimpleNamespace(model=model)
        env._configure_gripper()
        for side in ("left", "right"):
            actuator = model.actuator(f"{side}_gripper")
            assert actuator.gainprm[0] == 400
            np.testing.assert_array_equal(actuator.biasprm[:3], [0, -400, -14])
            np.testing.assert_array_equal(actuator.forcerange, [-100, 100])
        np.testing.assert_array_equal(model.actuator_ctrlrange, before_ranges)
        assert env._gdelay.n == round((2 / 30) / model.opt.timestep)


def test_cap_constructor_binds_declared_servo_before_build(plugins, monkeypatch):
    _, _, cap = plugins
    seen = []
    monkeypatch.setattr(cap.CapAbcEnv, "_build", lambda env, seed: seen.append((seed, dict(env.opts))))
    env = cap.CapAbcEnv(seed=3, task_kwargs={"layout": "package"}, **declaration())
    assert seen == [(3, dict(layout="package", grip_kp=400, grip_kv=14, grip_force=100, grip_delay_s=2 / 30))]
    assert env.opts == seen[0][1]


def test_crank_tongs_ignores_linear_factory_settings(plugins, monkeypatch):
    hw, tongs, _ = plugins
    env = tongs.TongsAbcEnv.__new__(tongs.TongsAbcEnv)
    env._hw_kwargs, env.task_kwargs = declaration(), {}
    monkeypatch.setattr(hw, "resolve_variant", lambda *args: SimpleNamespace(gripper="scene"))
    monkeypatch.setattr(tongs, "_install_station_hook", lambda *args: None)
    monkeypatch.setattr(tongs, "_install_gripper_hook", lambda: None)
    kw = {}
    env._prepare_hardware(kw, 0)
    assert kw == {"robot": "crank"}
    assert env.task_kwargs == {}


def test_inherited_settings_do_not_become_explicit_crank_overrides_on_later_reset(plugins, monkeypatch):
    hw, tongs, _ = plugins
    env = tongs.TongsAbcEnv.__new__(tongs.TongsAbcEnv)
    env._hw_kwargs, env.task_kwargs = declaration(), {}
    monkeypatch.setattr(tongs, "_install_station_hook", lambda *args: None)
    monkeypatch.setattr(tongs, "_install_gripper_hook", lambda: None)
    env._prepare_hardware({}, 0)
    assert env.task_kwargs == {}
    monkeypatch.setattr(hw, "resolve_variant", lambda *args: SimpleNamespace(gripper="scene"))
    kwargs = {}
    env._prepare_hardware(kwargs, 1)
    assert kwargs == {"robot": "crank"}

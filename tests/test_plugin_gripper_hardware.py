"""Physical-gripper gain scope and reset contracts without task-pack downloads."""

from __future__ import annotations

import ast
import importlib
import sys
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest


@pytest.fixture
def plugins(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "plugins"))
    return (
        importlib.import_module("abc_hw"),
        importlib.import_module("abc_tongs_tasks"),
        importlib.import_module("abc_cap_tasks"),
    )


def station(kp=40, kd=2.5, grip_kp=400, grip_kd=14, force=""):
    bodies = []
    actuators = []
    for side in ("left", "right"):
        links = []
        for index in range(1, 7):
            name = f"{side}_joint{index}"
            links.append(
                f'<body name="{side}_link_{index}"><joint name="{name}" range="-2 2"/>'
                '<geom type="sphere" size=".01" mass=".1"/>'
            )
            actuators.append(f'<position name="{name}" joint="{name}" kp="{kp}" kv="{kd}"/>')
        fingers = "".join(
            f'<body name="{side}_{finger}_finger" gravcomp="1">'
            f'<joint name="{side}_{finger}_finger" type="slide" range="0 .0495"/>'
            '<geom type="sphere" size=".01" mass=".02"/></body>'
            for finger in ("left", "right")
        )
        bodies.append(f'<body name="{side}_arm">' + "".join(links) + fingers + "</body>" * 7)
        actuators.append(
            f'<position name="{side}_gripper" joint="{side}_left_finger" kp="{grip_kp}" kv="{grip_kd}" '
            f'ctrlrange="0 .0495" {force}/>'
        )
    return (
        '<mujoco><compiler autolimits="true"/><worldbody>'
        + "".join(bodies)
        + "</worldbody><actuator>"
        + "".join(actuators)
        + "</actuator></mujoco>"
    )


@pytest.mark.parametrize("physical_gripper", ["crank", "linear"])
def test_reference_gripper_copy_is_scoped_to_crank(plugins, tmp_path, physical_gripper):
    hw, _, _ = plugins
    reference = tmp_path / "reference.xml"
    reference.write_text(station())
    spec = mujoco.MjSpec.from_string(station(kp=99, kd=9, grip_kp=5000, grip_kd=50, force='forcerange="-100 100"'))
    hw._match_arms(spec, str(reference), physical_gripper)
    model = spec.compile()
    baseline = mujoco.MjModel.from_xml_path(str(reference))
    for side in ("left", "right"):
        arm = model.actuator(f"{side}_joint1")
        assert arm.gainprm[0] == 40
        gripper = model.actuator(f"{side}_gripper")
        if physical_gripper == "crank":
            original = baseline.actuator(f"{side}_gripper")
            for field in ("gainprm", "biasprm", "ctrlrange", "forcerange", "forcelimited", "gear"):
                np.testing.assert_array_equal(getattr(gripper, field), getattr(original, field))
        else:
            assert gripper.gainprm[0] == 5000
            np.testing.assert_array_equal(gripper.forcerange, [-100, 100])


@pytest.mark.parametrize("rename_joint", [False, True])
def test_crank_servo_preserves_asset_joint_names_and_travel(plugins, tmp_path, rename_joint):
    hw, _, _ = plugins
    reference = tmp_path / "reference.xml"
    reference.write_text(station())
    spec = mujoco.MjSpec.from_string(station(grip_kp=5000, grip_kd=50, force='forcerange="-100 100"'))
    for side in ("left", "right"):
        joint = spec.joint(f"{side}_left_finger")
        if rename_joint:
            joint.name = f"{side}_joint7"
        joint.range = [0, 0.039574]
        actuator = spec.actuator(f"{side}_gripper")
        actuator.target = joint.name
        actuator.ctrlrange = [0, 0.039574]
    hw._match_arms(spec, str(reference), "crank")
    model = spec.compile()
    for side in ("left", "right"):
        name = f"{side}_joint7" if rename_joint else f"{side}_left_finger"
        np.testing.assert_allclose(model.joint(name).range, [0, 0.039574], rtol=0, atol=0)
        actuator = model.actuator(f"{side}_gripper")
        np.testing.assert_allclose(actuator.ctrlrange, [0, 0.039574], rtol=0, atol=0)
        assert actuator.gainprm[0] == 400
        np.testing.assert_array_equal(actuator.biasprm[:3], [0, -400, -14])
        assert not model.actuator_forcelimited[actuator.id]


@pytest.mark.parametrize("mismatch", ["hinge", "gear"])
def test_crank_servo_rejects_incompatible_actuation(plugins, tmp_path, mismatch):
    hw, _, _ = plugins
    reference = tmp_path / "reference.xml"
    reference.write_text(station())
    spec = mujoco.MjSpec.from_string(station())
    if mismatch == "hinge":
        spec.joint("left_left_finger").type = mujoco.mjtJoint.mjJNT_HINGE
    else:
        spec.actuator("left_gripper").gear = [2, 0, 0, 0, 0, 0]
    with pytest.raises(ValueError, match="slide joint|unit gear"):
        hw._match_arms(spec, str(reference), "crank")


def test_linear_arm_gains_match_first_party_contract(plugins):
    hw, _, _ = plugins
    source = Path(__file__).resolve().parents[3] / "sim" / "abc" / "hardware.py"
    if not source.is_file():
        pytest.skip("first-party hardware source is absent in a standalone ABC checkout")
    constants = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in ("_LINEAR_ARM_KP", "_LINEAR_ARM_KD")
    }
    assert hw.LINEAR_ARM_KP == constants["_LINEAR_ARM_KP"]
    assert hw.LINEAR_ARM_KD == constants["_LINEAR_ARM_KD"]


@pytest.mark.parametrize(
    ("physical_gripper", "camera_gripper", "expected_kp"),
    [("crank", "scene", 40), ("linear", "scene", 80), ("linear", "linear_4310", 80), ("linear", None, 80)],
)
def test_compose_uses_physical_gripper_for_arm_gains(
    plugins, monkeypatch, physical_gripper, camera_gripper, expected_kp
):
    hw, _, _ = plugins
    spec = mujoco.MjSpec.from_string(station())
    monkeypatch.setattr(hw, "standardize", lambda spec, **kwargs: spec)
    monkeypatch.setattr(
        hw, "_hardware", lambda: SimpleNamespace(YamVariant=lambda cfg: SimpleNamespace(compose=lambda spec: spec))
    )
    variant = None if camera_gripper is None else SimpleNamespace(gripper=camera_gripper)
    hw.compose(spec, variant, physical_gripper=physical_gripper)
    model = spec.compile()
    for side in ("left", "right"):
        assert model.actuator(f"{side}_joint1").gainprm[0] == expected_kp
        if physical_gripper == "linear":
            for index, (kp, kd) in enumerate(zip(hw.LINEAR_ARM_KP, hw.LINEAR_ARM_KD, strict=True), start=1):
                actuator = model.actuator(f"{side}_joint{index}")
                assert actuator.gainprm[0] == kp
                np.testing.assert_array_equal(actuator.biasprm[1:3], [-kp, -kd])
        assert model.actuator(f"{side}_gripper").gainprm[0] == 400


def test_tongs_asset_setup_preserves_crank_before_settle(plugins, monkeypatch):
    _, tongs, _ = plugins
    original_calls = []

    class BreadTask:
        def _setup_gripper(self, model):
            original_calls.append(self.robot)

    monkeypatch.setitem(sys.modules, "bread_tasks", SimpleNamespace(BreadTask=BreadTask))
    tongs._install_gripper_hook()
    tongs._install_gripper_hook()
    crank = BreadTask()
    crank.robot, crank._act = "crank", ["left_gripper", "right_gripper"]
    crank._setup_gripper(None)
    assert crank._gids == [0, 1]
    assert crank._gn == 0
    assert original_calls == []
    linear = BreadTask()
    linear.robot = "linear"
    linear._setup_gripper(None)
    assert original_calls == ["linear"]


@pytest.mark.parametrize("has_crank_meshes", [False, True])
def test_tongs_crank_station_hook_validates_actual_geometry(plugins, monkeypatch, has_crank_meshes):
    hw, tongs, _ = plugins
    calls = []
    robot = SimpleNamespace(attach_robot=lambda *args: ["left_tip_left_pad"])
    monkeypatch.setitem(sys.modules, "robot_v4", robot)
    monkeypatch.setattr(hw, "compose", lambda *args, **kwargs: calls.append(kwargs))
    installed = []
    monkeypatch.setattr(tongs, "install_crank_finger_collisions", lambda scene: installed.append(scene))
    prefix = "crank_tip" if has_crank_meshes else "linear_tip"
    scene = SimpleNamespace(geom=lambda name: SimpleNamespace(meshname=f"{prefix}_{name.split('_')[-2]}"))
    tongs._install_station_hook(None, "crank")
    if has_crank_meshes:
        assert robot.attach_robot(scene, "crank") == ["left_tip_left_pad"]
        assert installed == [scene]
        assert calls == [{"physical_gripper": "crank"}]
    else:
        with pytest.raises(ValueError, match="physical crank fingertip mesh"):
            robot.attach_robot(scene, "crank")
        assert calls == []
        assert installed == []
    with pytest.raises(ValueError, match="conflicts"):
        robot.attach_robot(scene, "linear")


@pytest.mark.parametrize("robot", ["crank", "linear"])
def test_tongs_post_build_servo_and_delay_follow_physical_gripper(plugins, robot, monkeypatch):
    hw, tongs, _ = plugins
    env = tongs.TongsAbcEnv.__new__(tongs.TongsAbcEnv)
    env.physical_gripper, env.task_kwargs = robot, {}
    env._hw_kwargs = {}
    env.task = SimpleNamespace(model=mujoco.MjModel.from_xml_string(station()))
    validated = []
    monkeypatch.setattr(tongs, "validate_crank_finger_model", lambda model: validated.append(model))
    env._configure_gripper()
    assert validated == ([env.task.model] if robot == "crank" else [])
    for side in ("left", "right"):
        actuator = env.task.model.actuator(f"{side}_gripper")
        assert actuator.gainprm[0] == (400 if robot == "crank" else hw.GRIP_KP)
        assert bool(env.task.model.actuator_forcelimited[actuator.id]) is (robot == "linear")
    assert (env._gdelay.n == 0) is (robot == "crank")


def test_tongs_rejects_conflicting_hardware_and_crank_overrides(plugins, monkeypatch):
    hw, tongs, _ = plugins
    env = tongs.TongsAbcEnv.__new__(tongs.TongsAbcEnv)
    env._hw_kwargs, env.task_kwargs = {}, {}
    monkeypatch.setattr(hw, "resolve_variant", lambda *args: SimpleNamespace(gripper="scene"))
    with pytest.raises(ValueError, match="conflicts"):
        env._prepare_hardware({"robot": "linear"}, 0)
    env.task_kwargs = {"grip_force": 100}
    with pytest.raises(ValueError, match="original ABC"):
        env._prepare_hardware({}, 0)


def test_tongs_default_linear_passes_fitted_servo_into_asset_reset(plugins, monkeypatch):
    hw, tongs, cap = plugins
    env = tongs.TongsAbcEnv.__new__(tongs.TongsAbcEnv)
    env._hw_kwargs, env.task_kwargs = {}, {}
    monkeypatch.setattr(hw, "resolve_variant", lambda *args: None)
    monkeypatch.setattr(tongs, "_install_station_hook", lambda *args: None)
    monkeypatch.setattr(tongs, "_install_gripper_hook", lambda: None)
    kwargs = {}
    env._prepare_hardware(kwargs, 0)
    assert kwargs == dict(robot="linear", grip_kp=5000, grip_kv=50, grip_force=100, grip_delay_s=hw.GRIP_DELAY_S)
    assert env.physical_gripper == cap.CapAbcEnv.physical_gripper == "linear"


def test_cap_build_declares_native_linear_for_crank_camera(plugins, monkeypatch, tmp_path):
    hw, _, cap = plugins
    port = tmp_path / "portable"
    (port / "variants").mkdir(parents=True)
    (port / "variants" / "catalog.json").write_text("{}")
    (port / "variants" / "audit.json").write_text("[]")
    spec, model, calls = SimpleNamespace(memory=-1), object(), []
    jarvar = SimpleNamespace(rebuild=lambda *args: spec)

    def build_scene(directory, **kwargs):
        jarvar.rebuild(SimpleNamespace(narena=21 << 20))
        np.savez(Path(directory) / "replay.npz", qpos0=np.zeros(1))
        return model, {}

    def compose(scene, variant, *, physical_gripper):
        calls.append((scene, variant.name, physical_gripper))
        return scene

    jarvar.build_scene = build_scene
    monkeypatch.setattr(cap, "_CACHE", OrderedDict())
    monkeypatch.setattr(cap, "_work_port", lambda: str(port))
    monkeypatch.setattr(cap, "_jarvar", lambda port: jarvar)
    monkeypatch.setattr(cap, "sample_layout", lambda *args: ([], []))
    monkeypatch.setattr(hw, "compose", compose)
    variant = SimpleNamespace(name="abc_crank", metadata=lambda: {"name": "abc_crank", "gripper": "scene"})
    scene = cap.build(0, variant=variant)
    assert scene["model"] is model
    assert calls == [(spec, "abc_crank", "linear")]
    assert spec.memory == cap.CAP_ARENA_BYTES

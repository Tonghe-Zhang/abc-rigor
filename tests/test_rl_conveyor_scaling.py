"""RL conveyor width caps, density-preserving geometry, and replay contracts."""

from __future__ import annotations

import copy
import itertools
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import mujoco
import numpy as np
import pytest
from abc_sim.randomization.core import RandomizationState
from abc_sim.randomization.tasks import rl_conveyor as conveyor


@pytest.mark.parametrize(
    "dimensions,expected",
    [
        ((0.06, 0.07, 0.04), 1.0),
        ((0.15, 0.04, 0.04), 1.0),
        ((0.04, 0.15, 0.04), 1.0),
        ((0.08, 0.12, 0.04), 1.0),
        ((0.10, 0.12, 0.04), 0.8),
        ((0.12, 0.10, 0.04), 0.8),
    ],
)
def test_width_cap_preserves_smaller_and_elongated_narrow_assets(
    tmp_path, dimensions, expected
):
    size = " ".join(str(value / 2) for value in dimensions)
    (tmp_path / "model.xml").write_text(
        f'<mujoco><worldbody><geom name="reg_bbox" size="{size}"/></worldbody></mujoco>'
    )
    assert conveyor._object_scale(tmp_path) == pytest.approx(expected)


@pytest.mark.parametrize("size", [None, "0 1 1", "-1 1 1", "nan 1 1", "1 1"])
def test_invalid_asset_bbox_is_rejected(tmp_path, size):
    geom = "" if size is None else f'<geom name="reg_bbox" size="{size}"/>'
    (tmp_path / "model.xml").write_text(
        f"<mujoco><worldbody>{geom}</worldbody></mujoco>"
    )
    with pytest.raises(ValueError, match="region box"):
        conveyor._object_scale(tmp_path)


def geometry_xml():
    vertices = " ".join(
        " ".join(map(str, xyz)) for xyz in itertools.product((-1, 1), repeat=3)
    )
    return ET.fromstring(
        f"""<mujoco>
        <asset><mesh name="shared" vertex="{vertices}" scale=".05 .04 .02"/></asset>
        <worldbody>
          <geom name="conveyor_belt_surface" type="box" size=".095 .5 .018" pos="0 0 .805"/>
          <body name="conveyor_object_1" pos="0 0 .8">
            <freejoint name="conveyor_object_1_joint"/>
            <geom name="visual" type="mesh" mesh="shared" contype="0" conaffinity="0" mass="0"/>
            <geom name="collision" type="mesh" mesh="shared" pos=".01 .02 -.03" mass=".04"/>
            <site name="center" pos=".01 .02 -.03" size=".005"/>
          </body>
        </worldbody></mujoco>"""
    )


def compile_root(root):
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def test_unnamed_robot_meshes_do_not_break_task_object_scaling():
    root = geometry_xml()
    ET.SubElement(root.find("asset"), "mesh", file="robot_link.stl")
    conveyor._scale_objects(root, [{"scale_factor": 0.8}])
    collision = root.find("./worldbody/body/geom[@name='collision']")
    assert collision.get("mesh") != "shared"
    assert root.find("./asset/mesh[@file='robot_link.stl']").get("scale") is None


def test_shared_visual_collision_mesh_scaled_once_and_mass_inertia_keep_density():
    root = geometry_xml()
    baseline, _ = compile_root(root)
    conveyor._scale_objects(root, [{"scale_factor": 0.8}])
    geoms = root.findall("./worldbody/body/geom")
    assert len(root.findall("./asset/mesh")) == 2
    assert geoms[0].get("mesh") == geoms[1].get("mesh") != "shared"
    mesh = root.find(f"./asset/mesh[@name='{geoms[0].get('mesh')}']")
    np.testing.assert_allclose(
        np.fromstring(mesh.get("scale"), sep=" "), [0.04, 0.032, 0.016]
    )
    np.testing.assert_allclose(
        np.fromstring(geoms[1].get("pos"), sep=" "), [0.008, 0.016, -0.024]
    )
    site = root.find("./worldbody/body/site")
    np.testing.assert_allclose(
        np.fromstring(site.get("pos"), sep=" "), [0.008, 0.016, -0.024]
    )
    assert float(site.get("size")) == pytest.approx(0.004)
    model, _ = compile_root(root)
    np.testing.assert_allclose(
        model.body_mass[1], baseline.body_mass[1] * 0.8**3, rtol=1e-7
    )
    np.testing.assert_allclose(
        model.body_inertia[1], baseline.body_inertia[1] * 0.8**5, rtol=1e-6
    )


@pytest.mark.parametrize(
    "inertia_attr,values", [("diaginertia", "1 2 3"), ("fullinertia", "1 2 3 .1 .2 .3")]
)
def test_explicit_inertia_scales_with_fifth_power(inertia_attr, values):
    root = geometry_xml()
    body = root.find("./worldbody/body")
    inertial = ET.SubElement(
        body, "inertial", mass="2", pos=".1 .2 .3", **{inertia_attr: values}
    )
    conveyor._scale_objects(root, [{"scale_factor": 0.5}])
    assert float(inertial.get("mass")) == pytest.approx(0.25)
    np.testing.assert_allclose(
        np.fromstring(inertial.get(inertia_attr), sep=" "),
        np.fromstring(values, sep=" ") * 0.5**5,
    )
    np.testing.assert_allclose(
        np.fromstring(inertial.get("pos"), sep=" "), [0.05, 0.1, 0.15]
    )


def test_objects_get_independent_shared_mesh_scales():
    root = geometry_xml()
    second = copy.deepcopy(root.find("./worldbody/body"))
    second.set("name", "conveyor_object_2")
    second.find("freejoint").set("name", "conveyor_object_2_joint")
    root.find("worldbody").append(second)
    conveyor._scale_objects(root, [{"scale_factor": 0.8}, {"scale_factor": 0.5}])
    mesh_names = [
        body.find("geom").get("mesh") for body in root.findall("./worldbody/body")
    ]
    assert len(set(mesh_names)) == 2
    assert len(root.findall("./asset/mesh")) == 3
    for name, factor in zip(mesh_names, [0.8, 0.5]):
        mesh = root.find(f"./asset/mesh[@name='{name}']")
        np.testing.assert_allclose(
            np.fromstring(mesh.get("scale"), sep=" "),
            np.array([0.05, 0.04, 0.02]) * factor,
        )


@pytest.mark.parametrize("kind", ["mesh", "box", "sphere"])
def test_compiled_bottom_correction_updates_runtime_and_recorded_pose(kind):
    root = geometry_xml()
    collision = root.find("./worldbody/body/geom[@name='collision']")
    if kind != "mesh":
        collision.attrib.pop("mesh")
        collision.set("type", kind)
        collision.set("size", ".05 .04 .02" if kind == "box" else ".025")
    factor = 0.8
    conveyor._scale_objects(root, [{"scale_factor": factor}])
    model, data = compile_root(root)
    angle = 0.31
    quat = [np.cos(angle / 2), np.sin(angle / 2), 0, 0]
    joint = "conveyor_object_1_joint"
    states = {joint: {"pos": [0.001234567, 0.02, 0.8], "quat": quat}}
    data.joint(joint).qpos[:] = [*states[joint]["pos"], *quat]
    mujoco.mj_forward(model, data)
    conveyor._place_on_belt(model, data, states)
    mujoco.mj_forward(model, data)
    rotation = np.array(
        [
            [1, 0, 0],
            [0, np.cos(angle), -np.sin(angle)],
            [0, np.sin(angle), np.cos(angle)],
        ]
    )
    center_z = (rotation @ (np.array([0.01, 0.02, -0.03]) * factor))[2]
    extent = (
        0.025 * factor
        if kind == "sphere"
        else (abs(rotation[2]) @ np.array([0.05, 0.04, 0.02])) * factor
    )
    actual_bottom = data.joint(joint).qpos[2] + center_z - extent
    assert actual_bottom == pytest.approx(0.8235, abs=1e-8)
    np.testing.assert_array_equal(
        data.joint(joint).qpos, [*states[joint]["pos"], *quat]
    )


def scaled_state():
    joint = "conveyor_object_1_joint"
    return RandomizationState(
        seed=3,
        object_states={joint: {"pos": [0.48, -0.42, 0.86], "quat": [1, 0, 0, 0]}},
        scale_states={joint: 0.8},
        metadata={
            "task_category": "rl",
            "variant": "all",
            "target_category": "all",
            "objects": [
                {
                    "index": 1,
                    "joint": joint,
                    "category": "apple",
                    "variant": "fixture",
                    "target": True,
                }
            ],
            "prompt": conveyor.episode_prompt("all", "all", 1),
            "belt_speed_y": -0.1,
            "object_scale_policy": conveyor._SCALE_POLICY,
        },
    )


def test_scaled_replay_roundtrip_and_legacy_unscaled():
    randomizer = conveyor.RLConveyorRandomizer()
    state = RandomizationState.from_dict(
        json.loads(json.dumps(scaled_state().to_dict()))
    )
    with (
        mock.patch.object(randomizer, "_get_variants", return_value=[Path("/fixture")]),
        mock.patch.object(conveyor, "_object_scale", return_value=0.8),
    ):
        assert randomizer._replay_selections(state)[0]["scale_factor"] == 0.8
        state.metadata.pop("object_scale_policy")
        state.scale_states.clear()
        assert randomizer._replay_selections(state)[0]["scale_factor"] == 1.0


@pytest.mark.parametrize(
    "corruption",
    ["missing", "extra", "wrong", "nan", "unknown_policy", "missing_policy"],
)
def test_inconsistent_scaled_replay_is_rejected(corruption):
    randomizer = conveyor.RLConveyorRandomizer()
    state = scaled_state()
    joint = "conveyor_object_1_joint"
    if corruption == "missing":
        state.scale_states.clear()
    elif corruption == "extra":
        state.scale_states["alien_joint"] = 0.8
    elif corruption == "wrong":
        state.scale_states[joint] = 0.9
    elif corruption == "nan":
        state.scale_states[joint] = float("nan")
    elif corruption == "unknown_policy":
        state.metadata["object_scale_policy"] = "unknown"
    else:
        state.metadata.pop("object_scale_policy")
    with (
        mock.patch.object(randomizer, "_get_variants", return_value=[Path("/fixture")]),
        mock.patch.object(conveyor, "_object_scale", return_value=0.8),
        pytest.raises(ValueError, match="scale"),
    ):
        randomizer._replay_selections(state)


def test_restore_uses_recorded_corrected_pose_without_repositioning():
    root = geometry_xml()
    conveyor._scale_objects(root, [{"scale_factor": 0.8}])
    model, data = compile_root(root)
    randomizer = conveyor.RLConveyorRandomizer()
    randomizer._env_ref = SimpleNamespace(model=model, data=data)
    state = scaled_state()
    state.object_states["conveyor_object_1_joint"]["pos"][2] = 0.873456789
    with (
        mock.patch.object(randomizer, "_get_variants", return_value=[Path("/fixture")]),
        mock.patch.object(conveyor, "_object_scale", return_value=0.8),
        mock.patch.object(randomizer, "_reload") as reload,
        mock.patch.object(conveyor, "_place_on_belt") as place,
    ):
        assert randomizer._restore_scene(model, data, state) is state
    assert reload.call_args.args[0][0]["scale_factor"] == 0.8
    place.assert_not_called()
    np.testing.assert_array_equal(
        data.joint("conveyor_object_1_joint").qpos,
        [0.48, -0.42, 0.873456789, 1, 0, 0, 0],
    )

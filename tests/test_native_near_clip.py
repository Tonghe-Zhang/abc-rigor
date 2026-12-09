"""Native clipping uses physical metres without modifying the scene."""

import os
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from abc_sim.rendering.near_clip import configure_native_near_clip


@pytest.mark.parametrize("extent", [0.1, 1, 4.4, 100])
@pytest.mark.parametrize("near_metres", [0.0005, 0.002, 0.05])
def test_world_distance_cap_preserves_smaller_near_and_far(extent, near_metres):
    model = mujoco.MjModel.from_xml_string(
        f'<mujoco><statistic extent="{extent}"/><worldbody>'
        '<geom type="box" size=".1 .2 .3"/><camera name="left" pos=".1 .2 1"/>'
        '</worldbody></mujoco>'
    )
    model.vis.map.znear = near_metres / extent
    original = float(model.vis.map.znear)
    far = float(model.vis.map.zfar)
    arrays = {
        name: getattr(model, name).copy()
        for name in (
            "body_pos", "body_quat", "body_mass", "body_inertia",
            "geom_pos", "geom_quat", "geom_size", "geom_friction",
            "geom_contype", "geom_conaffinity", "cam_pos", "cam_quat",
            "cam_fovy", "cam_intrinsic", "cam_sensorsize",
        )
    }
    configure_native_near_clip(model)
    expected = min(original * extent, 0.002)
    assert model.vis.map.znear * extent == pytest.approx(expected, rel=1e-6)
    if original * extent <= .002:
        assert float(model.vis.map.znear) == original
    assert float(model.vis.map.zfar) == far
    assert float(model.stat.extent) == extent
    for name, value in arrays.items():
        np.testing.assert_array_equal(getattr(model, name), value)
    first = float(model.vis.map.znear)
    configure_native_near_clip(model)
    assert float(model.vis.map.znear) == first


@pytest.mark.parametrize("field", ["extent", "znear"])
@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan")])
def test_invalid_visual_mapping_is_rejected(field, value):
    model = SimpleNamespace(
        stat=SimpleNamespace(extent=1.0),
        vis=SimpleNamespace(map=SimpleNamespace(znear=.01)),
    )
    setattr(model.stat if field == "extent" else model.vis.map, field, value)
    with pytest.raises(ValueError):
        configure_native_near_clip(model)


def test_native_provider_applies_policy_before_renderer_creation(monkeypatch):
    from abc_sim.rendering.replay.camera_providers import MujocoCameraProvider

    model = mujoco.MjModel.from_xml_string(
        '<mujoco><statistic extent="7"/><worldbody><camera name="left"/></worldbody></mujoco>'
    )
    seen = []

    class Renderer:
        def __init__(self, model, **kwargs):
            seen.append(float(model.vis.map.znear * model.stat.extent))

        def close(self):
            pass

    monkeypatch.setattr(mujoco, "Renderer", Renderer)
    for _ in range(2):
        MujocoCameraProvider(model, mujoco.MjData(model), width=160, height=120).close()
    np.testing.assert_allclose(seen, [.002, .002], rtol=1e-6)


@pytest.mark.skipif(
    os.environ.get("MUJOCO_GL") not in ("egl", "osmesa"), reason="Requires an explicit offscreen GL backend."
)
def test_near_surface_restored_in_rgb_depth_and_ids_but_not_behind_camera():
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><statistic extent="4"/><visual><quality offsamples="0"/></visual><worldbody>'
        '<camera name="view"/><geom name="wall" type="box" pos="0 0 -.0031" size=".02 .02 .0001" '
        'rgba=".8 .1 .1 1"/><geom name="back" type="box" pos="0 0 -.1" size=".05 .05 .005" '
        'rgba=".1 .7 .1 1"/></worldbody></mujoco>'
    )
    data = mujoco.MjData(model)

    def center():
        mujoco.mj_forward(model, data)
        with mujoco.Renderer(model, height=48, width=64) as renderer:
            renderer.update_scene(data, camera="view")
            rgb = renderer.render()[24, 32].copy()
            renderer.enable_depth_rendering()
            depth = float(renderer.render()[24, 32])
            renderer.disable_depth_rendering()
            renderer.enable_segmentation_rendering()
            geom_id, object_type = renderer.render()[24, 32]
        assert object_type == mujoco.mjtObj.mjOBJ_GEOM
        return rgb, depth, geom_id

    _, before_depth, before_id = center()
    assert before_id == model.geom("back").id
    assert before_depth == pytest.approx(.095, abs=1e-6)
    configure_native_near_clip(model)
    rgb, depth, geom_id = center()
    assert geom_id == model.geom("wall").id
    assert rgb[0] > rgb[1]
    assert depth == pytest.approx(.003, abs=1e-7)
    model.geom("wall").pos[2] = .0009
    _, depth, geom_id = center()
    assert geom_id == model.geom("back").id
    assert depth == pytest.approx(.095, abs=1e-6)

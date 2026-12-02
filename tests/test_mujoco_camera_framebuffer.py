"""Camera requests allocate sufficient offscreen capacity for any task model."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from abc_sim.rendering.replay.camera_providers import MujocoCameraProvider


@pytest.mark.parametrize(
    ("initial_size", "requested_size", "expected_capacity"),
    [
        ((960, 540), (1280, 720), (1280, 720)),
        ((960, 1080), (1280, 720), (1280, 1080)),
        ((1920, 540), (1280, 720), (1920, 720)),
        ((1920, 1080), (1280, 720), (1920, 1080)),
        ((960, 540), (320, 180), (960, 540)),
    ],
)
def test_render_request_fits_task_framebuffer(monkeypatch, initial_size, requested_size, expected_capacity):
    model = mujoco.MjModel.from_xml_string(
        f"""<mujoco>
          <visual><global offwidth="{initial_size[0]}" offheight="{initial_size[1]}"/></visual>
          <worldbody><camera name="head" pos="0 0 1"/></worldbody>
        </mujoco>"""
    )
    data = mujoco.MjData(model)
    state = SimpleNamespace(closed=False)

    class Renderer:
        def __init__(self, model, *, height, width):
            # MuJoCo checks these limits before allocating its OpenGL context.
            if width > model.vis.global_.offwidth or height > model.vis.global_.offheight:
                raise ValueError("Requested image exceeds offscreen framebuffer")
            self.shape = (height, width, 3)

        def update_scene(self, rendered_data, *, camera):
            assert rendered_data is data
            assert camera == "head"

        def render(self):
            return np.full(self.shape, 42, dtype=np.uint8)

        def close(self):
            state.closed = True

    monkeypatch.setattr(mujoco, "Renderer", Renderer, raising=False)
    provider = MujocoCameraProvider(
        model,
        data,
        width=requested_size[0],
        height=requested_size[1],
        camera_names=("head",),
    )
    try:
        image = provider.initial_frames()["head"]
        assert image.shape == (requested_size[1], requested_size[0], 3)
        assert np.all(image == 42)
        assert (model.vis.global_.offwidth, model.vis.global_.offheight) == expected_capacity
    finally:
        provider.close()
    assert state.closed

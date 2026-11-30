"""The calibrated cap gripper replaces only the old wrist's visual shell."""

from pathlib import Path

import mujoco
import numpy as np
import pytest


@pytest.mark.parametrize("replacement", [True, False])
def test_hide_legacy_wrist_preserves_physics_and_other_geometry(monkeypatch, replacement):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "plugins"))
    from abc_cap_tasks import _hide_legacy_wrist_visuals

    child = '<body name="left_gripper"><geom name="new_shell" type="box" size=".01 .02 .03" group="2"/></body>' if replacement else ""
    model = mujoco.MjModel.from_xml_string(f"""
    <mujoco>
      <asset><mesh name="shell" vertex="0 0 0 .01 0 0 0 .01 0 0 0 .01"/></asset>
      <worldbody><body name="left_link_6">
        <freejoint/>
        <geom name="legacy_shell" type="mesh" mesh="shell" contype="0" conaffinity="0" group="2"/>
        <geom name="contact" type="box" size=".01 .02 .03" group="3"/>
        <geom name="contact_mesh" type="mesh" mesh="shell" group="2"/>
        {child}
      </body></worldbody>
    </mujoco>
    """)
    fields = ("body_mass", "body_inertia", "geom_pos", "geom_size", "geom_contype", "geom_conaffinity")
    before = {field: getattr(model, field).copy() for field in fields}
    _hide_legacy_wrist_visuals(model)
    assert model.geom("legacy_shell").group[0] == (4 if replacement else 2)
    assert model.geom("contact").group[0] == 3
    assert model.geom("contact_mesh").group[0] == 2
    if replacement:
        assert model.geom("new_shell").group[0] == 2
    for field in fields:
        np.testing.assert_array_equal(getattr(model, field), before[field])

"""Plugin hardware keeps controller-frame markers out of ordinary renders."""

import mujoco
import numpy as np

from plugins import abc_hw


def test_standardize_hides_controller_sites_without_changing_goals_or_frames(monkeypatch):
    spec = mujoco.MjSpec.from_string("""
    <mujoco>
      <worldbody>
        <body name="gate_collision"/>
        <body name="left_link_6">
          <site name="left_tcp_site" pos=".01 .02 .03" rgba="1 0 0 1"/>
          <site name="left_grasp_site" pos=".04 .05 .06" rgba="0 1 0 1"/>
        </body>
        <body name="right_link_6">
          <site name="right_tcp_site" pos=".01 .02 .03" rgba="1 0 0 1"/>
          <site name="right_grasp_site" pos=".04 .05 .06" rgba="0 1 0 1"/>
        </body>
        <site name="task_goal" rgba="0 1 0 1"/>
      </worldbody>
    </mujoco>
    """)
    before = spec.compile()
    monkeypatch.setattr(abc_hw, "_match_table", lambda *args: None)
    monkeypatch.setattr(abc_hw, "_match_arms", lambda *args: None)
    monkeypatch.setattr(abc_hw, "_graft", lambda *args: None)
    monkeypatch.setattr(abc_hw, "camera_reference_xml", lambda: "unused.xml")
    assert abc_hw.standardize(spec, ref_path="unused.xml") is spec
    after = spec.compile()
    for side in ("left", "right"):
        for frame in ("tcp", "grasp"):
            name = f"{side}_{frame}_site"
            assert after.site(name).group[0] == 4
            np.testing.assert_array_equal(after.site(name).pos, before.site(name).pos)
            np.testing.assert_array_equal(after.site(name).rgba, before.site(name).rgba)
    assert after.site("task_goal").group[0] == 0
    np.testing.assert_array_equal(after.body_pos, before.body_pos)
    np.testing.assert_array_equal(after.body_mass, before.body_mass)

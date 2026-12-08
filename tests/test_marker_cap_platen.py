"""Contact-based compression and native-grasp interpretation contracts."""

import importlib.util
import sys
from copy import deepcopy
from pathlib import Path

import mujoco
import numpy as np
import pytest


@pytest.fixture(scope="module")
def platen():
    path = Path(__file__).resolve().parents[1] / "scripts/validation/marker_cap_platen.py"
    spec = importlib.util.spec_from_file_location("marker_cap_platen_fixture", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_platen_is_finite_mass_force_driven_and_objects_are_free(platen):
    model = mujoco.MjModel.from_xml_string(platen.build_scene(platen.PlatenCase("contract", force_n=19.6133)))
    assert model.neq == 0 and model.nu == 1
    assert model.body("platen").mass == pytest.approx(0.1)
    assert model.joint("platen_slide").type == mujoco.mjtJoint.mjJNT_SLIDE
    np.testing.assert_array_equal(model.joint("platen_slide").axis, [0, 0, 1])
    np.testing.assert_array_equal(model.actuator_ctrlrange[0], [-19.6133, 19.6133])
    np.testing.assert_array_equal(model.actuator_biasprm[0], 0)
    assert model.actuator_gainprm[0, 0] == 1
    for name in ("marker_joint", "cap_joint"):
        joint = model.joint(name)
        assert joint.type == mujoco.mjtJoint.mjJNT_FREE
        np.testing.assert_array_equal(model.dof_damping[joint.dofadr[0] : joint.dofadr[0] + 6], 0)
    assert model.geom("flat_platen").size[0] > 3 * model.geom("marker_barrel_collision").size[0]
    assert len([i for i in range(model.ngeom) if model.geom(i).name.startswith("barrel_guide_")]) == 8


def test_short_contact_load_stalls_platen_without_object_writes(platen, monkeypatch):
    real_step = mujoco.mj_step
    previous_qpos = None

    def observed_step(model, data):
        nonlocal previous_qpos
        if previous_qpos is not None:
            np.testing.assert_array_equal(data.qpos, previous_qpos)
        np.testing.assert_array_equal(data.xfrc_applied, 0)
        np.testing.assert_array_equal(data.qfrc_applied, 0)
        assert abs(data.ctrl[0]) <= 1
        real_step(model, data)
        previous_qpos = data.qpos.copy()

    monkeypatch.setattr(platen.mujoco, "mj_step", observed_step)
    result = platen.run_case(platen.PlatenCase("short_low_load", force_n=1, hold_s=0.2))
    summary = result["summary"]
    assert summary["compression_qualified"], summary
    assert summary["physics_bound_violations"] == {}
    assert summary["longest_continuous_measured_target_load_seconds"] == pytest.approx(0.2)
    hold = [r for r in result["trace"] if r["phase"] == "hold"]
    assert max(abs(r["platen_velocity_m_s"]) for r in hold) < 0.001
    for key in ("platen_cap", "marker_cap", "base_marker"):
        assert summary["hold_force_median_n"][key] >= 0.95


def test_alignment_alone_is_separate_from_penetration_and_force_bounds(platen):
    row = {
        "penetration_m": {"pair": 0.00001},
        "kinetic_energy_j": 0.01,
        "force_n": {"marker_cap": 20},
        "contacts": [],
        "tip_radial_m": 0.002,
        "axis_tilt_deg": 6,
        "tip_depth_m": 0.020,
    }
    physical, safety, alignment = platen.classify_row(row, penetration_limit_m=0.0006, force_n=20)
    assert not physical and not safety
    assert alignment == ["alignment_departure", "seating_depth_departure"]
    row["penetration_m"]["pair"] = 0.0007
    row["force_n"]["marker_cap"] = 1001
    physical, safety, _ = platen.classify_row(row, penetration_limit_m=0.0006, force_n=20)
    assert physical == ["pair_penetration"]
    assert safety == ["contact_force_safety_bound"]


def test_native_force_limit_never_substitutes_for_transmitted_force(platen):
    row = {
        "time_s": 1.5,
        "phase": "loaded_hold",
        "finger_normal_force_n": dict.fromkeys(("left_left", "left_right", "right_left", "right_right"), 2.1),
        "fixed_material_grasp_point_slip_m": [0, 0],
        "pair_axial_load_n": 0.5,
        "currently_capped": True,
        "penetration_m": {"pair": 0, "finger_object": 0},
    }
    summary = platen.summarize_native_grasp([row], target_force_n=19.6133, timestep_s=0.002)
    assert summary["longest_continuous_actual_load_with_grasp_and_fit_s"] == 0
    assert summary["phases"]["loaded_hold"]["seconds_at_target_load"] == 0
    assert summary["lost_fit_while_loaded_and_grasp_maintained_times_s"] == []
    row["pair_axial_load_n"] = 19.6133
    lost = deepcopy(row)
    lost.update(time_s=1.502, currently_capped=False)
    summary = platen.summarize_native_grasp([row, lost], target_force_n=19.6133, timestep_s=0.002)
    assert summary["longest_continuous_actual_load_with_grasp_and_fit_s"] == 0.002
    assert summary["lost_fit_while_loaded_and_grasp_maintained_times_s"] == [1.502]
    lost["fixed_material_grasp_point_slip_m"] = [0, 0.003]
    lost["penetration_m"]["finger_object"] = 0.002
    summary = platen.summarize_native_grasp([row, lost], target_force_n=19.6133, timestep_s=0.002)
    assert summary["lost_fit_while_loaded_and_grasp_maintained_times_s"] == []
    assert summary["penetration_prefixes"]["before_grip_loss"]["peak_penetration_m"]["finger_object"] == 0
    assert summary["penetration_prefixes"]["after_grip_loss"]["peak_penetration_m"]["finger_object"] == 0.002

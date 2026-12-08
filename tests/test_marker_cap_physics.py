"""Native CPU fixtures for the marker/cap prototype's collision mechanics."""

from __future__ import annotations

import importlib.util
import sys
import xml.etree.ElementTree as ET
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np
import pytest
from abc_sim.randomization.assets.marker_cap import MarkerCapDesign, make_object_model_xml, sample_design


@pytest.fixture(scope="module")
def physics_harness():
    root = Path(__file__).resolve().parents[1]
    path = root / "scripts/validation/marker_cap_physics.py"
    spec = importlib.util.spec_from_file_location("marker_cap_physics_fixture", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_distinct_free_bodies_and_real_collision_geometry():
    model = mujoco.MjModel.from_xml_string(make_object_model_xml(MarkerCapDesign()))
    marker = model.body("marker_body").id
    cap = model.body("marker_cap").id
    assert marker != cap
    for body, joint in ((marker, "marker_joint"), (cap, "cap_joint")):
        assert model.joint(joint).type == mujoco.mjtJoint.mjJNT_FREE
        assert model.body_mass[body] > 0
        assert np.all(model.body_inertia[body] > 0)
        geoms = np.flatnonzero(model.geom_bodyid == body)
        assert any(model.geom_contype[geom] or model.geom_conaffinity[geom] for geom in geoms)
    # Only free bodies: an initial equality attachment cannot manufacture a fit.
    for index in range(model.neq):
        if model.eq_type[index] in (mujoco.mjtEq.mjEQ_WELD, mujoco.mjtEq.mjEQ_CONNECT):
            assert {model.eq_obj1id[index], model.eq_obj2id[index]} != {marker, cap}
    nose = model.site("marker_tip").pos[2] - model.site("marker_shoulder").pos[2]
    depth = model.site("cap_inner_end").pos[2] - model.site("cap_mouth").pos[2]
    assert 0 < nose < depth


@pytest.mark.parametrize("seed", range(8))
def test_randomized_design_is_repeatable_and_compiles(seed):
    design = sample_design(seed)
    assert asdict(design) == asdict(sample_design(seed))
    assert design.radial_clearance > 0 and design.wall_thickness > 0
    model = mujoco.MjModel.from_xml_string(make_object_model_xml(design))
    assert np.isfinite(model.body_mass).all()
    assert np.isfinite(model.body_inertia).all()
    assert model.body_mass[model.body("marker_cap").id] > 0


def test_com_feedback_velocity_matches_finite_difference(physics_harness):
    model = mujoco.MjModel.from_xml_string(make_object_model_xml(MarkerCapDesign()))
    data = mujoco.MjData(model)
    rng = np.random.default_rng(123)
    data.qvel[:] = rng.normal(size=model.nv)
    mujoco.mj_integratePos(model, data.qpos, rng.normal(size=model.nv), 0.2)
    mujoco.mj_kinematics(model, data)
    bodies = [model.body(name).id for name in ("marker_body", "marker_cap")]
    old_com = data.xipos[bodies].copy()
    velocities = np.array([physics_harness.world_com_velocity(model, data, body) for body in bodies])
    elapsed = 1e-7
    mujoco.mj_integratePos(model, data.qpos, data.qvel, elapsed)
    mujoco.mj_kinematics(model, data)
    np.testing.assert_allclose((data.xipos[bodies] - old_com) / elapsed, velocities, atol=2e-7, rtol=2e-7)


@pytest.mark.parametrize("dt", (0.002, 0.001, 0.0005))
def test_aligned_load_schedule_covers_five_actual_seconds(physics_harness, dt):
    case = physics_harness.Case("duration", force_n=2, timestep_s=dt, load_hold_s=5)
    approach, loaded_end, final_time = physics_harness.load_schedule(
        case, MarkerCapDesign().insertion_depth, align_load_duration=True
    )
    ticks = np.arange(int(np.ceil(final_time / dt - 1e-10))) * dt
    commands = np.floor((ticks + 1e-10) * 30.0) / 30.0
    loaded = (commands >= approach) & (commands < loaded_end)
    assert loaded.sum() * dt >= 5
    assert loaded.sum() * dt <= 5 + dt


def test_measured_aligned_duration_and_terminal_frame(physics_harness):
    case = physics_harness.Case("duration_smoke", force_n=2, load_hold_s=0.1)
    result = physics_harness.run_case(case, align_load_duration=True, stop_at_first_failure=True)
    summary = result["summary"]
    loaded = [row for row in result["trace"] if row["phase"] == "sustained_load"]
    assert summary["requested_loaded_seconds_completed"]
    assert summary["actual_loaded_seconds"] >= 0.1
    assert not summary["terminated_early"]
    assert summary["stop_reason"] is None
    assert loaded[-1]["force_interval_end_s"] - loaded[0]["force_interval_start_s"] == pytest.approx(
        summary["actual_loaded_seconds"]
    )


def test_failure_stops_before_unrestrained_escape(physics_harness):
    case = physics_harness.Case("failure_stop", force_n=10, tilt_deg=8, load_hold_s=5)
    result = physics_harness.run_case(case, align_load_duration=True, stop_at_first_failure=True)
    summary = result["summary"]
    assert summary["terminated_early"]
    assert summary["stop_reason"]
    assert summary["first_failure_events"]
    assert result["first_failure_qpos"] is not None
    assert result["frame_times"][-1] == pytest.approx(summary["simulation_seconds"])
    assert not summary["requested_loaded_seconds_completed"]


@pytest.mark.parametrize("seed", (None, 0, 3, 7))
def test_material_probes_stay_inside_tapered_collider_or_nib(physics_harness, seed):
    design = MarkerCapDesign() if seed is None else sample_design(seed)
    probes = physics_harness.material_probe_points(design)
    root = ET.fromstring(make_object_model_xml(design))
    collider = root.find("./worldbody/body[@name='marker_body']/geom[@name='marker_collar_collision']")
    mesh = root.find(f"./asset/mesh[@name='{collider.get('mesh')}']")
    vertices = np.fromstring(mesh.get("vertex"), sep=" ").reshape(-1, 3)
    faces = np.fromstring(mesh.get("face"), sep=" ", dtype=int).reshape(-1, 3)
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    # Repeated axis vertices create zero-area triangles; they define no hull plane.
    valid = np.linalg.norm(normals, axis=1) > 1e-15
    normals, origins = normals[valid], triangles[valid, 0]
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    inward = np.einsum("ij,ij->i", vertices.mean(axis=0) - origins, normals) > 0
    normals[inward] *= -1
    nose_probes = probes[probes[:, 2] >= 0]
    inside_frustum = np.all(nose_probes @ normals.T - np.einsum("ij,ij->i", origins, normals) <= 1e-11, axis=1)
    nib_axis_z = np.clip(nose_probes[:, 2], design.nose_length, design.insertion_depth - design.nib_radius)
    nib_distance = np.sqrt(np.sum(nose_probes[:, :2] ** 2, axis=1) + (nose_probes[:, 2] - nib_axis_z) ** 2)
    assert np.all(inside_frustum | (nib_distance <= design.nib_radius + 1e-11))
    base = nose_probes[nose_probes[:, 2] < 0.1 * design.nose_length]
    end = nose_probes[(nose_probes[:, 2] > 0.9 * design.nose_length) & (nose_probes[:, 2] < design.nose_length)]
    assert np.linalg.norm(base[:, :2], axis=1).max() > 0.9 * design.nose_radius
    assert 0.9 * design.nose_tip_radius < np.linalg.norm(end[:, :2], axis=1).max() < design.nose_radius


@pytest.mark.parametrize("dt", (0.002, 0.001, 0.0005))
@pytest.mark.parametrize("force", (5.0, 10.0, 20.0))
def test_aligned_insertion_under_sustained_bilateral_load(physics_harness, dt, force):
    case = physics_harness.Case("test_aligned", force_n=force, timestep_s=dt)
    summary = physics_harness.run_case(case, keep_trajectory=False)["summary"]
    assert summary["finite"] and not summary["warnings"]
    assert summary["qpos_writes_during_measured_stepping"] == 0
    assert summary["peak_pair_normal_force_sum_n"] > 0
    assert summary["within_pair_penetration_limit"], summary
    assert summary["minimum_tip_end_margin_m"] > 0, summary
    assert summary["loaded_peak_blind_end_normal_force_n"] < 0.01, summary
    np.testing.assert_allclose(summary["loaded_tip_depth_range_m"], summary["insertion_length_m"], atol=0.0003)


@pytest.mark.parametrize("mode", ("blind_end", "sidewall", "rear_pen"))
def test_wrong_approaches_are_physically_blocked(physics_harness, mode):
    case = physics_harness.Case(f"test_{mode}", mode=mode, force_n=10.0, timestep_s=0.001)
    result = physics_harness.run_case(case, keep_trajectory=False)
    summary, trace = result["summary"], result["trace"]
    assert summary["finite"] and not summary["warnings"]
    assert summary["qpos_writes_during_measured_stepping"] == 0
    assert summary["peak_pair_normal_force_sum_n"] > 1.0, summary
    assert summary["within_pair_penetration_limit"], summary
    assert summary["native_reward_peak"] == 0
    assert not any(row["currently_capped"] for row in trace)
    tolerance = summary["engineering_pair_penetration_limit_m"]
    if mode == "blind_end":
        assert min(row["tip_depth_m"] for row in trace) >= summary["design"]["cap_length"] - tolerance
    elif mode == "rear_pen":
        assert max(row["tip_depth_m"] for row in trace) <= -summary["design"]["marker_length"] + tolerance
    else:
        assert max(row["tip_cap_local_x_m"] for row in trace) <= -(
            summary["design"]["nose_radius"] + summary["design"]["radial_clearance"]
        )


@pytest.mark.parametrize(
    "tilt,offset",
    (
        pytest.param(
            8.0,
            0.0,
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="COM-collocated tapered prototype exceeds penetration bounds under skewed loading.",
            ),
        ),
        (0.0, 0.004),
    ),
)
def test_off_axis_loading_stays_bounded(physics_harness, tilt, offset):
    case = physics_harness.Case("off_axis_load", force_n=10.0, tilt_deg=tilt, lateral_offset_m=offset)
    summary = physics_harness.run_case(
        case, keep_trajectory=False, align_load_duration=True, stop_at_first_failure=True
    )["summary"]
    assert summary["finite"] and not summary["warnings"]
    assert summary["stop_reason"] is None, summary
    assert summary["requested_loaded_seconds_completed"], summary
    assert summary["within_pair_penetration_limit"], summary


def test_com_squeeze_fit_loss_is_an_alignment_outcome_not_a_completed_hold(physics_harness):
    summary = physics_harness.run_case(
        physics_harness.Case("continued_squeeze", force_n=20, load_hold_s=5),
        keep_trajectory=False,
        align_load_duration=True,
        stop_at_first_failure=True,
    )["summary"]
    assert summary["finite"] and not summary["warnings"]
    assert "lost_confirmed_fit" in summary["alignment_events"], summary
    assert summary["stop_reason"] == ["lost_confirmed_fit"], summary
    assert summary["physics_bound_violations"] == [], summary
    assert not summary["requested_loaded_seconds_completed"]
    assert 0 < summary["actual_loaded_seconds"] < 5, summary
    assert summary["within_pair_penetration_limit"], summary
    np.testing.assert_allclose(summary["loaded_tip_depth_range_m"], summary["insertion_length_m"], atol=0.0003)


def test_com_squeeze_smaller_timestep_retains_actual_overlap_failure(physics_harness):
    summary = physics_harness.run_case(
        physics_harness.Case("continued_squeeze_half_ms", force_n=20, timestep_s=0.0005, load_hold_s=5),
        keep_trajectory=False,
        align_load_duration=True,
        stop_at_first_failure=True,
    )["summary"]
    assert "lost_confirmed_fit" in summary["alignment_events"]
    assert "pair_penetration_limit" in summary["physics_bound_violations"]
    assert not summary["within_pair_penetration_limit"]
    assert not summary["requested_loaded_seconds_completed"]

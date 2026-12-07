"""Native CPU fixtures for the marker/cap prototype's collision mechanics."""

from __future__ import annotations

import importlib.util
import sys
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


@pytest.mark.xfail(
    strict=True,
    reason="COM-collocated prototype exceeds penetration bounds under skewed or laterally jammed loading.",
)
@pytest.mark.parametrize("tilt,offset", ((8.0, 0.0), (0.0, 0.004)))
def test_off_axis_loading_stays_bounded(physics_harness, tilt, offset):
    case = physics_harness.Case("off_axis_load", force_n=10.0, tilt_deg=tilt, lateral_offset_m=offset)
    summary = physics_harness.run_case(case, keep_trajectory=False)["summary"]
    assert summary["finite"] and not summary["warnings"]
    assert summary["within_pair_penetration_limit"], summary


@pytest.mark.xfail(
    strict=True, reason="At 2 ms the COM-collocated 20 N fixture fails after about 0.51 s of continued squeezing."
)
def test_five_second_continued_squeeze_stays_seated(physics_harness):
    summary = physics_harness.run_case(
        physics_harness.Case("continued_squeeze", force_n=20, load_hold_s=5), keep_trajectory=False
    )["summary"]
    assert summary["finite"] and not summary["warnings"]
    assert summary["within_pair_penetration_limit"], summary
    np.testing.assert_allclose(summary["loaded_tip_depth_range_m"], summary["insertion_length_m"], atol=0.0003)

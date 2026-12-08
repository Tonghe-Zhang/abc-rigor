"""Authored chamfer containment with preserved chronological insertion gates."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest
from abc_sim.randomization.assets.marker_cap import MarkerCapDesign

from .test_marker_cap_reward import MarkerCapFixture


def pose_in_cap_frame(fixture, shoulder, axis):
    """Prescribe a retained cap-frame pose without changing evaluator history."""
    scalar = np.sqrt((1 + axis[2]) / 2)
    quat = np.array([scalar, -axis[1] / (2 * scalar), axis[0] / (2 * scalar), 0])
    joint = fixture.data.joint("marker_joint")
    joint.qpos[:] = [*(fixture.mouth + shoulder), *quat]
    joint.qvel[:] = 0


@pytest.mark.parametrize(
    ("seed", "shoulder", "axis"),
    [
        (
            34,
            [0.001235387641574688, -0.0012261209957981946, -0.00002807279236732398],
            [-0.0003252041774076433, 0.001783683907658014, 0.999998356355629],
        ),
        (
            34,
            [0.0016846140406269606, -0.00046047807730623607, -0.00004786375971441721],
            [0.0009115131669778826, -0.0023332678993776587, 0.9999968624974045],
        ),
        (
            10,
            [-0.0014357716155646628, -0.00023477187030370694, -0.000025812221659553887],
            [0.0017169561905988294, -0.0008452780612175843, 0.9999981687815446],
        ),
    ],
    ids=["seed34-first-saved-invalid", "seed34-final", "seed10-first-saved-invalid"],
)
def test_retained_chamfer_poses_preserve_legal_seating(seed, shoulder, axis):
    """Use saved geometry through prescribed increments, not a dynamic replay."""
    fixture = MarkerCapFixture(seed=seed, seat_dwell_s=0.3)
    fixture.seat()
    shoulder, axis = np.asarray(shoulder), np.asarray(axis)
    assert np.linalg.norm(shoulder[:2]) > fixture.design.radial_clearance + 0.00005
    for fraction in np.linspace(0, 1, 101)[1:]:
        direction = (1 - fraction) * np.array([0, 0, 1]) + fraction * axis
        direction /= np.linalg.norm(direction)
        pose_in_cap_frame(fixture, fraction * shoulder, direction)
        result = fixture.sample()
        assert result.metrics["entry_valid"]
        assert result.metrics["currently_capped"]
    assert result.scalar_reward() == pytest.approx(0.8)
    assert result.metrics["placement_credit"] == 0
    assert result.metrics["object_penetration_m"] <= fixture.evaluator.penetration_tolerance_m


def test_chamfer_profile_uses_authored_dimensions():
    design = replace(MarkerCapDesign(), chamfer_depth=0.004, chamfer_width=0.0016)
    fixture = MarkerCapFixture(design=design)
    evaluator = fixture.evaluator
    assert evaluator._mouth_radius == pytest.approx(design.bore_radius + design.chamfer_width)
    assert evaluator._chamfer_depth == pytest.approx(design.chamfer_depth)
    slope = (design.nose_tip_radius - design.nose_radius) / design.nose_length
    offset = design.radial_clearance - 0.8 * slope * design.chamfer_depth
    assert evaluator._inserted_envelope(np.array([offset, 0, 0]), np.array([0, 0, 1]))[0]


@pytest.mark.parametrize("tilt", [0.0, np.deg2rad(3)])
def test_chamfer_knee_rejects_wall_crossing_even_when_section_endpoints_fit(tilt):
    fixture = MarkerCapFixture(design=MarkerCapDesign())
    evaluator, design = fixture.evaluator, fixture.design
    axis = np.array([-np.sin(tilt), 0, np.cos(tilt)])
    slope = (design.nose_tip_radius - design.nose_radius) / design.nose_length
    knee = (design.chamfer_depth - design.nose_radius * np.sin(tilt)) / (axis[2] + slope * np.sin(tilt))
    knee_radius = design.nose_radius + slope * knee
    offset = design.bore_radius - knee_radius + 0.0002 - knee * axis[0]
    shoulder = np.array([offset, 0, 0])
    for coordinate in (0.0, design.nose_length):
        radius = design.nose_radius + slope * coordinate
        center = shoulder + coordinate * axis
        upper = center[2] + radius * np.sin(tilt)
        available = design.bore_radius + design.chamfer_width * np.clip(1 - upper / design.chamfer_depth, 0, 1)
        assert np.linalg.norm(center[:2]) + radius <= available + 0.00005
    assert not evaluator._inserted_envelope(shoulder, axis)[0]
    pose_in_cap_frame(fixture, shoulder, axis)
    result = fixture.sample()
    collar = fixture.model.geom("marker_collar_collision").id
    walls = {fixture.model.geom(f"cap_wall_{index:02}").id for index in range(24)}
    assert any(
        collar in (contact.geom1, contact.geom2)
        and ({contact.geom1, contact.geom2} & walls)
        and contact.dist < -0.00005
        for contact in fixture.data.contact
    )
    assert not result.metrics["entry_valid"]
    assert result.metrics["current_alignment_insertion_credit"] == 0
    assert not result.metrics["insertion_eligible"]


def test_nib_swept_sphere_checks_chamfer_knee():
    fixture = MarkerCapFixture(design=MarkerCapDesign())
    design = fixture.design
    angle = np.deg2rad(15)
    axis = np.array([-np.sin(angle), 0, np.cos(angle)])
    shoulder_z = 0.001 - design.nib_radius - design.nose_length * axis[2]
    knee = (design.chamfer_depth - shoulder_z - design.nib_radius) / axis[2]
    shoulder_x = design.bore_radius - design.nib_radius + 0.0001 - knee * axis[0]
    shoulder = np.array([shoulder_x, 0, shoulder_z])
    assert shoulder_z + design.nose_length * axis[2] + design.nose_tip_radius * np.sin(angle) < 0
    for coordinate in (design.nose_length, design.insertion_depth - design.nib_radius):
        center = shoulder + coordinate * axis
        upper = center[2] + design.nib_radius
        available = design.bore_radius + design.chamfer_width * np.clip(1 - upper / design.chamfer_depth, 0, 1)
        assert np.linalg.norm(center[:2]) + design.nib_radius <= available + 0.00005
    assert not fixture.evaluator._inserted_envelope(shoulder, axis)[0]


@pytest.mark.parametrize("invalid", ["side_entry", "jump", "rear", "blind_end"])
def test_chamfer_profile_preserves_invalid_entry_guards(invalid):
    fixture = MarkerCapFixture()
    if invalid == "side_entry":
        fixture.pose(depth=0.01, lateral=0.02)
        fixture.sample()
        fixture.pose(depth=0.01)
    elif invalid == "jump":
        fixture.pose(depth=fixture.nose_length)
    elif invalid == "rear":
        fixture.pose(depth=0.01, angle=np.pi)
    else:
        fixture.pose(depth=fixture.cavity_depth + 0.005)
    result = fixture.sample(0.4)
    assert not result.metrics["entry_valid"]
    assert not result.metrics["seated_once"]
    assert result.metrics["current_alignment_insertion_credit"] == 0
    assert not result.metrics["insertion_eligible"]
    assert not result.scalar_success()


def lateral_for_wall_excess(fixture, excess, *, shoulder_depth=0.0):
    design = fixture.design
    slope = (design.nose_tip_radius - design.nose_radius) / design.nose_length
    knee_radius = design.nose_radius + slope * (design.chamfer_depth - shoulder_depth)
    return design.bore_radius - knee_radius + excess


def move_lateral(fixture, destination):
    tip = fixture.data.site_xpos[fixture.model.site("marker_tip").id]
    initial = float(((tip - fixture.mouth) @ fixture.common_rotation)[0])
    count = max(1, int(np.ceil(abs(destination - initial) / 0.0001)))
    for lateral in np.linspace(initial, destination, count + 1)[1:]:
        fixture.pose(depth=fixture.nose_length, lateral=float(lateral))
        result = fixture.sample()
    return result


def assert_bounded_transient(fixture, result, lateral, *, shoulder_depth=0.0):
    evaluator = fixture.evaluator
    shoulder, axis = np.array([lateral, 0, shoulder_depth]), np.array([0, 0, 1])
    assert not evaluator._inserted_envelope(shoulder, axis)[0]
    assert evaluator._inserted_envelope(shoulder, axis, radial_tolerance=evaluator.penetration_tolerance_m)[0]
    assert result.metrics["object_penetration_m"] <= evaluator.penetration_tolerance_m
    assert not result.metrics["currently_capped"]
    assert not result.metrics["insertion_eligible"]
    assert result.metrics["current_alignment_insertion_credit"] == 0
    assert result.metrics["seat_dwell_s"] == 0
    assert result.metrics["placement_dwell_s"] == 0
    assert result.metrics["placement_credit"] == 0
    assert not result.scalar_success()


def test_confirmed_seat_retains_bounded_contact_history_without_placement_credit():
    fixture = MarkerCapFixture(design=MarkerCapDesign(), placement_dwell_s=0.3)
    fixture.earn_grasp()
    fixture.seat()
    lateral = lateral_for_wall_excess(fixture, 0.0001)
    transient = move_lateral(fixture, lateral)
    assert_bounded_transient(fixture, transient, lateral)
    assert transient.metrics["entry_valid"]
    assert transient.scalar_reward() == pytest.approx(0.9)

    fixture.table_pose()
    fixture.pose(depth=fixture.nose_length, lateral=lateral)
    supported = fixture.sample(fixture.placement_dwell_s + 2 * fixture.dt)
    assert supported.metrics["table_support_n"] > 0.01
    assert_bounded_transient(fixture, supported, lateral)
    assert supported.metrics["entry_valid"]
    assert supported.metrics["reward_events"] == transient.metrics["reward_events"]

    recovered = move_lateral(fixture, 0)
    assert recovered.metrics["entry_valid"]
    assert recovered.metrics["currently_capped"]
    assert recovered.metrics["placement_credit"] == 0
    placed = fixture.sample(fixture.placement_dwell_s + 2 * fixture.dt)
    assert placed.scalar_reward() == pytest.approx(1.0)
    assert placed.scalar_success()
    assert sum(event["event"] == "confirmed_seat" for event in placed.metrics["reward_event_log"]) == 1


def test_bounded_contact_before_confirmed_seat_invalidates_entry():
    fixture = MarkerCapFixture(design=MarkerCapDesign())
    inserted = fixture.insert()
    assert inserted.metrics["entry_valid"]
    assert not inserted.metrics["seated_once"]
    lateral = lateral_for_wall_excess(fixture, 0.0001)
    fixture.pose(depth=fixture.nose_length, lateral=lateral)
    transient = fixture.sample(0.1)
    assert_bounded_transient(fixture, transient, lateral)
    assert not transient.metrics["entry_valid"]
    assert not transient.metrics["seated_once"]
    recovered = move_lateral(fixture, 0)
    assert not recovered.metrics["entry_valid"]
    assert not fixture.sample(0.1).metrics["seated_once"]


@pytest.mark.parametrize("invalid", ["wall_exit", "wrong_end", "over_depth"])
def test_earned_seat_cannot_restore_history_after_hard_geometry_failure(invalid):
    fixture = MarkerCapFixture(design=MarkerCapDesign())
    fixture.seat()
    tolerance = fixture.evaluator.penetration_tolerance_m
    if invalid == "wall_exit":
        lateral = lateral_for_wall_excess(fixture, tolerance + 0.0001)
        failed = move_lateral(fixture, lateral)
    elif invalid == "wrong_end":
        fixture.pose(depth=fixture.nose_length, angle=np.pi)
        failed = fixture.sample()
    else:
        fixture.pose(depth=fixture.nose_length + tolerance + 0.0001)
        failed = fixture.sample()
    assert failed.metrics["seated_once"]
    assert not failed.metrics["entry_valid"]
    assert not failed.metrics["currently_capped"]

    lateral = lateral_for_wall_excess(fixture, 0.0001)
    fixture.pose(depth=fixture.nose_length, lateral=lateral)
    transient = fixture.sample()
    assert_bounded_transient(fixture, transient, lateral)
    assert not transient.metrics["entry_valid"]
    recovered = move_lateral(fixture, 0)
    assert not recovered.metrics["entry_valid"]
    assert not recovered.metrics["currently_capped"]
    fixture.table_pose()
    assert not fixture.sample(0.1).scalar_success()


def test_jump_during_bounded_strict_fit_failure_invalidates_history():
    fixture = MarkerCapFixture(design=MarkerCapDesign())
    fixture.seat()
    lateral = lateral_for_wall_excess(fixture, 0.0001)
    assert move_lateral(fixture, lateral).metrics["entry_valid"]
    shoulder_depth = -(2 * fixture.design.nib_radius + 0.0001)
    jumped_lateral = lateral_for_wall_excess(fixture, 0.0001, shoulder_depth=shoulder_depth)
    fixture.pose(depth=fixture.nose_length + shoulder_depth, lateral=jumped_lateral)
    jumped = fixture.sample()
    assert_bounded_transient(fixture, jumped, jumped_lateral, shoulder_depth=shoulder_depth)
    assert not jumped.metrics["entry_valid"]
    fixture.move_depth(fixture.nose_length, lateral=lateral)
    assert not fixture.sample().metrics["entry_valid"]
    recovered = move_lateral(fixture, 0)
    assert not recovered.metrics["entry_valid"]
    assert not recovered.metrics["currently_capped"]


def test_earned_seat_withdrawal_requires_fresh_mouth_entry():
    fixture = MarkerCapFixture(design=MarkerCapDesign())
    fixture.seat()
    withdrawn = fixture.move_depth(-0.005)
    assert withdrawn.metrics["seated_once"]
    assert not withdrawn.metrics["entry_valid"]
    reentered = fixture.insert()
    assert reentered.metrics["entry_valid"]
    assert reentered.metrics["currently_capped"]
    lateral = lateral_for_wall_excess(fixture, 0.0001)
    transient = move_lateral(fixture, lateral)
    assert_bounded_transient(fixture, transient, lateral)
    assert transient.metrics["entry_valid"]


def test_initially_capped_pose_cannot_create_bounded_contact_history():
    fixture = MarkerCapFixture(design=MarkerCapDesign())
    fixture.pose(depth=fixture.nose_length)
    mujoco.mj_forward(fixture.model, fixture.data)
    fixture.evaluator.after_reset(fixture.model, fixture.data)
    initial = fixture.sample(0.1)
    assert not initial.metrics["entry_valid"]
    assert not initial.metrics["seated_once"]
    lateral = lateral_for_wall_excess(fixture, 0.0001)
    transient = move_lateral(fixture, lateral)
    assert_bounded_transient(fixture, transient, lateral)
    assert not transient.metrics["entry_valid"]
    recovered = move_lateral(fixture, 0)
    assert not recovered.metrics["entry_valid"]
    assert not fixture.sample(0.1).metrics["seated_once"]

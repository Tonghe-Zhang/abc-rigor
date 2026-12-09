"""Directed marker capping, physical entry history, and earned reward contracts."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from abc_sim.randomization.assets.marker_cap import make_object_model_xml, sample_design
from abc_sim.task_eval.marker_cap import MarkerCapEvaluator


class MarkerCapFixture:
    """Prescribe small pose increments and inspect the real solved-contact evaluator."""

    def __init__(
        self, seed=0, *, design=None, seat_dwell_s=0.03, placement_dwell_s=0.03, common_angle=0.0, initial_pose=None
    ):
        self.design = sample_design(seed) if design is None else design
        self.model = mujoco.MjModel.from_xml_string(make_object_model_xml(self.design))
        self.data = mujoco.MjData(self.model)
        self.evaluator = MarkerCapEvaluator(
            model=self.model,
            spec=SimpleNamespace(name="rl_cap_marker"),
            seat_dwell_s=seat_dwell_s,
            placement_dwell_s=placement_dwell_s,
        )
        self.seat_dwell_s = seat_dwell_s
        self.placement_dwell_s = placement_dwell_s
        self.dt = self.model.opt.timestep
        self.tip_local = self.model.site("marker_tip").pos.copy()
        self.shoulder_local = self.model.site("marker_shoulder").pos.copy()
        self.mouth_local = self.model.site("cap_mouth").pos.copy()
        self.inner_end_local = self.model.site("cap_inner_end").pos.copy()
        self.nose_length = float(np.linalg.norm(self.tip_local - self.shoulder_local))
        self.cavity_depth = float(np.linalg.norm(self.inner_end_local - self.mouth_local))
        self.mouth = np.array([0.0, 0.0, self.model.geom("table_plane").pos[2] + 0.4])
        self.common_quat = np.array([np.cos(common_angle / 2), 0, np.sin(common_angle / 2), 0])
        self.common_rotation = np.empty(9)
        mujoco.mju_quat2Mat(self.common_rotation, self.common_quat)
        self.common_rotation = self.common_rotation.reshape(3, 3)
        self.depth = -0.005
        self.park_hands()
        self.pose(**{"depth": self.depth, **(initial_pose or {})})
        mujoco.mj_forward(self.model, self.data)
        self.evaluator.after_reset(self.model, self.data)

    def park_hands(self):
        for arm in ("left", "right"):
            body = self.model.body(f"{arm}_arm")
            mocap = int(body.mocapid[0])
            if mocap < 0:
                raise AssertionError("Marker-cap fixture hands require movable mocap bodies.")
            self.data.mocap_pos[mocap] = [2.0, 0.0, 2.0]
            self.data.mocap_quat[mocap] = [1, 0, 0, 0]

    def grip(self, arm, target):
        """Close the fixture's two opposed pads around the selected real body."""
        mujoco.mj_forward(self.model, self.data)
        if target == "marker":
            body = self.model.body("marker_body").id
            z = -(self.design.marker_length - self.design.insertion_depth) / 2
            sides = self.design.barrel_sides
            radius = self.design.barrel_radius
            if sides:
                radius *= max(abs(np.sin(2 * np.pi * index / sides)) for index in range(sides))
        elif target == "cap":
            body = self.model.body("marker_cap").id
            z = self.design.cavity_depth + self.design.wall_thickness / 2
            radius = self.model.geom("cap_blind_end").size[0]
        else:
            raise AssertionError(target)
        hand = int(self.model.body(f"{arm}_arm").mocapid[0])
        rotation = self.data.xmat[body].reshape(3, 3)
        self.data.mocap_pos[hand] = self.data.xpos[body] + rotation @ [0, 0, z]
        self.data.mocap_quat[hand] = self.data.xquat[body]
        for finger in ("left", "right"):
            name = f"{arm}_{finger}_finger"
            close = 0.03 - 0.004 - radius + 0.0001
            self.data.joint(name).qpos[:] = close
            self.data.joint(name).qvel[:] = 0
            self.data.ctrl[self.model.actuator(name).id] = close

    def earn_grasp(self, *, marker_arm="left", cap_arm="right"):
        self.grip(marker_arm, "marker")
        self.grip(cap_arm, "cap")
        result = self.sample(0.10)
        assert result.metrics["dual_grasp_latched"], result.metrics
        assert result.metrics["grasp_credit"] == pytest.approx(0.1)
        self.park_hands()
        return self.sample()

    def table_pose(self, *, capped=True, hover=0.0):
        """Lay the fitted pair horizontally, with real upward table contact."""
        self.park_hands()
        self.common_quat[:] = [np.sqrt(0.5), 0, np.sqrt(0.5), 0]
        matrix = np.empty(9)
        mujoco.mju_quat2Mat(matrix, self.common_quat)
        self.common_rotation = matrix.reshape(3, 3)
        radius = max(self.design.barrel_radius, self.model.geom("cap_blind_end").size[0])
        self.mouth[2] = self.model.geom("table_plane").pos[2] + radius - 0.0001 + hover
        self.pose(depth=self.nose_length if capped else -0.030)

    def pose(self, *, depth, lateral=0.0, angle=0.0, roll=0.0):
        """Set tip coordinates in the cap mouth frame, with directed pen tilt."""
        cy, sy = np.cos(angle / 2), np.sin(angle / 2)
        cz, sz = np.cos(roll / 2), np.sin(roll / 2)
        local_quat = np.array([cy * cz, sy * sz, sy * cz, cy * sz])
        quat = np.empty(4)
        mujoco.mju_mulQuat(quat, self.common_quat, local_quat)
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, quat)
        cap = self.data.joint("cap_joint")
        cap.qpos[:] = [*(self.mouth - self.common_rotation @ self.mouth_local), *self.common_quat]
        cap.qvel[:] = 0
        tip = self.mouth + self.common_rotation @ [lateral, 0.0, depth]
        marker = self.data.joint("marker_joint")
        marker.qpos[:] = [*(tip - rotation.reshape(3, 3) @ self.tip_local), *quat]
        marker.qvel[:] = 0
        self.depth = depth

    def sample(self, seconds=None):
        """Observe real solved contacts once at each prescribed physics instant."""
        count = 1 if seconds is None else max(1, int(np.ceil(seconds / self.dt)))
        for _ in range(count):
            self.data.time += self.dt
            mujoco.mj_forward(self.model, self.data)
            self.evaluator.after_physics_step(self.model, self.data)
        return self.evaluator.evaluate_model_data(self.model, self.data)

    def move_depth(self, destination, *, increment=0.0001, **pose):
        count = max(1, int(np.ceil(abs(destination - self.depth) / increment)))
        for depth in np.linspace(self.depth, destination, count + 1)[1:]:
            self.pose(depth=float(depth), **pose)
            result = self.sample()
        return result

    def insert(self):
        return self.move_depth(self.nose_length)

    def seat(self):
        self.insert()
        return self.sample(self.seat_dwell_s + 2 * self.dt)


@pytest.fixture
def fixture():
    return MarkerCapFixture()


def assert_no_current_capping(result):
    assert result.metrics["current_alignment_insertion_credit"] == 0
    assert result.metrics["insertion_fraction"] == 0
    assert not result.metrics["insertion_eligible"]
    assert not result.metrics["currently_capped"]
    assert not result.metrics["seated_once"]
    assert not result.scalar_success()


def solved_finger_contacts(fixture):
    """Identify positive forces directly from MuJoCo's contact solution."""
    objects = {fixture.model.body(body).id: name for body, name in [("marker_body", "marker"), ("marker_cap", "cap")]}
    pads = {
        fixture.model.geom(f"{arm}_{finger}_finger_pad").id: (arm, finger)
        for arm in ("left", "right")
        for finger in ("left", "right")
    }
    touched = set()
    force = np.empty(6)
    for index, contact in enumerate(fixture.data.contact):
        mujoco.mj_contactForce(fixture.model, fixture.data, index, force)
        if force[0] <= 0.02:
            continue
        for mine, other in [(contact.geom1, contact.geom2), (contact.geom2, contact.geom1)]:
            body = fixture.model.geom_bodyid[mine]
            if body in objects and other in pads:
                touched.add((objects[body], *pads[other]))
    return touched


def solved_state_snapshot(fixture):
    """Retain integration and solved-contact arrays across an observer read."""
    data = fixture.data
    state = {
        name: getattr(data, name).copy()
        for name in ("qpos", "qvel", "qacc", "xpos", "xmat", "site_xpos", "cvel", "efc_force")
    }
    state.update(
        {f"contact_{name}": getattr(data.contact, name).copy() for name in ("dist", "pos", "frame", "geom1", "geom2")}
    )
    forces = np.empty((data.ncon, 6))
    for index in range(data.ncon):
        mujoco.mj_contactForce(fixture.model, data, index, forces[index])
    state["contact_forces"] = forces
    return state


@pytest.mark.parametrize(
    "pose",
    [
        {"depth": -0.005, "angle": np.pi},
        {"depth": 0.010, "angle": np.pi},
        {"depth": 0.010, "angle": np.pi / 2},
        {"depth": 0.010, "lateral": 0.020},
        {"depth": 0.100},
    ],
    ids=["flipped-outside", "rear-end-first", "perpendicular-sidewall", "parallel-beside-cap", "through-blind-end"],
)
def test_invalid_directed_poses_cannot_earn_capping_credit(pose):
    fixture = MarkerCapFixture(initial_pose=pose)
    result = fixture.sample(0.05)
    assert_no_current_capping(result)
    assert result.metrics["alignment_insertion_credit"] == 0
    assert not result.metrics["entry_valid"]


def test_close_coaxial_approach_is_partial_and_not_a_seat(fixture):
    initial = fixture.evaluator.evaluate_model_data(fixture.model, fixture.data)
    assert initial.metrics["best_alignment_insertion_credit"] == initial.metrics["current_alignment_insertion_credit"]
    assert 0 < initial.metrics["best_alignment_insertion_credit"] <= 0.156
    result = fixture.sample(0.05)
    assert 0 < result.metrics["alignment_insertion_credit"] < 0.2
    assert not result.metrics["entry_valid"]
    assert not result.metrics["currently_capped"]
    assert not result.metrics["seated_once"]
    assert result.metrics["placement_credit"] == 0


@pytest.mark.parametrize(
    "poses",
    [
        [{"lateral": 0.012}, {"lateral": 0.006}, {"lateral": 0.0}],
        [{"angle": np.deg2rad(15)}, {"angle": np.deg2rad(8)}, {"angle": 0.0}],
        [{"depth": -0.040}, {"depth": -0.020}, {"depth": -0.005}],
    ],
    ids=["lateral-correction", "directed-angle-correction", "axial-approach"],
)
def test_outside_approach_has_dense_joint_progress_without_requiring_neck_inside(fixture, poses):
    credits = []
    for pose in poses:
        fixture.pose(**{"depth": -0.015, **pose})
        result = fixture.sample()
        credits.append(result.metrics["current_alignment_insertion_credit"])
        assert not result.metrics["entry_valid"]
        assert not result.metrics["seated_once"]
        assert result.metrics["placement_credit"] == 0
    assert 0 < credits[0] < credits[1] < credits[2] < 0.2


def test_teleport_from_outside_to_seated_depth_does_not_create_entry(fixture):
    fixture.pose(depth=-0.080)
    fixture.sample()
    fixture.pose(depth=fixture.nose_length)
    result = fixture.sample(0.1)
    assert_no_current_capping(result)
    assert not result.metrics["entry_valid"]


def test_teleport_within_an_entered_segment_invalidates_its_history(fixture):
    entered = fixture.move_depth(fixture.nose_length / 4)
    assert entered.metrics["entry_valid"]
    fixture.pose(depth=fixture.nose_length)
    invalid = fixture.sample(0.1)
    assert_no_current_capping(invalid)
    assert not invalid.metrics["entry_valid"]
    fixture.move_depth(-0.005)
    assert fixture.seat().metrics["seated_once"]


def test_centered_inside_endpoint_cannot_hide_a_mouth_edge_crossing(fixture):
    radial_limit = fixture.design.bore_radius - fixture.design.nib_radius
    start = np.array([radial_limit + 0.0004, 0.0, -0.00001])
    end = np.array([0.0, 0.0, 0.0005])
    assert np.linalg.norm(end - start) < 2 * fixture.design.nib_radius
    fraction = -start[2] / (end[2] - start[2])
    crossing = start + fraction * (end - start)
    assert np.linalg.norm(crossing[:2]) > radial_limit
    fixture.pose(depth=start[2], lateral=start[0])
    fixture.sample()
    fixture.pose(depth=end[2], lateral=end[0])
    result = fixture.sample(0.1)
    assert_no_current_capping(result)
    assert not result.metrics["entry_valid"]


def test_side_entry_at_positive_depth_never_becomes_valid_by_waiting(fixture):
    fixture.pose(depth=fixture.nose_length / 2, lateral=0.05)
    fixture.sample()
    for lateral in np.linspace(0.05, 0.0, 501)[1:]:
        fixture.pose(depth=fixture.nose_length / 2, lateral=float(lateral))
        fixture.sample()
    result = fixture.sample(0.1)
    assert_no_current_capping(result)
    assert not result.metrics["entry_valid"]


def test_valid_entry_retains_best_partial_reward_through_withdrawal_and_reentry(fixture):
    entered = fixture.move_depth(fixture.nose_length / 2)
    assert entered.metrics["entry_valid"]
    partial = entered.metrics["alignment_insertion_credit"]
    assert 0 < partial < 0.8
    outside = fixture.move_depth(-0.005)
    assert not outside.metrics["entry_valid"]
    assert outside.metrics["alignment_insertion_credit"] == pytest.approx(partial)
    assert outside.metrics["current_alignment_insertion_credit"] < partial
    repeated = fixture.move_depth(fixture.nose_length / 2)
    assert repeated.metrics["entry_valid"]
    assert repeated.metrics["alignment_insertion_credit"] == pytest.approx(partial)


def test_best_approach_survives_withdrawal_but_stays_below_real_entry(fixture):
    approach = fixture.move_depth(0.0)
    assert approach.metrics["alignment_insertion_credit"] == pytest.approx(0.156)
    withdrawn = fixture.move_depth(-0.05)
    assert withdrawn.metrics["current_alignment_insertion_credit"] < 0.156
    assert withdrawn.metrics["alignment_insertion_credit"] == pytest.approx(0.156)
    entered = fixture.move_depth(0.0001, angle=np.deg2rad(12))
    assert entered.metrics["entry_valid"]
    assert entered.metrics["alignment_insertion_credit"] > 0.156
    assert entered.metrics["alignment_insertion_credit"] < 0.72
    assert not entered.metrics["seated_once"]


@pytest.mark.parametrize(
    "invalid_pose",
    [
        {"depth": 0.01, "lateral": 0.02},
        {"depth": 0.01, "angle": np.pi},
        {"depth": 0.01, "angle": np.pi / 2},
        {"depth": 0.10},
        {"depth": 0.0, "angle": np.pi},
    ],
    ids=["beside", "rear-first", "sidewall", "blind-end", "reversed-outside"],
)
def test_invalid_geometry_cannot_increase_earned_partial_maximum(fixture, invalid_pose):
    earned = fixture.move_depth(fixture.nose_length / 2)
    credit = earned.metrics["alignment_insertion_credit"]
    fixture.pose(**invalid_pose)
    invalid = fixture.sample(0.4)
    assert_no_current_capping(invalid)
    assert not invalid.metrics["entry_valid"]
    assert invalid.metrics["alignment_insertion_credit"] == pytest.approx(credit)
    assert invalid.metrics["best_alignment_insertion_credit"] == pytest.approx(credit)
    assert invalid.metrics["seat_dwell_s"] == invalid.metrics["placement_dwell_s"] == 0
    assert invalid.metrics["placement_credit"] == 0


def test_teleport_after_partial_progress_cannot_increase_retained_credit(fixture):
    earned = fixture.move_depth(fixture.nose_length / 4)
    fixture.pose(depth=fixture.nose_length)
    invalid = fixture.sample(0.4)
    assert_no_current_capping(invalid)
    assert not invalid.metrics["entry_valid"]
    assert invalid.metrics["alignment_insertion_credit"] == earned.metrics["alignment_insertion_credit"]


def test_lateral_loss_then_recentering_inside_cannot_improve_the_bank(fixture):
    earned = fixture.move_depth(fixture.nose_length / 2)
    credit = earned.metrics["alignment_insertion_credit"]
    fixture.pose(depth=fixture.nose_length / 2, lateral=0.02)
    assert_no_current_capping(fixture.sample())
    fixture.pose(depth=fixture.nose_length / 2)
    centered = fixture.sample(0.4)
    assert_no_current_capping(centered)
    assert not centered.metrics["entry_valid"]
    assert centered.metrics["alignment_insertion_credit"] == pytest.approx(credit)
    fixture.move_depth(-0.005)
    deeper = fixture.move_depth(fixture.nose_length * 0.75)
    assert deeper.metrics["entry_valid"]
    assert deeper.metrics["alignment_insertion_credit"] > credit


@pytest.mark.parametrize("outside_angle", [np.pi, np.deg2rad(21)])
def test_crossing_requires_a_previously_directed_pose(fixture, outside_angle):
    fixture.pose(depth=-0.00001, angle=outside_angle)
    fixture.sample()
    before = fixture.evaluator.evaluate_model_data(fixture.model, fixture.data)
    fixture.pose(depth=0.00001)
    result = fixture.sample(0.1)
    assert_no_current_capping(result)
    assert not result.metrics["entry_valid"]
    assert result.metrics["alignment_insertion_credit"] == before.metrics["alignment_insertion_credit"]


def test_rotation_about_inserted_tip_cannot_preserve_entry(fixture):
    entered = fixture.move_depth(0.0005)
    assert entered.metrics["entry_valid"]
    fixture.pose(depth=0.0005, angle=np.deg2rad(19))
    result = fixture.sample()
    assert result.metrics["object_penetration_m"] == 0
    assert not result.metrics["entry_valid"]
    assert_no_current_capping(result)
    assert result.metrics["alignment_insertion_credit"] == entered.metrics["alignment_insertion_credit"]


def test_reset_clears_partial_bank_and_observes_only_the_new_pose(fixture):
    earned = fixture.move_depth(fixture.nose_length / 2)
    assert earned.metrics["best_alignment_insertion_credit"] > 0.156
    fixture.pose(depth=-0.005, angle=np.pi)
    fixture.evaluator.reset()
    mujoco.mj_forward(fixture.model, fixture.data)
    fixture.evaluator.after_reset(fixture.model, fixture.data)
    reset = fixture.evaluator.evaluate_model_data(fixture.model, fixture.data)
    assert reset.metrics["best_alignment_insertion_credit"] == 0
    assert reset.scalar_reward() == 0
    assert_no_current_capping(reset)


def test_repeated_partial_attempts_cannot_accumulate_credit(fixture):
    peak = fixture.move_depth(fixture.nose_length / 2).scalar_reward()
    for _ in range(3):
        fixture.move_depth(-0.005)
        result = fixture.move_depth(fixture.nose_length / 2)
        assert result.scalar_reward() == pytest.approx(peak)
        assert not result.metrics["seated_once"]


def test_progress_trace_retains_joint_candidates_and_separates_current_placement(fixture, record_property):
    rows = []

    def record(phase, result):
        rows.append({"phase": phase, "time_s": float(fixture.data.time), **result.to_info(squeeze=True)})
        return result

    record("reset_approach", fixture.evaluator.evaluate_model_data(fixture.model, fixture.data))
    record("mouth_approach", fixture.move_depth(0.0))
    entered = record("half_inserted", fixture.move_depth(fixture.nose_length / 2))
    assert entered.scalar_reward() == pytest.approx(0.438)
    record("withdrawn", fixture.move_depth(-0.005))
    fixture.pose(depth=fixture.nose_length / 2, lateral=0.02)
    invalid = record("beside_cap", fixture.sample(0.1))
    assert_no_current_capping(invalid)
    fixture.pose(depth=fixture.nose_length / 2)
    centered = record("recentered_inside_without_entry", fixture.sample(0.1))
    assert_no_current_capping(centered)
    assert centered.scalar_reward() == entered.scalar_reward()
    fixture.move_depth(-0.005)
    record("fresh_deeper_entry", fixture.move_depth(fixture.nose_length * 0.75))
    record("seated", fixture.seat())
    fixture.move_depth(-0.05)
    fixture.table_pose(capped=False)
    uncapped = record("uncapped_on_table", fixture.sample(fixture.placement_dwell_s + 0.05))
    assert uncapped.metrics["current_alignment_insertion_credit"] < 0.156
    assert uncapped.metrics["alignment_insertion_credit"] == pytest.approx(0.8)
    assert uncapped.metrics["placement_credit"] == 0
    assert not uncapped.scalar_success()
    rewards = [row["reward"] for row in rows]
    assert all(previous <= current for previous, current in zip(rewards, rewards[1:]))
    record_property("prescribed_progress_trace", json.dumps(rows, sort_keys=True))


def test_invalid_inside_segment_requires_fresh_mouth_entry(fixture):
    fixture.move_depth(fixture.nose_length / 2)
    fixture.pose(depth=fixture.nose_length / 2, lateral=0.020)
    invalid = fixture.sample()
    assert not invalid.metrics["entry_valid"]
    fixture.pose(depth=fixture.nose_length / 2)
    assert_no_current_capping(fixture.sample(0.1))
    fixture.move_depth(-0.005)
    valid = fixture.move_depth(fixture.nose_length / 2)
    assert valid.metrics["entry_valid"]
    assert valid.metrics["alignment_insertion_credit"] > 0


def test_whole_neck_must_fit_even_when_tip_is_on_axis(fixture):
    fixture.move_depth(fixture.nose_length * 0.9)
    fixture.pose(depth=fixture.nose_length * 0.9, angle=np.deg2rad(10))
    result = fixture.sample(0.05)
    collar = fixture.model.geom("marker_collar_collision").id
    walls = {fixture.model.geom(f"cap_wall_{index:02}").id for index in range(24)}
    assert any(
        collar in (contact.geom1, contact.geom2) and ({contact.geom1, contact.geom2} & walls) and contact.dist < 0
        for contact in fixture.data.contact
    )
    assert_no_current_capping(result)
    assert not result.metrics["entry_valid"]


def test_offset_collar_cannot_cross_actual_shell_when_tip_center_is_inside_bore(fixture):
    depth = fixture.nose_length * 0.75
    fixture.move_depth(depth)
    design = fixture.design
    at_bore_start = design.insertion_depth - depth + design.chamfer_depth
    radius = design.nose_radius + (design.nose_tip_radius - design.nose_radius) * at_bore_start / design.nose_length
    offset = design.bore_radius - radius + 0.0005
    assert offset < fixture.design.bore_radius
    for lateral in np.linspace(0.0, offset, 101)[1:]:
        fixture.pose(depth=depth, lateral=float(lateral))
        result = fixture.sample()
    collar = fixture.model.geom("marker_collar_collision").id
    walls = {fixture.model.geom(f"cap_wall_{index:02}").id for index in range(24)}
    assert any(
        collar in (contact.geom1, contact.geom2) and ({contact.geom1, contact.geom2} & walls) and contact.dist < 0
        for contact in fixture.data.contact
    )
    assert_no_current_capping(result)
    assert not result.metrics["entry_valid"]


def test_partly_inserted_taper_can_fit_where_a_full_radius_cylinder_cannot(fixture):
    depth = fixture.nose_length * 0.75
    fixture.move_depth(depth)
    offset = fixture.design.radial_clearance + 0.0003
    assert offset + fixture.design.nose_radius > fixture.design.bore_radius
    for lateral in np.linspace(0.0, offset, 101)[1:]:
        fixture.pose(depth=depth, lateral=float(lateral))
        result = fixture.sample()
    assert result.metrics["entry_valid"]
    assert result.metrics["alignment_insertion_credit"] > 0
    assert result.metrics["object_penetration_m"] == 0
    assert not result.metrics["seated_once"]


def test_nib_envelope_must_fit_when_collar_has_not_reached_mouth(fixture):
    radius = fixture.design.nib_radius
    depth = 2 * radius - 0.0002
    fixture.move_depth(depth)
    nib_center = depth - radius
    shell_radius = fixture.design.bore_radius + fixture.design.chamfer_width * max(
        0.0, 1 - nib_center / fixture.design.chamfer_depth
    )
    offset = shell_radius - radius + 0.0003
    assert offset < fixture.design.bore_radius
    for lateral in np.linspace(0.0, offset, 201)[1:]:
        fixture.pose(depth=depth, lateral=float(lateral))
        result = fixture.sample()
    nib = fixture.model.geom("marker_nib_collision").id
    walls = {fixture.model.geom(f"cap_wall_{index:02}").id for index in range(24)}
    assert any(
        nib in (contact.geom1, contact.geom2) and ({contact.geom1, contact.geom2} & walls) and contact.dist < 0
        for contact in fixture.data.contact
    )
    assert_no_current_capping(result)
    assert not result.metrics["entry_valid"]


def test_legal_nib_entry_does_not_require_the_outside_collar_to_fit_the_bore(fixture):
    angle = np.deg2rad(12)
    fixture.pose(depth=-0.005, angle=angle)
    fixture.sample()
    result = fixture.move_depth(fixture.design.nib_radius / 2, angle=angle)
    assert result.metrics["entry_valid"]
    assert result.metrics["alignment_insertion_credit"] > 0
    assert result.metrics["object_penetration_m"] == 0
    assert not result.metrics["seated_once"]


def test_pen_cannot_receive_seat_credit_by_passing_the_closed_end(fixture):
    fixture.move_depth(fixture.nose_length / 2)
    result = fixture.move_depth(fixture.cavity_depth + 0.010)
    assert_no_current_capping(result)
    assert not result.metrics["entry_valid"]


def test_narrow_clearance_rejects_shoulder_overlap_above_half_the_clearance():
    design = replace(sample_design(0), radial_clearance=0.0008)
    fixture = MarkerCapFixture(design=design)
    expected_tolerance = min(design.wall_thickness / 4, design.radial_clearance / 2)
    assert expected_tolerance == pytest.approx(0.0004)
    fixture.insert()
    fixture.move_depth(fixture.nose_length + 0.00045)
    result = fixture.sample(fixture.seat_dwell_s + 0.01)
    assert result.metrics["penetration_tolerance_m"] == pytest.approx(expected_tolerance)
    assert result.metrics["shoulder_depth_m"] == pytest.approx(0.00045)
    assert expected_tolerance < result.metrics["object_penetration_m"] < 0.0005
    assert_no_current_capping(result)
    assert not result.metrics["entry_valid"]


def test_seating_requires_dwell_then_preserves_only_earned_capping_credit(fixture):
    first = fixture.insert()
    assert first.metrics["entry_valid"]
    assert first.metrics["alignment_insertion_credit"] <= 0.72 + 1e-6
    assert not first.metrics["seated_once"]
    seated = fixture.sample(fixture.seat_dwell_s + 2 * fixture.dt)
    assert seated.metrics["seated_once"]
    assert seated.metrics["currently_capped"]
    assert seated.metrics["alignment_insertion_credit"] == pytest.approx(0.8)
    assert not seated.scalar_success()
    lost = fixture.move_depth(-0.050)
    assert not lost.metrics["currently_capped"]
    assert lost.metrics["seated_once"]
    assert lost.metrics["alignment_insertion_credit"] == pytest.approx(0.8)
    assert lost.metrics["placement_credit"] == 0
    assert not lost.scalar_success()


def test_invalid_geometry_resets_unfinished_seating_dwell(fixture):
    fixture.insert()
    fixture.sample(fixture.seat_dwell_s / 2)
    fixture.move_depth(-0.005)
    fixture.insert()
    result = fixture.sample(fixture.seat_dwell_s / 2)
    assert not result.metrics["seated_once"]
    result = fixture.sample(fixture.seat_dwell_s)
    assert result.metrics["seated_once"]


@pytest.mark.parametrize("motion", ["common-translation", "common-rigid-rotation"])
def test_seating_uses_relative_motion_of_the_fitted_pair(fixture, motion):
    fixture.insert()
    marker = fixture.data.joint("marker_joint")
    cap = fixture.data.joint("cap_joint")
    if motion == "common-translation":
        marker.qvel[:3] = cap.qvel[:3] = [0.20, 0.0, 0.0]
    else:
        angular_world = np.array([0.0, 1.0, 0.0])
        origin_delta = marker.qpos[:3] - cap.qpos[:3]
        marker.qvel[:3] = np.cross(angular_world, origin_delta)
        for body_name, joint in [("marker_body", marker), ("marker_cap", cap)]:
            rotation = fixture.data.xmat[fixture.model.body(body_name).id].reshape(3, 3)
            joint.qvel[3:] = rotation.T @ angular_world
    result = fixture.sample(fixture.seat_dwell_s + 2 * fixture.dt)
    assert result.metrics["seated_once"]
    assert result.metrics["alignment_insertion_credit"] == pytest.approx(0.8)
    assert result.metrics["placement_credit"] == 0
    assert not result.scalar_success()


@pytest.mark.parametrize("motion", ["relative-translation", "relative-rotation"])
def test_relative_motion_resets_unfinished_seating_dwell(fixture, motion):
    fixture.insert()
    fixture.sample(fixture.seat_dwell_s / 2)
    marker = fixture.data.joint("marker_joint")
    marker.qvel[0 if motion == "relative-translation" else 3] = 0.02 if motion == "relative-translation" else 0.20
    moving = fixture.sample(fixture.seat_dwell_s)
    assert moving.metrics["seat_dwell_s"] == 0
    assert not moving.metrics["seated_once"]
    marker.qvel[:] = 0
    still = fixture.sample(fixture.seat_dwell_s / 2)
    assert not still.metrics["seated_once"]
    assert fixture.sample(fixture.seat_dwell_s).metrics["seated_once"]


@pytest.mark.parametrize("stage", ["seat", "placement"])
def test_post_step_dwell_uses_solved_stage_velocity_without_refreshing_contacts(fixture, monkeypatch, stage):
    if stage == "seat":
        fixture.insert()
    else:
        fixture.seat()
        fixture.table_pose()
    before = fixture.evaluator.evaluate_model_data(fixture.model, fixture.data)
    marker = fixture.model.body("marker_body").id
    fixture.data.xfrc_applied[marker, :3] = [8.0, 0.0, 0.0]
    mujoco.mj_step(fixture.model, fixture.data)
    assert fixture.data.ncon > 0
    velocity = np.empty(6)
    mujoco.mj_objectVelocity(fixture.model, fixture.data, mujoco.mjtObj.mjOBJ_XBODY, marker, velocity, 0)
    np.testing.assert_allclose(velocity, 0.0, atol=1e-12)
    assert np.linalg.norm(fixture.data.joint("marker_joint").qvel[:3]) > 0.025
    saved = solved_state_snapshot(fixture)

    def reject_forward(*args, **kwargs):
        raise AssertionError("The post-step observer must retain the solved-stage contact and velocity data.")

    monkeypatch.setattr(mujoco, "mj_forward", reject_forward)
    fixture.evaluator.after_physics_step(fixture.model, fixture.data)
    result = fixture.evaluator.evaluate_model_data(fixture.model, fixture.data)
    dwell = "seat_dwell_s" if stage == "seat" else "placement_dwell_s"
    assert result.metrics[dwell] == pytest.approx(before.metrics[dwell] + fixture.dt)
    if stage == "placement":
        assert result.metrics["table_support_n"] > 0.01
    for name, value in solved_state_snapshot(fixture).items():
        np.testing.assert_array_equal(value, saved[name], err_msg=name)


def test_post_step_deceleration_cannot_retroactively_count_a_moving_seat(fixture, monkeypatch):
    fixture.insert()
    fixture.pose(depth=fixture.nose_length - 0.0003)
    previous = fixture.sample()
    assert previous.metrics["seat_dwell_s"] > 0
    marker = fixture.model.body("marker_body").id
    fixture.model.opt.gravity[:] = 0
    fixture.data.joint("marker_joint").qvel[0] = 0.02
    fixture.data.xfrc_applied[marker, 0] = -fixture.model.body_mass[marker] * 0.02 / fixture.dt
    mujoco.mj_step(fixture.model, fixture.data)
    velocity = np.empty(6)
    mujoco.mj_objectVelocity(fixture.model, fixture.data, mujoco.mjtObj.mjOBJ_XBODY, marker, velocity, 0)
    assert velocity[3] == pytest.approx(0.02)
    assert np.linalg.norm(fixture.data.joint("marker_joint").qvel[:3]) < 0.01
    saved = solved_state_snapshot(fixture)

    def reject_forward(*args, **kwargs):
        raise AssertionError("Reading reward must not refresh the post-integration state.")

    monkeypatch.setattr(mujoco, "mj_forward", reject_forward)
    fixture.evaluator.after_physics_step(fixture.model, fixture.data)
    result = fixture.evaluator.evaluate_model_data(fixture.model, fixture.data)
    assert result.metrics["seat_dwell_s"] == 0
    assert not result.metrics["seated_once"]
    for name, value in solved_state_snapshot(fixture).items():
        np.testing.assert_array_equal(value, saved[name], err_msg=name)


def test_score_reads_cannot_advance_entry_or_seating(fixture):
    fixture.insert()
    first = fixture.evaluator.evaluate_model_data(fixture.model, fixture.data)
    for _ in range(100):
        again = fixture.evaluator.evaluate_model_data(fixture.model, fixture.data)
        np.testing.assert_array_equal(again.reward, first.reward)
        np.testing.assert_array_equal(again.success, first.success)
        assert again.metrics == first.metrics
    assert not first.metrics["seated_once"]


def test_reset_clears_all_earned_credit_and_insertion_history(fixture):
    fixture.earn_grasp()
    fixture.seat()
    fixture.table_pose()
    assert fixture.sample(fixture.placement_dwell_s + 2 * fixture.dt).scalar_reward() == pytest.approx(1.0)
    fixture.evaluator.reset()
    fixture.pose(depth=-0.005)
    mujoco.mj_forward(fixture.model, fixture.data)
    fixture.evaluator.after_reset(fixture.model, fixture.data)
    result = fixture.sample()
    assert not result.metrics["dual_grasp_latched"]
    assert not result.metrics["entry_valid"]
    assert not result.metrics["seated_once"]
    assert result.metrics["grasp_credit"] == 0
    assert result.metrics["placement_credit"] == 0
    assert result.metrics["alignment_insertion_credit"] < 0.2
    assert result.metrics["reward_events"] == {}
    assert result.metrics["reward_event_log"] == ()
    assert not result.metrics["task_terminated"]


def test_reset_in_assembled_pose_cannot_invent_an_insertion_event(fixture):
    fixture.pose(depth=fixture.nose_length)
    fixture.evaluator.reset()
    mujoco.mj_forward(fixture.model, fixture.data)
    fixture.evaluator.after_reset(fixture.model, fixture.data)
    result = fixture.sample(0.1)
    assert not result.metrics["entry_valid"]
    assert not result.metrics["seated_once"]
    assert result.metrics["alignment_insertion_credit"] == 0
    assert result.metrics["placement_credit"] == 0
    assert not result.scalar_success()


def test_single_pose_scoring_cannot_bypass_chronological_insertion(fixture):
    with pytest.raises(NotImplementedError):
        fixture.evaluator.evaluate_qpos_batch(fixture.data.qpos[None])


@pytest.mark.parametrize("angle", [np.pi / 2, np.pi, -np.pi / 3])
def test_alignment_and_entry_use_object_frames_under_common_rotation(angle):
    upright = MarkerCapFixture()
    rotated = MarkerCapFixture(common_angle=angle)
    for fraction in [0.0, 0.25, 0.5, 0.75]:
        expected = upright.move_depth(upright.nose_length * fraction)
        actual = rotated.move_depth(rotated.nose_length * fraction)
        assert actual.metrics["entry_valid"] == expected.metrics["entry_valid"]
        assert actual.metrics["alignment_insertion_credit"] == pytest.approx(
            expected.metrics["alignment_insertion_credit"], abs=1e-6
        )


def test_round_neck_does_not_require_arbitrary_axial_roll(fixture):
    expected = fixture.move_depth(fixture.nose_length / 2)
    fixture.pose(depth=fixture.nose_length / 2, roll=1.1)
    actual = fixture.sample()
    assert actual.metrics["entry_valid"]
    assert actual.metrics["alignment_insertion_credit"] == pytest.approx(
        expected.metrics["alignment_insertion_credit"], abs=1e-6
    )


@pytest.mark.parametrize("marker_arm, cap_arm", [("left", "right"), ("right", "left")])
def test_simultaneous_distinct_arm_grasp_earns_permanent_tenth(fixture, marker_arm, cap_arm):
    result = fixture.earn_grasp(marker_arm=marker_arm, cap_arm=cap_arm)
    assert result.metrics["dual_grasp_latched"]
    assert result.metrics["grasp_credit"] == pytest.approx(0.1)
    fixture.pose(depth=-0.050)
    result = fixture.sample(0.1)
    assert result.metrics["grasp_credit"] == pytest.approx(0.1)
    assert result.metrics["placement_credit"] == 0


@pytest.mark.parametrize("first_arm, second_arm", [("left", "left"), ("left", "right")])
def test_nonoverlapping_grasps_cannot_be_combined_into_simultaneous_credit(fixture, first_arm, second_arm):
    fixture.grip(first_arm, "marker")
    first = fixture.sample(0.1)
    assert first.metrics["grasp_credit"] == 0
    fixture.park_hands()
    fixture.sample()
    fixture.grip(second_arm, "cap")
    second = fixture.sample(0.1)
    assert second.metrics["grasp_credit"] == 0
    assert not second.metrics["dual_grasp_latched"]


def test_simultaneous_two_object_pinches_by_one_arm_do_not_earn_grasp_bonus(fixture):
    radii = [fixture.design.barrel_radius, fixture.model.geom("cap_blind_end").size[0]]
    spacing = sum(radii) + 0.001
    grasp_points = [
        ("marker_joint", -(fixture.design.marker_length - fixture.design.insertion_depth) / 2),
        ("cap_joint", fixture.design.cavity_depth + fixture.design.wall_thickness / 2),
    ]
    for index, (name, z) in enumerate(grasp_points):
        fixture.data.joint(name).qpos[:] = [
            (index - 0.5) * spacing,
            0,
            fixture.mouth[2] - z,
            1,
            0,
            0,
            0,
        ]
    hand = int(fixture.model.body("left_arm").mocapid[0])
    fixture.data.mocap_pos[hand] = [0, 0, fixture.mouth[2]]
    fixture.data.mocap_quat[hand] = [1, 0, 0, 0]
    for finger in ("left", "right"):
        name = f"left_{finger}_finger"
        close = 0.03 - 0.004 - min(radii) + 0.0005
        fixture.data.joint(name).qpos[:] = close
        fixture.data.ctrl[fixture.model.actuator(name).id] = close
    result = fixture.sample(0.1)
    assert solved_finger_contacts(fixture) == {
        (target, "left", finger) for target in ("marker", "cap") for finger in ("left", "right")
    }
    assert result.metrics["grasp_credit"] == 0
    assert not result.metrics["dual_grasp_latched"]


def test_two_fingers_pushing_same_face_are_not_a_pinch(fixture):
    for finger, z in [("left", -0.0121), ("right", 0.0121)]:
        body = fixture.model.body(f"left_link_{finger}_finger").id
        fixture.model.body_pos[body] = [0.0, -0.03, z]
        fixture.model.jnt_axis[fixture.model.joint(f"left_{finger}_finger").id] = [0.0, 1.0, 0.0]
    fixture.grip("left", "marker")
    fixture.grip("right", "cap")
    result = fixture.sample(0.1)
    assert solved_finger_contacts(fixture) == {
        (target, arm, finger) for target, arm in [("marker", "left"), ("cap", "right")] for finger in ("left", "right")
    }
    assert result.metrics["grasp_credit"] == 0
    assert not result.metrics["dual_grasp_latched"]


def test_confirmed_seat_plus_real_grasp_is_point_nine_and_survives_cap_loss(fixture):
    fixture.earn_grasp()
    result = fixture.seat()
    assert result.scalar_reward() == pytest.approx(0.9)
    assert result.metrics["placement_credit"] == 0
    assert not result.scalar_success()
    fixture.move_depth(-0.050)
    fixture.table_pose(capped=False)
    result = fixture.sample(fixture.placement_dwell_s + 0.05)
    assert result.scalar_reward() == pytest.approx(0.9)
    assert result.metrics["seated_once"]
    assert not result.metrics["currently_capped"]
    assert result.metrics["placement_credit"] == 0
    assert not result.scalar_success()


def test_stable_released_physically_capped_table_placement_completes_all_credit(fixture):
    fixture.earn_grasp()
    fixture.seat()
    fixture.table_pose()
    first = fixture.sample()
    assert first.metrics["currently_capped"]
    assert first.metrics["placement_credit"] == 0
    assert not first.scalar_success()
    result = fixture.sample(fixture.placement_dwell_s + 2 * fixture.dt)
    assert result.scalar_reward() == pytest.approx(1.0)
    assert result.metrics["placement_credit"] == pytest.approx(0.1)
    assert result.scalar_success()
    assert result.metrics["task_terminated"]


def test_physical_completion_does_not_require_unearned_grasp_bonus(fixture):
    fixture.seat()
    fixture.table_pose()
    result = fixture.sample(fixture.placement_dwell_s + 2 * fixture.dt)
    assert result.metrics["grasp_credit"] == 0
    assert result.scalar_reward() == pytest.approx(0.9)
    assert result.scalar_success()


@pytest.mark.parametrize("invalid", ["hovering", "marker-held", "cap-held", "moving"])
def test_placement_requires_present_support_release_and_low_speed(fixture, invalid):
    fixture.seat()
    fixture.table_pose(hover=0.02 if invalid == "hovering" else 0.0)
    if invalid in ("marker-held", "cap-held"):
        fixture.grip("left", invalid.removesuffix("-held"))
    elif invalid == "moving":
        fixture.data.joint("marker_joint").qvel[0] = 0.2
        fixture.data.joint("cap_joint").qvel[0] = 0.2
    result = fixture.sample(fixture.placement_dwell_s + 0.05)
    assert result.metrics["placement_credit"] == 0
    assert not result.scalar_success()


def test_losing_cap_resets_unfinished_placement_dwell(fixture):
    fixture.seat()
    fixture.table_pose()
    fixture.sample(fixture.placement_dwell_s / 2)
    fixture.pose(depth=-0.030)
    fixture.sample()
    fixture.move_depth(fixture.nose_length)
    result = fixture.sample()
    assert result.metrics["placement_credit"] == 0
    assert not result.scalar_success()


def test_completed_placement_and_earned_score_survive_later_physics_drain(fixture):
    fixture.earn_grasp()
    fixture.seat()
    fixture.table_pose()
    completed = fixture.sample(fixture.placement_dwell_s + 2 * fixture.dt)
    assert completed.scalar_success()
    fixture.move_depth(-0.030)
    lost = fixture.sample(0.1)
    assert not lost.metrics["currently_capped"]
    assert lost.metrics["placement_credit"] == pytest.approx(0.1)
    assert lost.scalar_reward() == pytest.approx(1.0)
    assert lost.scalar_success()
    assert lost.metrics["task_terminated"]
    assert lost.metrics["reward_events"] == completed.metrics["reward_events"]


@pytest.mark.parametrize("seed", [1, 7, 42])
def test_randomized_compatible_dimensions_preserve_earned_stage_contract(seed):
    fixture = MarkerCapFixture(seed=seed)
    fixture.earn_grasp()
    seated = fixture.seat()
    assert seated.scalar_reward() == pytest.approx(0.9)
    fixture.table_pose()
    completed = fixture.sample(fixture.placement_dwell_s + 2 * fixture.dt)
    assert completed.scalar_reward() == pytest.approx(1.0)
    assert completed.scalar_success()


def test_default_seating_and_placement_dwell_are_three_tenths_of_a_second():
    fixture = MarkerCapFixture(seat_dwell_s=0.3, placement_dwell_s=0.3)
    evaluator = MarkerCapEvaluator(model=fixture.model, spec=SimpleNamespace(name="rl_cap_marker"))
    assert evaluator.seat_dwell_s == evaluator.placement_dwell_s == pytest.approx(0.3)
    fixture.evaluator = evaluator
    evaluator.after_reset(fixture.model, fixture.data)
    fixture.insert()
    assert not fixture.sample(0.25).metrics["seated_once"]
    assert fixture.sample(0.05).metrics["seated_once"]
    fixture.table_pose()
    assert not fixture.sample(0.25).scalar_success()
    assert fixture.sample(0.06).scalar_success()


@pytest.mark.parametrize(
    ("stage", "event_names"),
    [
        ("reset", []),
        ("grasp", ["distinct_arm_grasp"]),
        ("placed", ["distinct_arm_grasp", "confirmed_seat", "capped_table_placement"]),
    ],
)
def test_reward_diagnostics_preserve_version_and_all_events_after_info_conversion(stage, event_names):
    fixture = MarkerCapFixture()
    result = fixture.sample()
    if stage != "reset":
        result = fixture.earn_grasp()
    if stage == "placed":
        fixture.seat()
        fixture.table_pose()
        result = fixture.sample(fixture.placement_dwell_s + 2 * fixture.dt)
    raw = result.metrics
    assert raw["reward_version"] == "marker-cap-broad-approach-max-v3"
    assert raw["reward_events_version"] == 2
    assert raw["reward_event_log_version"] == 1
    assert isinstance(raw["reward_events"], dict)
    assert isinstance(raw["reward_event_log"], tuple)
    assert [event["event"] for event in raw["reward_event_log"]] == event_names
    assert list(raw["reward_events"]) == event_names
    assert raw["reward_events"] == {event["event"]: event["time_s"] for event in raw["reward_event_log"]}
    times = list(raw["reward_events"].values())
    assert all(type(value) is float and np.isfinite(value) and value > 0 for value in times)
    assert all(first < second for first, second in zip(times, times[1:]))
    for squeeze in (False, True):
        info = result.to_info(squeeze=squeeze)
        assert info["reward_version"] == raw["reward_version"]
        assert info["reward_events"] == raw["reward_events"]
        assert isinstance(info["reward_event_log"], list)
        assert info["reward_event_log"] == list(raw["reward_event_log"])
        encoded = json.loads(json.dumps(info))
        assert encoded["reward_events"] == raw["reward_events"]
        assert encoded["reward_event_log"] == list(raw["reward_event_log"])

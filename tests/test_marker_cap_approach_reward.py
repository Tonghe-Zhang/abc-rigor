"""Broad marker approach guidance keeps insertion geometry and stage budgets."""

import numpy as np
import pytest

from .test_marker_cap_reward import MarkerCapFixture, assert_no_current_capping


def test_coaxial_approach_increases_to_the_unchanged_ceiling():
    fixture = MarkerCapFixture()
    credits = []
    for depth in (-0.060, -0.030, -0.015, -0.005, -0.001, 0.0):
        fixture.pose(depth=depth)
        result = fixture.sample()
        credit = result.metrics["current_alignment_insertion_credit"]
        assert credit == pytest.approx(0.156 * np.exp(depth / 0.030))
        assert result.metrics["approach_eligible"]
        assert not result.metrics["insertion_eligible"]
        assert not result.metrics["entry_valid"]
        assert not result.metrics["seated_once"]
        assert result.metrics["placement_credit"] == 0
        assert 0 < credit <= np.nextafter(0.156, np.inf)
        credits.append(credit)
    assert all(first < second for first, second in zip(credits, credits[1:]))
    assert credits[1] == pytest.approx(0.057389192822745)


@pytest.mark.parametrize("angle_degrees", [0, 15, 30, 45, 75, 90, 180])
def test_approach_uses_broader_angle_without_admitting_reversed_poses(angle_degrees):
    fixture = MarkerCapFixture(initial_pose={"depth": -0.030, "angle": np.deg2rad(angle_degrees)})
    result = fixture.sample()
    if angle_degrees >= 90:
        assert not result.metrics["approach_eligible"]
        assert_no_current_capping(result)
        assert result.scalar_reward() == 0
    else:
        assert result.metrics["approach_eligible"]
        assert result.metrics["current_alignment_insertion_credit"] == pytest.approx(
            0.156 * np.exp(-1) * np.exp(-((angle_degrees / 45) ** 2))
        )
    assert not result.metrics["insertion_eligible"]
    assert not result.metrics["entry_valid"]


@pytest.mark.parametrize("depth", [-0.060, -0.030, -0.005, -0.001, 0.0])
def test_radial_funnel_keeps_five_mm_taper_and_physical_mouth_clearance(depth):
    fixture = MarkerCapFixture()
    clearance = fixture.design.bore_radius - fixture.design.nose_radius
    width = clearance + 0.020 * (1 - np.exp(depth / 0.005))
    credits = []
    for fraction in (0.0, 0.5, 1.0):
        fixture.pose(depth=depth, lateral=fraction * width)
        result = fixture.sample()
        credit = result.metrics["current_alignment_insertion_credit"]
        assert result.metrics["approach_eligible"]
        assert credit == pytest.approx(0.156 * np.exp(depth / 0.030) * np.exp(-(fraction**2)))
        assert not result.metrics["entry_valid"]
        assert not result.metrics["insertion_eligible"]
        credits.append(credit)
    assert credits[0] > credits[1] > credits[2]
    if depth == 0:
        assert width == clearance


@pytest.mark.parametrize("angle_degrees", [0, 5, 12])
def test_legal_insertion_retains_thirty_degree_scoring(angle_degrees):
    fixture = MarkerCapFixture()
    result = fixture.move_depth(0.0001, angle=np.deg2rad(angle_degrees))
    metrics = result.metrics
    assert metrics["entry_valid"]
    assert metrics["insertion_eligible"]
    assert not metrics["approach_eligible"]
    clearance = fixture.design.bore_radius - fixture.design.nose_radius
    centering = np.exp(-((metrics["neck_radial_error_m"] / clearance) ** 2))
    angle = np.arccos(np.clip(metrics["axis_cosine"], -1, 1))
    expected = 0.8 * (
        0.195 + metrics["insertion_fraction"] * (0.455 * np.exp(-((angle / np.deg2rad(30)) ** 2)) * centering + 0.25)
    )
    assert metrics["current_alignment_insertion_credit"] == pytest.approx(expected)
    assert 0.156 < expected < 0.72
    assert not metrics["seated_once"]


def test_broader_angular_guidance_does_not_relax_directed_entry():
    fixture = MarkerCapFixture(initial_pose={"depth": -0.030, "angle": np.deg2rad(45)})
    outside = fixture.sample()
    assert outside.metrics["current_alignment_insertion_credit"] > 0
    fixture.move_depth(-0.00001, angle=np.deg2rad(21))
    before = fixture.evaluator.evaluate_model_data(fixture.model, fixture.data)
    fixture.pose(depth=0.00001)
    crossed = fixture.sample(0.1)
    assert_no_current_capping(crossed)
    assert not crossed.metrics["entry_valid"]
    assert crossed.metrics["alignment_insertion_credit"] == before.metrics["alignment_insertion_credit"]


def test_retention_uses_one_joint_candidate_without_combining_separate_best_axes():
    poses = (
        {"depth": -0.030, "lateral": 0.0, "angle": 0.0},
        {"depth": -0.001, "lateral": 0.004, "angle": np.deg2rad(45)},
        {"depth": -0.015, "lateral": 0.008, "angle": np.deg2rad(15)},
    )
    fixture = MarkerCapFixture(initial_pose=poses[0])
    candidates = []
    for pose in poses * 2:
        fixture.pose(**pose)
        result = fixture.sample()
        candidates.append(result.metrics["current_alignment_insertion_credit"])
        assert result.metrics["alignment_insertion_credit"] == max(candidates)
        assert not result.metrics["entry_valid"]
        assert not result.metrics["seated_once"]
        assert result.metrics["placement_credit"] == 0
    independent_axis_maximum = 0.156 * np.exp(-0.001 / 0.030)
    assert max(candidates) < independent_axis_maximum

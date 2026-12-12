"""Controlled pose/contact histories for thread-clearance reward accounting."""

import mujoco
import numpy as np
import pytest

from .test_cap_tongs_reward_contract import CapHistory, plugins  # noqa: F401


def test_monotone_unscrewing_crosses_intermittent_contact_gaps(plugins, monkeypatch):
    cap, _ = plugins
    h = CapHistory(cap, monkeypatch)
    for angle, contacting in [(0, True), (20, True), (40, False), (60, True), (80, False), (100, True)]:
        h.rotate(0, angle)
        h.step(h.grasp() if contacting else h.grasp()[1:])
    assert h.ev.progress_of(0) == 1
    assert np.rad2deg(h.ev.max_twist[0]) == pytest.approx(100)
    assert not h.ev.free[0]


def test_clearance_does_not_anchor_a_never_contacted_lid(plugins, monkeypatch):
    cap, _ = plugins
    h = CapHistory(cap, monkeypatch)
    for angle in range(0, 721, 20):
        h.rotate(0, angle)
        h.step(h.grasp()[1:])
    assert h.ev.progress_of(0) == 0
    assert not h.ev.engaged[0]


def test_gap_rotation_is_pending_until_contact_resumes(plugins, monkeypatch):
    cap, _ = plugins
    h = CapHistory(cap, monkeypatch)
    h.step(h.grasp())
    h.rotate(0, 40)
    h.step(h.grasp()[1:])
    assert h.ev.progress_of(0) == 0
    pending = h.ev.evaluate().metrics["per_target"][0]
    assert pending["twist_pending_gap_deg"] == pytest.approx(40)
    assert pending["twist_gap_resumes"] == 0
    h.rotate(0, 46)
    h.step(h.grasp())
    assert h.ev.progress_of(0) == pytest.approx(0.5)
    resumed = h.ev.evaluate().metrics["per_target"][0]
    assert resumed["twist_pending_gap_deg"] == 0
    assert resumed["twist_gap_resumes"] == 1


def test_cap_wall_contact_cannot_start_or_resume_thread_credit(plugins, monkeypatch):
    cap, _ = plugins
    h = CapHistory(cap, monkeypatch)
    wall_grasp = [("jar0", "lid0"), *h.grasp()[1:]]
    for angle in (0, 20, 40):
        h.rotate(0, angle)
        h.step(wall_grasp)
    assert h.ev.progress_of(0) == 0
    assert not h.ev.engaged[0]
    h.step(h.grasp())
    h.rotate(0, 60)
    h.step(h.grasp()[1:])
    h.rotate(0, 80)
    h.step(wall_grasp)
    assert h.ev.progress_of(0) == 0
    assert h.ev.evaluate().metrics["per_target"][0]["twist_gap_resumes"] == 0
    for angle in (100, 120, 140):
        h.rotate(0, angle)
        h.step(wall_grasp)
    assert not h.ev.engaged[0]
    h.step(h.grasp())
    assert h.ev.progress_of(0) == 0


@pytest.mark.parametrize("contact", [("ridge0", "lid0"), ("jar0", "lug0"), ("lug0", "ridge0")])
def test_thread_credit_requires_both_thread_geoms_in_either_order(plugins, monkeypatch, contact):
    cap, _ = plugins
    h = CapHistory(cap, monkeypatch)
    h.step([contact])
    h.rotate(0, 46)
    h.step([contact])
    assert h.ev.progress_of(0) == (pytest.approx(0.5) if contact == ("lug0", "ridge0") else 0)


@pytest.mark.parametrize("lateral_offset", [0, 0.004])
def test_hover_spin_at_thread_height_is_not_credited(plugins, monkeypatch, lateral_offset):
    cap, _ = plugins
    h = CapHistory(cap, monkeypatch)
    h.step(h.grasp())
    lid = h.ev.cs[0]["lid_bid"]
    h.data.xpos[lid, 0] += lateral_offset
    for angle in range(20, 721, 20):
        h.rotate(0, angle)
        h.step(h.grasp()[1:])
    assert not h.ev.free[0]
    assert not h.ev.engaged[0]
    assert h.ev.progress_of(0) == 0
    diagnostics = h.ev.evaluate().metrics["per_target"][0]
    assert diagnostics["twist_gap_discards"]["timeout"] == 1
    assert diagnostics["twist_last_gap_discard"] == "timeout"
    h.data.xpos[lid, 0] -= lateral_offset
    h.step(h.grasp())
    assert h.ev.progress_of(0) == 0
    h.rotate(0, 766)
    h.step(h.grasp())
    assert h.ev.progress_of(0) == pytest.approx(0.5)


def test_gap_reaching_detachment_confirmation_time_discards_pending_twist(plugins, monkeypatch):
    cap, _ = plugins
    h = CapHistory(cap, monkeypatch)
    h.step(h.grasp())
    for angle in (20, 40, 60, 80, 100):
        h.rotate(0, angle)
        h.step(h.grasp()[1:])
    assert h.ev.nclear[0] * h.ev.dt == pytest.approx(cap.DT_FREE)
    h.step(h.grasp())
    assert h.ev.progress_of(0) == 0


def test_signed_rotation_cannot_accumulate_by_tightening_in_clearance(plugins, monkeypatch):
    cap, _ = plugins
    h = CapHistory(cap, monkeypatch)
    h.step(h.grasp())
    for _ in range(6):
        h.rotate(0, 46)
        h.step(h.grasp())
        h.rotate(0, 0)
        h.step(h.grasp()[1:])
    assert np.rad2deg(h.ev.max_twist[0]) == pytest.approx(46)
    assert h.ev.progress_of(0) == pytest.approx(0.5)


@pytest.mark.parametrize("axis,offset", [(2, 0.0045), (2, -0.0045), (0, 0.006)])
def test_short_off_thread_excursion_cannot_bank_rotation(plugins, monkeypatch, axis, offset):
    cap, _ = plugins
    h = CapHistory(cap, monkeypatch)
    lid = h.ev.cs[0]["lid_bid"]
    h.step(h.grasp())
    h.rotate(0, 46)
    h.step(h.grasp())
    for _ in range(4):
        h.data.xpos[lid, axis] += offset
        h.rotate(0, 0)
        h.step(h.grasp()[1:])
        h.data.xpos[lid, axis] -= offset
        h.step(h.grasp())
        h.rotate(0, 46)
        h.step(h.grasp())
    assert not h.ev.free[0]
    assert np.rad2deg(h.ev.max_twist[0]) == pytest.approx(46)


def test_off_thread_lid_inside_old_five_mm_distance_cannot_farm(plugins, monkeypatch):
    cap, _ = plugins
    h = CapHistory(cap, monkeypatch)
    h.step(h.grasp())
    lid = h.ev.cs[0]["lid_bid"]
    h.data.xpos[lid, 2] += 0.0045
    for angle in range(20, 721, 20):
        h.rotate(0, angle)
        h.step(h.grasp()[1:])
    assert not h.ev.free[0]
    assert h.ev.progress_of(0) == 0


def test_common_rotation_and_angle_wrap_are_accounted_relatively(plugins, monkeypatch):
    cap, _ = plugins
    h = CapHistory(cap, monkeypatch)
    h.rotate(0, 170, 170)
    h.step(h.grasp())
    h.rotate(0, 350, 350)
    h.step(h.grasp()[1:])
    assert h.ev.progress_of(0) == 0
    for angle in (370, 390, 410, 430, 450):
        h.rotate(0, angle, 350)
        h.step(h.grasp())
    assert np.rad2deg(h.ev.max_twist[0]) == pytest.approx(100)


def test_tilt_leaves_engagement_and_reentry_needs_contact(plugins, monkeypatch):
    cap, _ = plugins
    h = CapHistory(cap, monkeypatch)
    h.step(h.grasp())
    lid = h.ev.cs[0]["lid_bid"]
    h.data.xmat[lid] = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]).ravel()
    h.step(h.grasp()[1:])
    h.rotate(0, 80)
    h.step(h.grasp()[1:])
    assert h.ev.progress_of(0) == 0
    assert not h.ev.engaged[0]
    h.step(h.grasp())
    h.rotate(0, 126)
    h.step(h.grasp())
    assert h.ev.progress_of(0) == pytest.approx(0.5)


def test_verified_removal_completes_opening_without_inventing_twist(plugins, monkeypatch):
    cap, _ = plugins
    h = CapHistory(cap, monkeypatch)
    h.step(h.grasp())
    h.lift_lid(0)
    h.step(h.grasp()[1:], steps=5)
    assert h.ev.free[0]
    assert h.ev.target_components(0)["detach"] == 0.1
    assert h.ev.target_components(0)["twist"] == 0.5
    assert h.ev.opening_progress_of(0) == 1
    for angle in range(0, 721, 20):
        h.rotate(0, angle)
        h.step(h.grasp())
    assert h.ev.progress_of(0) == 0


def test_missing_thread_geometry_is_an_explicit_contract_error(plugins, monkeypatch):
    cap, _ = plugins
    h = CapHistory(cap, monkeypatch)
    h.model.geom_priority[:] = 0
    with pytest.raises(ValueError, match="missing collision thread boxes"):
        cap.CapEvaluator(h.model, h.ev.cs, [0], 0.03)


def test_cached_axial_interval_matches_explicit_corners_for_tilted_poses(plugins, monkeypatch):
    cap, _ = plugins
    h = CapHistory(cap, monkeypatch)
    c = h.ev.cs[0]
    jar = cap.CapEvaluator._thread_bounds(h.model, c["bid"])
    lid = cap.CapEvaluator._thread_bounds(h.model, c["lid_bid"])
    rng = np.random.default_rng(2917)
    for _ in range(1000):
        quaternion = rng.normal(size=4)
        quaternion /= np.linalg.norm(quaternion)
        relative = np.empty(9)
        mujoco.mju_quat2Mat(relative, quaternion)
        relative = relative.reshape(3, 3)
        h.data.xmat[c["bid"]] = np.eye(3).ravel()
        h.data.xmat[c["lid_bid"]] = relative.ravel()
        p = rng.normal(scale=0.03, size=3)
        lid_z = (lid @ relative.T + p)[:, 2]
        expected = min(jar[:, 2].max(), lid_z.max()) > max(jar[:, 2].min(), lid_z.min())
        assert h.ev._threads_overlap(h.data, 0, p) == expected
        for boundary in (jar[:, 2].min() - lid_z.max(), jar[:, 2].max() - lid_z.min()):
            for epsilon in (-1e-10, 1e-10):
                shifted = p + np.array([0, 0, boundary + epsilon])
                explicit = (lid @ relative.T + shifted)[:, 2]
                expected = min(jar[:, 2].max(), explicit.max()) > max(jar[:, 2].min(), explicit.min())
                assert h.ev._threads_overlap(h.data, 0, shifted) == expected
    # Binary-exact bounds test zero overlap without decimal-rounding ambiguity.
    h.ev.thread_bounds[0] = (0.0, 1.0, np.zeros(3), np.full(3, 0.5))
    h.data.xmat[c["lid_bid"]] = np.eye(3).ravel()
    for z in (-0.5, 1.5):
        assert not h.ev._threads_overlap(h.data, 0, np.array([0, 0, z]))

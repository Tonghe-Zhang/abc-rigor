"""Opening milestones require a witnessed geometric removal of a threaded cap."""

import mujoco
import numpy as np
import pytest

from .test_cap_tongs_reward_contract import CapHistory, plugins  # noqa: F401


def rotation_y(degrees):
    angle = np.deg2rad(degrees)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


@pytest.mark.parametrize(
    "translation,tilt",
    [([0, 0, 0.006], 0), ([0.08, 0, 0], 0), ([0, 0, -0.03], 0), ([0, 0, -0.10], 180)],
    ids=["partial-lift-over-five-mm", "sideways-at-neck-height", "downward", "closed-end-backward"],
)
def test_displacement_without_open_rim_clearance_does_not_complete_opening(
    plugins, monkeypatch, translation, tilt
):
    cap, _ = plugins
    h = CapHistory(cap, monkeypatch)
    h.step(h.grasp())
    lid = h.ev.cs[0]["lid_bid"]
    h.data.xpos[lid] += np.array(translation)
    h.data.xmat[lid] = rotation_y(tilt).ravel()
    h.step(h.grasp()[1:], steps=20)
    assert not h.ev.free[0]
    assert not h.ev.removal_witness[0]
    assert h.ev.opening_progress_of(0) == 0
    assert h.ev.target_components(0)["detach"] == 0


def test_never_threaded_lid_cannot_receive_removal_credit(plugins, monkeypatch):
    cap, _ = plugins
    h = CapHistory(cap, monkeypatch)
    h.lift_lid(0)
    h.step(h.grasp()[1:], steps=20)
    assert h.ev.neck_clearance[0] > 0
    assert not h.ev.was_threaded[0]
    assert not h.ev.free[0]


def test_container_contact_blocks_removal_confirmation(plugins, monkeypatch):
    cap, _ = plugins
    h = CapHistory(cap, monkeypatch)
    h.step(h.grasp())
    h.lift_lid(0)
    h.step([("jar0", "lid0")], steps=20)
    assert h.ev.neck_clearance[0] > 0
    assert not h.ev.removal_witness[0]
    assert not h.ev.free[0]


def test_valid_tilted_removal_earns_opening_without_full_calibrated_twist(plugins, monkeypatch):
    cap, _ = plugins
    h = CapHistory(cap, monkeypatch)
    h.step(h.grasp())
    h.rotate(0, 10)
    h.step(h.grasp())
    lid = h.ev.cs[0]["lid_bid"]
    h.data.xpos[lid, 2] += 0.04
    h.data.xmat[lid] = rotation_y(20).ravel()
    h.step(h.grasp()[1:], steps=5)
    assert h.ev.free[0]
    assert h.ev.progress_of(0) < 1
    assert h.ev.opening_progress_of(0) == 1
    assert h.ev.target_components(0)["twist"] == 0.5
    assert h.ev.target_components(0)["bottle_release"] == 0
    assert not h.ev.ever_success


def test_witnessed_removal_survives_rotation_during_contact_free_dwell(plugins, monkeypatch):
    cap, _ = plugins
    h = CapHistory(cap, monkeypatch)
    h.step(h.grasp())
    h.lift_lid(0)
    h.step(h.grasp()[1:])
    assert h.ev.removal_witness[0]
    assert not h.ev.free[0]
    h.data.xmat[h.ev.cs[0]["lid_bid"]] = rotation_y(180).ravel()
    h.step(h.grasp()[1:], steps=4)
    assert h.ev.free[0]
    assert h.ev.opening_progress_of(0) == 1
    assert h.ev.progress_of(0) == 0


def test_contact_before_confirmation_cancels_removal_witness(plugins, monkeypatch):
    cap, _ = plugins
    h = CapHistory(cap, monkeypatch)
    h.step(h.grasp())
    h.lift_lid(0)
    h.step(h.grasp()[1:])
    assert h.ev.removal_witness[0]
    h.step([("jar0", "lid0")])
    assert not h.ev.removal_witness[0]
    h.data.xmat[h.ev.cs[0]["lid_bid"]] = rotation_y(180).ravel()
    h.step(h.grasp()[1:], steps=10)
    assert not h.ev.free[0]


def test_completed_opening_still_requires_separate_bottle_and_lid_release(plugins, monkeypatch):
    cap, _ = plugins
    h = CapHistory(cap, monkeypatch)
    h.step(h.grasp())
    h.lift_lid(0)
    h.step(h.grasp()[1:], steps=5)
    assert h.ev.target_score(0) == pytest.approx(0.7)
    assert not h.ev.ever_success
    h.step([("table", "lid0"), ("jar0", "right_left")], steps=10)
    assert h.ev.target_score(0) == pytest.approx(0.8)
    assert not h.ev.ever_success
    h.step([("table", "jar0")], steps=10)
    assert h.ev.target_score(0) == pytest.approx(1)
    assert h.ev.ever_success
    assert h.ev.max_twist[0] == 0


def test_opening_and_twist_metrics_remain_separate_across_targets(plugins, monkeypatch):
    cap, _ = plugins
    h = CapHistory(cap, monkeypatch, n=2)
    h.step(h.grasp())
    h.lift_lid(0)
    h.step(h.grasp()[1:], steps=5)
    result = h.ev.evaluate()
    assert result.metrics["twist_progress"] == 0
    assert result.metrics["opening_progress"] == 0.5
    assert result.metrics["per_target"][0]["opening_progress"] == 1
    assert result.metrics["per_target"][1]["opening_progress"] == 0
    assert result.metrics["reward_components"]["twist"] == 0.25


def test_missing_skirt_geometry_is_an_explicit_contract_error(plugins, monkeypatch):
    cap, _ = plugins
    h = CapHistory(cap, monkeypatch)
    for geom in range(h.model.ngeom):
        if "_skirt" in h.model.geom(geom).name:
            h.model.geom_contype[geom] = 0
            h.model.geom_conaffinity[geom] = 0
    with pytest.raises(ValueError, match="missing neck/skirt removal geometry"):
        cap.CapEvaluator(h.model, h.ev.cs, [0], 0.03)


def test_removal_uses_container_axis_in_a_rotated_world_frame(plugins, monkeypatch):
    cap, _ = plugins
    h = CapHistory(cap, monkeypatch)
    h.step(h.grasp())
    c = h.ev.cs[0]
    rotation = rotation_y(90)
    jar_position = h.data.xpos[c["bid"]].copy()
    relative_position = h.data.xpos[c["lid_bid"]] - jar_position
    h.data.xmat[c["bid"]] = rotation.ravel()
    h.data.xmat[c["lid_bid"]] = rotation.ravel()
    h.data.xpos[c["lid_bid"]] = jar_position + rotation @ (relative_position + [0, 0, 0.03])
    h.step(h.grasp()[1:], steps=5)
    assert h.ev.neck_clearance[0] > 0
    assert h.ev.free[0]


def test_cached_neck_projection_matches_explicit_corners(plugins, monkeypatch):
    cap, _ = plugins
    h = CapHistory(cap, monkeypatch)
    c = h.ev.cs[0]
    center, half, rim_z = h.ev.removal_geometry[0]
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    corners = center + signs * half
    rng = np.random.default_rng(7219)
    for _ in range(1000):
        quaternion = rng.normal(size=4)
        quaternion /= np.linalg.norm(quaternion)
        relative = np.empty(9)
        mujoco.mju_quat2Mat(relative, quaternion)
        relative = relative.reshape(3, 3)
        h.data.xmat[c["bid"]] = np.eye(3).ravel()
        h.data.xmat[c["lid_bid"]] = relative.ravel()
        p = rng.normal(scale=0.05, size=3)
        explicit = rim_z - ((corners - p) @ relative)[:, 2].max()
        assert h.ev._neck_clearance(h.data, 0, p) == pytest.approx(explicit, abs=1e-14)

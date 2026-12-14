"""Post-revision release and retained home milestones in native contact fixtures."""

import mujoco
import numpy as np
import pytest

from tests.test_interrupted_clutter_bin_endpoint import ClutterFixture
from tests.test_interrupted_clutter_terminal import return_first


def release_at(fixture, position):
    fixture.move(1, position)
    fixture.arm("left", [2, 0, 2])
    return fixture.sample()


def test_initial_outside_location_and_unhandled_motion_earn_no_release_credit():
    fixture = ClutterFixture()
    assert fixture.sample().scalar_reward() == 0.0
    assert release_at(fixture, [0, 0.42, 0.30]).scalar_reward() == 0.0
    assert fixture.evaluator._outside_release_at is None


@pytest.mark.parametrize("begin_revision", [False, True])
def test_pre_revision_release_is_not_retroactively_rewarded(begin_revision):
    fixture = ClutterFixture()
    fixture.switch(begin=False)
    assert release_at(fixture, [0, 0.42, 0.30]).scalar_reward() == pytest.approx(0.1)
    if begin_revision:
        assert fixture.begin_revision()
    assert fixture.sample(0.1).scalar_reward() == pytest.approx(0.1)
    assert fixture.evaluator._outside_release_at is None


@pytest.mark.parametrize("position", [[0, 0.42, 0.30], [1.5, 0, -0.4805]])
def test_outside_release_needs_no_table_support_settling_or_floor_safety(position):
    fixture = ClutterFixture()
    fixture.switch()
    result = release_at(fixture, position)
    assert result.scalar_reward() == pytest.approx(0.5)
    assert result.metrics["outside_release_credit"] == 0.4
    assert result.metrics["return_credit"] == 0.0
    assert not result.metrics["task_terminated"]
    assert not result.scalar_success()
    assert not fixture.evaluator._physical_state(fixture.data)[1][0]
    if position[2] < 0:
        floor = fixture.model.geom("floor_collision").id
        assert any(
            floor in (contact.geom1, contact.geom2)
            and bool({int(contact.geom1), int(contact.geom2)} & fixture.evaluator._geoms[0])
            for contact in fixture.data.contact[: fixture.data.ncon]
        )


def test_fast_airborne_release_is_rewarded_at_first_contact_free_tick():
    fixture = ClutterFixture()
    fixture.switch()
    fixture.move(1, [0, 0.42, 0.30])
    fixture.arm("left", [2, 0, 2])
    dof = int(fixture.model.jnt_dofadr[fixture.evaluator._joints[0]])
    fixture.data.qvel[dof : dof + 6] = [1.0, -0.5, -2.0, 3.0, 0, 0]
    fixture.data.time += fixture.model.opt.timestep
    mujoco.mj_forward(fixture.model, fixture.data)
    fixture.evaluator.after_physics_step(fixture.model, fixture.data)
    result = fixture.evaluator.evaluate_model_data(fixture.model, fixture.data)
    assert result.scalar_reward() == pytest.approx(0.5)
    assert result.metrics["reward_events"]["outside_release_at_s"] == fixture.data.time
    assert result.metrics["return_credit"] == 0.0


def test_continuously_held_lowered_object_needs_no_new_lift_after_revised_action():
    fixture = ClutterFixture()
    fixture.switch(begin=False)
    fixture.move(1, [0, 0.42, 0.06])
    fixture.arm("left", [0, 0.42, 0.06])
    fixture.sample()
    grasp, valid_table = fixture.evaluator._physical_state(fixture.data)
    assert not grasp[0]
    assert not valid_table[0]
    assert fixture.evaluator._robot_contact[0]
    assert fixture.evaluator._first_grasp_contact_retained
    assert fixture.begin_revision()
    result = return_first(fixture)
    assert result.scalar_reward() == pytest.approx(0.7)
    assert result.metrics["outside_release_credit"] == 0.4
    assert result.metrics["return_credit"] == 0.2


def test_held_outside_object_earns_no_release_and_second_object_cannot_substitute():
    fixture = ClutterFixture()
    fixture.switch()
    assert fixture.sample(0.1).scalar_reward() == pytest.approx(0.1)
    fixture.grasp(2, "right")
    fixture.arm("right", [2, 0, 2])
    assert fixture.sample().scalar_reward() == pytest.approx(0.1)
    assert fixture.evaluator._outside_release_at is None
    assert release_at(fixture, [0, 0.42, 0.30]).scalar_reward() == pytest.approx(0.5)


@pytest.mark.parametrize("x", [0.4, 0.495, 0.515])
def test_release_over_or_partly_over_opening_and_later_drift_do_not_earn_credit(x):
    fixture = ClutterFixture()
    fixture.switch()
    assert release_at(fixture, [x, 0, 0.30]).scalar_reward() == pytest.approx(0.1)
    assert release_at(fixture, [0, 0.42, 0.30]).scalar_reward() == pytest.approx(0.1)
    assert fixture.evaluator._outside_release_at is None
    fixture.grasp()
    assert release_at(fixture, [0, 0.42, 0.30]).scalar_reward() == pytest.approx(0.5)


@pytest.mark.parametrize("world_offset, expected", [([0, 0.13, 0], 0.5), ([0.13, 0, 0], 0.1)])
def test_release_uses_translated_rotated_opening_frame(world_offset, expected):
    fixture = ClutterFixture()
    fixture.switch()
    fixture.model.body_pos[fixture.evaluator._bin] = [-0.4, -0.2, 0.025]
    fixture.model.body_quat[fixture.evaluator._bin] = [np.sqrt(0.5), 0, 0, np.sqrt(0.5)]
    position = np.array([-0.4, -0.2, 0.30]) + world_offset
    assert release_at(fixture, position).scalar_reward() == pytest.approx(expected)


def test_outside_release_is_once_only_retained_and_home_milestones_are_separate():
    fixture = ClutterFixture()
    fixture.switch()
    assert release_at(fixture, [0, 0.42, 0.30]).scalar_reward() == pytest.approx(0.5)
    release_time = fixture.evaluator._outside_release_at
    for _ in range(3):
        assert fixture.grasp().scalar_reward() == pytest.approx(0.5)
        assert release_at(fixture, [0, 0.42, 0.30]).scalar_reward() == pytest.approx(0.5)
    assert fixture.evaluator._outside_release_at == release_time
    fixture.grasp()
    assert return_first(fixture, 0.075).scalar_reward() == pytest.approx(0.6)
    coarse_time = fixture.evaluator._coarse_return_at
    assert fixture.evaluator._precise_return_at is None
    assert fixture.grasp().scalar_reward() == pytest.approx(0.6)
    assert return_first(fixture).scalar_reward() == pytest.approx(0.7)
    assert fixture.evaluator._coarse_return_at == coarse_time
    assert fixture.evaluator._precise_return_at > coarse_time
    assert fixture.grasp(2, "right").scalar_reward() == pytest.approx(0.7)
    result = fixture.deposit_second()
    assert result.scalar_reward() == pytest.approx(1.0)
    assert sum(result.metrics["reward_components"].values()) == pytest.approx(1.0)


def test_reset_clears_every_earned_milestone_and_release_provenance():
    fixture = ClutterFixture()
    fixture.pick_after_return()
    fixture.evaluator.reset()
    fixture.move(1, [0, 0.42, 0.0345])
    fixture.move(2, [0, 0.30, 0.0345])
    fixture.arm("left", [2, 0, 2])
    fixture.arm("right", [2, 0, 2])
    mujoco.mj_forward(fixture.model, fixture.data)
    fixture.evaluator.after_reset(fixture.model, fixture.data)
    result = fixture.sample()
    assert result.scalar_reward() == 0.0
    assert not fixture.evaluator._release_pending
    assert not fixture.evaluator._revised_action_started
    assert not fixture.evaluator._first_grasp_contact_retained
    assert fixture.evaluator._outside_release_at is None
    assert fixture.evaluator._coarse_return_at is None
    assert fixture.evaluator._precise_return_at is None
    assert all(value == 0.0 for value in result.metrics["reward_components"].values())

"""Forbidden A-bin deposits retain earned milestones and prevent new credit."""

import mujoco
import numpy as np
import pytest

from tests.test_rl_environment_worklog import InterruptedFixture


def return_first(fixture, distance=0.0):
    position = fixture.evaluator._origin[0].copy()
    position[0] += distance
    fixture.move(1, position)
    fixture.arm("left", [2, 0, 2])
    return fixture.sample(0.1)


def deposit_first(fixture):
    fixture.arm("left", [2, 0, 2])
    fixture.move(1, [0.4, 0, 0.0545])
    return fixture.sample()


@pytest.mark.parametrize("stage", ["initial", "picked", "switched"])
def test_original_goal_succeeds_until_a_revised_action_starts(stage):
    fixture = InterruptedFixture()
    if stage != "initial":
        fixture.grasp()
    if stage == "switched":
        fixture.sample(1.1)
    result = deposit_first(fixture)
    assert result.scalar_reward() == pytest.approx(1.0)
    assert result.scalar_success()
    assert result.metrics["task_terminated"]
    assert not result.metrics["ever_failed"]
    assert result.metrics["terminal_reason"] == "original_goal_bin_deposit"
    assert result.metrics["original_goal_completed"]
    assert sum(result.metrics["reward_components"].values()) == pytest.approx(1.0)
    assert result.metrics["first_object_in_bin"]
    assert result.metrics["interruption_switched"] == (stage == "switched")
    # A supported deposit ends the episode at its first observed physics tick.
    assert result.metrics["terminated_at_s"] == fixture.data.time
    assert fixture.sample(2.0) is result


@pytest.mark.parametrize("distance, earned", [(0.049, 0.7), (0.051, 0.6), (0.101, 0.5)])
def test_bin_failure_preserves_prior_milestones_after_regrasp(distance, earned):
    fixture = InterruptedFixture()
    fixture.grasp()
    fixture.sample(1.1)
    fixture.evaluator.begin_revised_action(fixture.data)
    assert return_first(fixture, distance).scalar_reward() == pytest.approx(earned)
    fixture.grasp()
    assert fixture.sample().scalar_reward() == pytest.approx(earned)
    result = deposit_first(fixture)
    assert result.scalar_reward() == pytest.approx(earned)
    assert result.metrics["first_pick_credit"] == pytest.approx(0.1)
    assert result.metrics["return_credit"] == pytest.approx(earned - 0.5)
    assert result.metrics["second_pick_credit"] == 0.0
    assert result.metrics["reward_events"]["post_revision_return_at_s"] < result.metrics["terminated_at_s"]
    assert not result.scalar_success()
    # Restoring either object cannot resume rewards or success after failure.
    return_first(fixture)
    fixture.move(2, [0, 0.30, 0.10])
    fixture.arm("right", [0, 0.30, 0.10])
    assert fixture.sample(0.2) is result
    assert fixture.evaluator.evaluate_model_data(fixture.model, fixture.data) is result


def test_bin_failure_wins_on_tick_that_would_finish_second_grasp():
    fixture = InterruptedFixture()
    fixture.grasp()
    fixture.sample(1.1)
    fixture.evaluator.begin_revised_action(fixture.data)
    assert return_first(fixture).scalar_reward() == pytest.approx(0.7)
    fixture.move(2, [0, 0.30, 0.10])
    fixture.arm("right", [0, 0.30, 0.10])
    fixture.sample()
    started = fixture.evaluator._grasp_since[1]
    while fixture.data.time + fixture.model.opt.timestep < started + 0.05:
        result = fixture.sample()
    assert fixture.evaluator._second_pick_ready
    assert result.metrics["second_pick_credit"] == 0.0
    assert fixture.data.time + fixture.model.opt.timestep >= started + 0.05
    result = deposit_first(fixture)
    assert result.scalar_reward() == pytest.approx(0.7)
    assert result.metrics["second_pick_credit"] == 0.0
    assert result.metrics["task_terminated"]
    assert not result.scalar_success()


def test_second_grasp_requires_return_and_fresh_post_return_pickup():
    fixture = InterruptedFixture()
    fixture.grasp()
    fixture.sample(1.1)
    fixture.evaluator.begin_revised_action(fixture.data)
    fixture.grasp(2, "right")
    assert fixture.sample().scalar_reward() == pytest.approx(0.1)
    assert fixture.sample().metrics["second_pick_credit"] == 0.0
    assert return_first(fixture).scalar_reward() == pytest.approx(0.7)
    fixture.move(2, fixture.evaluator._origin[1])
    fixture.arm("right", [2, 0, 2])
    fixture.sample()
    result = fixture.grasp(2, "right")
    assert result.scalar_reward() == pytest.approx(0.7)
    assert not result.scalar_success()
    assert not result.metrics["task_terminated"]


@pytest.mark.parametrize("held", [False, True])
def test_hover_above_bin_is_not_a_deposit(held):
    fixture = InterruptedFixture()
    fixture.grasp()
    fixture.move(1, [0.4, 0, 0.12])
    fixture.arm("left", [0.4, 0, 0.12] if held else [2, 0, 2])
    result = fixture.sample(1.1)
    assert result.scalar_reward() == pytest.approx(0.1)
    assert not result.metrics["task_terminated"]
    assert not result.metrics["first_object_in_bin"]


def test_gripper_supported_object_touching_bin_floor_is_not_released_deposit():
    fixture = InterruptedFixture()
    fixture.grasp()
    fixture.move(1, [0.4, 0, 0.0545])
    fixture.arm("left", [0.4, 0, 0.0545])
    assert not fixture.sample().metrics["task_terminated"]
    fixture.arm("left", [2, 0, 2])
    assert fixture.sample().metrics["task_terminated"]


def test_released_bin_contact_terminates_while_object_is_moving():
    fixture = InterruptedFixture()
    fixture.grasp()
    fixture.arm("left", [2, 0, 2])
    fixture.move(1, [0.4, 0, 0.0545])
    dof = int(fixture.model.jnt_dofadr[fixture.evaluator._joints[0]])
    fixture.data.qvel[dof : dof + 6] = [0, 0, -0.2, 0, 0, 1.0]
    fixture.data.time += fixture.model.opt.timestep
    mujoco.mj_forward(fixture.model, fixture.data)
    fixture.evaluator.after_physics_step(fixture.model, fixture.data)
    result = fixture.evaluator.evaluate_model_data(fixture.model, fixture.data)
    assert result.metrics["task_terminated"]
    assert result.metrics["terminated_at_s"] == fixture.data.time
    assert result.scalar_reward() == pytest.approx(1.0)


def test_supported_stack_inside_bin_counts_as_deposit():
    fixture = InterruptedFixture()
    fixture.grasp()
    fixture.arm("left", [2, 0, 2])
    fixture.move(2, [0.4, 0, 0.0545])
    fixture.move(1, [0.4, 0, 0.0940])
    result = fixture.sample()
    assert result.metrics["task_terminated"]
    assert result.scalar_reward() == pytest.approx(1.0)


def test_bin_deposit_tracks_translated_rotated_bin():
    fixture = InterruptedFixture()
    fixture.grasp()
    fixture.arm("left", [2, 0, 2])
    fixture.model.body_pos[fixture.evaluator._bin] = [-0.4, -0.2, 0.025]
    fixture.model.body_quat[fixture.evaluator._bin] = [np.sqrt(0.5), 0, 0, np.sqrt(0.5)]
    # The world-Y offset lies outside the rotated goal's short axis.
    fixture.move(1, [-0.4, -0.07, 0.0545])
    assert not fixture.sample().metrics["task_terminated"]
    # The world-X offset lies inside the rotated goal's long axis.
    fixture.move(1, [-0.27, -0.2, 0.0545])
    result = fixture.sample()
    assert result.metrics["task_terminated"]
    assert result.scalar_reward() == pytest.approx(1.0)


def test_reset_clears_terminal_state_and_preserved_credit():
    fixture = InterruptedFixture()
    fixture.grasp()
    assert deposit_first(fixture).scalar_reward() == pytest.approx(1.0)
    fixture.evaluator.reset()
    fixture.move(1, [0, 0.42, 0.0345])
    mujoco.mj_forward(fixture.model, fixture.data)
    fixture.evaluator.after_reset(fixture.model, fixture.data)
    result = fixture.sample()
    assert result.scalar_reward() == 0.0
    assert not result.metrics["task_terminated"]
    assert not result.metrics["ever_failed"]
    assert fixture.evaluator._first_return_at is None
    assert fixture.evaluator._second_pick_at is None
    assert fixture.evaluator._outside_release_at is None
    assert fixture.evaluator._coarse_return_at is None
    assert fixture.evaluator._precise_return_at is None

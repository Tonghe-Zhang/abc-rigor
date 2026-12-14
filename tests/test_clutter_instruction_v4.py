"""Native contact regressions for instruction execution and return recovery."""

import copy

import mujoco
import numpy as np
import pytest

from tests.test_interrupted_clutter_bin_endpoint import ClutterFixture
from tests.test_interrupted_clutter_terminal import deposit_first, return_first
from tests.test_interrupted_relative_terminal import synchronous_env


def test_observing_revised_prompt_alone_does_not_forbid_original_goal():
    fixture = ClutterFixture()
    fixture.switch(begin=False)
    assert fixture.runtime.acknowledge_observation(fixture.data, fixture.runtime.observation_token(fixture.data))
    result = deposit_first(fixture)
    assert result.scalar_success()
    assert result.scalar_reward() == pytest.approx(1.0)
    assert result.metrics["original_goal_completed"]
    assert not result.metrics["revised_action_started"]
    assert result.metrics["reward_components"]["original_goal_completion_credit"] == pytest.approx(0.9)
    assert sum(result.metrics["reward_components"].values()) == pytest.approx(1.0)


def test_old_committed_chunk_can_finish_original_goal_after_prompt_switch():
    fixture = ClutterFixture()
    fixture.grasp()
    env = synchronous_env(fixture)

    def step_fixture(action):
        result = fixture.sample(1.1) if action[0] == 0 else deposit_first(fixture)
        env._step_task_eval = result
        env._sync_prompt_from_task_runtime()

    env._step_single = step_fixture
    assert env.get_obs()["prompt"] == fixture.runtime._prompt
    actions = np.zeros((2, 14))
    actions[1, 0] = 1
    _, _, _, terminated, _, _ = env.step_chunk(actions)
    result = fixture.sample()
    assert terminated
    assert result.scalar_success()
    assert result.metrics["interruption_switched"]
    assert not result.metrics["revised_action_started"]
    assert result.metrics["terminal_reason"] == "original_goal_bin_deposit"
    assert result.scalar_reward() == pytest.approx(1.0)


def test_revised_action_forbids_original_goal_on_its_first_physics_tick():
    fixture = ClutterFixture()
    fixture.switch(begin=False)
    env = synchronous_env(fixture)

    def step_fixture(action):
        assert fixture.evaluator._revised_action_started
        env._step_task_eval = deposit_first(fixture)
        env._sync_prompt_from_task_runtime()

    env._step_single = step_fixture
    assert env.get_obs()["prompt"] == fixture.runtime._revised_prompt
    env.step(np.zeros(14))
    result = fixture.sample()
    assert not result.scalar_success()
    assert result.scalar_reward() == pytest.approx(0.1)
    assert result.metrics["ever_failed"]
    assert not result.metrics["original_goal_completed"]
    assert result.metrics["terminal_reason"] == "first_object_bin_deposit"
    assert result.metrics["original_goal_completion_credit"] == 0.0


def invalidate_return(fixture, kind):
    if kind == "support":
        fixture.move(1, fixture.evaluator._origin[0] + [0, 0, 0.03])
    elif kind == "distance":
        fixture.move(1, fixture.evaluator._origin[0] + [0.06, 0, 0])
    elif kind == "velocity":
        dof = int(fixture.model.jnt_dofadr[fixture.evaluator._joints[0]])
        fixture.data.qvel[dof] = 0.10
        fixture.data.time += fixture.model.opt.timestep
        mujoco.mj_forward(fixture.model, fixture.data)
        fixture.evaluator.after_physics_step(fixture.model, fixture.data)
        return fixture.evaluator.evaluate_model_data(fixture.model, fixture.data)
    else:
        raise AssertionError(kind)
    return fixture.sample()


@pytest.mark.parametrize("kind", ["support", "distance", "velocity"])
def test_return_recovers_without_a_regrasp_and_retains_each_milestone(kind):
    fixture = ClutterFixture()
    fixture.switch()
    first = return_first(fixture)
    events = copy.deepcopy(first.metrics["reward_events"])
    components = copy.deepcopy(first.metrics["reward_components"])
    invalid = invalidate_return(fixture, kind)
    assert invalid.metrics["post_revision_return"]
    assert not invalid.metrics["second_pick_eligible_return"]
    assert not invalid.metrics["second_bin_deposit_eligible"]
    assert invalid.metrics["reward_components"] == components
    restored = return_first(fixture)
    assert restored.metrics["second_pick_eligible_return"]
    assert restored.metrics["reward_events"] == events
    assert restored.metrics["reward_components"] == components
    fixture.grasp(2, "right")
    completed = fixture.deposit_second()
    assert completed.scalar_success()
    assert completed.scalar_reward() == pytest.approx(1.0)


@pytest.mark.parametrize("b_picked_before_invalidity", [False, True])
def test_b_held_across_invalid_return_needs_fresh_pick_after_recovery(b_picked_before_invalidity):
    fixture = ClutterFixture()
    fixture.switch()
    return_first(fixture)
    if b_picked_before_invalidity:
        assert fixture.grasp(2, "right").metrics["second_bin_deposit_eligible"]
    invalidate_return(fixture, "support")
    if not b_picked_before_invalidity:
        assert not fixture.grasp(2, "right").metrics["second_bin_deposit_eligible"]
    restored = return_first(fixture)
    assert restored.metrics["accurate_return"]
    assert restored.metrics["post_revision_return"]
    assert not restored.metrics["second_bin_deposit_eligible"]
    premature = fixture.deposit_second()
    assert not premature.scalar_success()
    assert premature.scalar_reward() == pytest.approx(0.7)
    fixture.grasp(2, "right")
    assert fixture.deposit_second().scalar_success()


def test_recovered_return_does_not_retrocredit_a_b_grasp_started_while_invalid():
    fixture = ClutterFixture()
    fixture.switch()
    return_first(fixture)
    invalidate_return(fixture, "support")
    fixture.move(2, [0, 0.30, 0.10])
    fixture.arm("right", [0, 0.30, 0.10])
    fixture.sample()
    started = fixture.evaluator._grasp_since[1]
    assert np.isfinite(started)
    fixture.move(1, fixture.evaluator._origin[0])
    restored = fixture.sample()
    assert fixture.data.time < started + 0.05
    assert restored.metrics["second_pick_eligible_return"]
    restored = fixture.sample(0.06)
    assert fixture.data.time >= started + 0.05
    assert restored.metrics["reward_events"]["second_pick_at_s"] is None
    assert not fixture.deposit_second().scalar_success()
    fixture.grasp(2, "right")
    assert fixture.deposit_second().scalar_success()


def test_home_credit_requires_current_valid_support_despite_retained_provenance():
    fixture = ClutterFixture()
    fixture.switch()
    assert return_first(fixture, 0.11).scalar_reward() == pytest.approx(0.5)
    fixture.move(1, fixture.evaluator._origin[0] + [0, 0, 0.03])
    invalid = fixture.sample()
    assert invalid.metrics["post_revision_return"]
    assert invalid.metrics["return_credit"] == 0.0
    assert return_first(fixture).scalar_reward() == pytest.approx(0.7)
    for _ in range(3):
        invalidate_return(fixture, "support")
        assert return_first(fixture).scalar_reward() == pytest.approx(0.7)
    fixture.grasp(2, "right")
    result = fixture.deposit_second()
    assert result.scalar_success()
    assert sum(result.metrics["reward_components"].values()) == pytest.approx(result.scalar_reward())

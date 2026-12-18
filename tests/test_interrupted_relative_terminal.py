"""Superseded relative placements require revised-action and contact evidence."""

import copy
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from abc_sim.env import MuJoCoYAMEnv
from abc_sim.task_runtime.interrupted import InterruptedInstructionRuntime

from tests.test_rl_environment_worklog import RelativeFixture


class RelativeGuardFixture(RelativeFixture):
    def __init__(self, *, old_reference=None, new_reference=None):
        super().__init__()
        episode = copy.deepcopy(self.evaluator._episode)
        for index, position in ((2, old_reference), (3, new_reference)):
            if position is not None:
                self.move(index, position)
                episode["object_states"][f"conveyor_object_{index}_joint"]["pos"] = list(position)
        mujoco.mj_forward(self.model, self.data)
        self.evaluator.configure_episode(self.model, episode)
        self.evaluator.after_reset(self.model, self.data)
        self.runtime = InterruptedInstructionRuntime()
        self.runtime.bind(self.model, self.data)
        assert self.runtime.make_progress_source(self.model, self.evaluator.spec, self.evaluator) is self.evaluator
        self.reset_runtime()

    def reset_runtime(self):
        episode = self.evaluator._episode
        state = SimpleNamespace(
            metadata={**episode, "interruption_initial_settled": True},
            object_states=copy.deepcopy(episode["object_states"]),
        )
        self.runtime.after_reset(self.model, self.data, randomization=state, episode=episode)

    def sample(self, seconds=0.002):
        result = super().sample(seconds)
        self.runtime.on_task_evaluation(result)
        return result

    def switch(self, *, start_action=True):
        self.grasp()
        self.sample(1.1)
        assert self.evaluator._switch_at is not None
        if start_action:
            token = self.runtime.observation_token(self.data)
            assert self.runtime.acknowledge_observation(self.data, token)
            assert self.runtime.begin_observed_action(self.data, token, self.runtime.observation_prompt())
            self.sample()

    def carry(self, x, y=0.42):
        position = [x, y, 0.10]
        self.move(1, position)
        self.arm("left", position)
        return self.sample(0.06)

    def place(self, x, y=0.42):
        self.move(1, [x, y, 0.0345])
        self.arm("left", [2, 0, 2])
        return self.sample()

    def old_success(self):
        return self.evaluator._original_relative.evaluate_qpos_batch(self.data.qpos[None]).scalar_success()


def test_old_only_new_placement_terminates_and_freezes_best_prior_credit():
    fixture = RelativeGuardFixture()
    fixture.switch()
    assert fixture.place(0.30).scalar_reward() == pytest.approx(0.30)
    fixture.grasp()
    assert fixture.carry(-0.50).scalar_reward() == 0.0
    result = fixture.place(-0.50)
    assert fixture.old_success()
    assert result.metrics["task_terminated"]
    assert result.metrics["ever_failed"]
    assert result.metrics["terminal_reason"] == "superseded_relative_goal"
    assert result.metrics["superseded_goal_satisfied"]
    assert result.metrics["revised_action_started"]
    assert result.scalar_reward() == pytest.approx(0.30)
    assert result.metrics["approach_credit"] == pytest.approx(0.30)
    assert result.metrics["relative_placement_credit"] == 0.0
    assert result.metrics["preserved_reward_at_s"] < result.metrics["terminated_at_s"]
    assert result.metrics["terminated_at_s"] == fixture.data.time
    assert not result.scalar_success()
    assert fixture.place(0.50) is result
    assert fixture.sample(0.1) is result


@pytest.mark.parametrize("old_reference, placement", [([0.10, 0.42, 0.0345], 0.0), ([0.32, 0.42, 0.0345], 0.03)])
def test_return_overlapping_initial_collision_footprint_is_exempt(old_reference, placement):
    fixture = RelativeGuardFixture(old_reference=old_reference)
    initially_old = fixture.old_success()
    assert initially_old == (placement == 0.0)
    fixture.switch()
    result = fixture.place(placement)
    assert fixture.old_success()
    assert not fixture.evaluator._clear_of_initial_footprint(fixture.data)
    assert not result.metrics["task_terminated"]
    # A separate placement beyond the initial collision footprint is actionable.
    fixture.carry(-0.10 if placement == 0.0 else 0.10)
    result = fixture.place(-0.10 if placement == 0.0 else 0.10)
    assert fixture.old_success()
    assert fixture.evaluator._clear_of_initial_footprint(fixture.data)
    assert result.metrics["task_terminated"]


def test_old_goal_already_placed_before_switch_requires_new_manipulation():
    fixture = RelativeGuardFixture()
    fixture.grasp()
    fixture.place(-0.50)
    assert fixture.old_success()
    assert not fixture.sample(1.1).metrics["task_terminated"]
    token = fixture.runtime.observation_token(fixture.data)
    assert fixture.runtime.begin_observed_action(fixture.data, token, fixture.runtime.observation_prompt())
    assert not fixture.sample(0.1).metrics["task_terminated"]
    fixture.carry(-0.50)
    assert fixture.place(-0.50).metrics["task_terminated"]


def test_held_hover_and_unsettled_release_do_not_count_as_placement():
    fixture = RelativeGuardFixture()
    fixture.switch()
    assert not fixture.carry(-0.50).metrics["task_terminated"]
    fixture.arm("left", [2, 0, 2])
    assert not fixture.sample().metrics["task_terminated"]
    fixture.move(1, [-0.50, 0.42, 0.0345])
    fixture.arm("left", [-0.50, 0.42, 0.0345])
    assert not fixture.sample().metrics["task_terminated"]
    fixture.arm("left", [2, 0, 2])
    dof = int(fixture.model.jnt_dofadr[fixture.evaluator._joints[0]])
    fixture.data.qvel[dof : dof + 6] = [0, 0, -0.10, 0, 0, 0.50]
    fixture.data.time += fixture.model.opt.timestep
    mujoco.mj_forward(fixture.model, fixture.data)
    fixture.evaluator.after_physics_step(fixture.model, fixture.data)
    moving = fixture.evaluator.evaluate_model_data(fixture.model, fixture.data)
    assert not moving.metrics["task_terminated"]
    assert fixture.sample().metrics["task_terminated"]


def test_unhandled_bounce_after_action_boundary_does_not_create_placement_event():
    fixture = RelativeGuardFixture()
    fixture.switch(start_action=False)
    fixture.arm("left", [2, 0, 2])
    fixture.move(1, [-0.50, 0.42, 0.10])
    fixture.sample()
    token = fixture.runtime.observation_token(fixture.data)
    assert fixture.runtime.begin_observed_action(fixture.data, token, fixture.runtime.observation_prompt())
    assert not fixture.place(-0.50).metrics["task_terminated"]
    fixture.carry(-0.50)
    assert fixture.place(-0.50).metrics["task_terminated"]


def test_contact_at_revised_action_boundary_tracks_immediate_old_goal_release():
    fixture = RelativeGuardFixture()
    fixture.switch(start_action=False)
    fixture.carry(-0.50)
    token = fixture.runtime.observation_token(fixture.data)
    boundary_time = fixture.data.time
    assert fixture.runtime.begin_observed_action(fixture.data, token, fixture.runtime.observation_prompt())
    result = fixture.place(-0.50)
    assert fixture.old_success()
    assert result.metrics["task_terminated"]
    assert result.metrics["terminated_at_s"] == pytest.approx(boundary_time + fixture.model.opt.timestep)
    assert not result.scalar_success()


@pytest.mark.parametrize("overlap", [False, True])
def test_valid_revised_goal_wins_including_overlapping_native_goal_geometry(overlap):
    fixture = RelativeGuardFixture(
        new_reference=[-0.60, 0.42, 0.0345] if overlap else None,
    )
    fixture.switch()
    fixture.carry(-0.50 if overlap else 0.50)
    result = fixture.place(-0.50 if overlap else 0.50)
    assert fixture.old_success() == overlap
    assert result.scalar_success()
    assert result.scalar_reward() == pytest.approx(1.0)
    assert not result.metrics["task_terminated"]


def test_moved_original_reference_cannot_create_terminal_old_goal():
    fixture = RelativeGuardFixture()
    fixture.switch()
    fixture.move(2, [-0.20, 0.42, 0.0345])
    fixture.carry(-0.30)
    result = fixture.place(-0.30)
    assert fixture.old_success()
    assert not result.metrics["task_terminated"]


def test_revision_capture_acknowledgment_does_not_arm_old_queued_actions():
    fixture = RelativeGuardFixture()
    old_token = fixture.runtime.observation_token(fixture.data)
    fixture.switch(start_action=False)
    revised_token = fixture.runtime.observation_token(fixture.data)
    assert fixture.runtime.acknowledge_observation(fixture.data, revised_token)
    assert not fixture.runtime.acknowledge_observation(fixture.data, revised_token)
    assert not fixture.runtime.begin_observed_action(fixture.data, old_token, fixture.runtime._prompt)
    assert not fixture.runtime.begin_observed_action(fixture.data, revised_token, fixture.runtime._prompt)
    fixture.carry(-0.50)
    assert not fixture.place(-0.50).metrics["task_terminated"]
    assert not fixture.evaluator._revised_action_started
    assert fixture.runtime.begin_observed_action(fixture.data, revised_token, fixture.runtime._revised_prompt)
    fixture.carry(-0.50)
    assert fixture.place(-0.50).metrics["task_terminated"]


def test_reset_rejects_stale_revision_token_and_clears_terminal_credit():
    fixture = RelativeGuardFixture()
    fixture.switch()
    old_token = fixture.runtime.observation_token(fixture.data)
    fixture.carry(-0.50)
    assert fixture.place(-0.50).metrics["task_terminated"]
    fixture.move(1, [0, 0.42, 0.0345])
    mujoco.mj_forward(fixture.model, fixture.data)
    fixture.evaluator.reset()
    fixture.evaluator.after_reset(fixture.model, fixture.data)
    fixture.reset_runtime()
    fixture.switch(start_action=False)
    assert not fixture.runtime.begin_observed_action(fixture.data, old_token, fixture.runtime._revised_prompt)
    assert not fixture.evaluator._revised_action_started
    assert not fixture.sample().metrics["task_terminated"]


def test_reasoning_replay_with_revised_prompt_and_original_image_token_arms():
    fixture = RelativeGuardFixture()
    old_image_token = fixture.runtime.observation_token(fixture.data)
    fixture.switch(start_action=False)
    assert not fixture.runtime.acknowledge_observation(fixture.data, old_image_token)
    assert fixture.runtime.begin_observed_action(fixture.data, old_image_token, fixture.runtime._revised_prompt)
    fixture.carry(-0.50)
    assert fixture.place(-0.50).metrics["task_terminated"]


def synchronous_env(fixture):
    """Use native action/observation entrypoints with fixture-controlled contact ticks."""
    env = MuJoCoYAMEnv.__new__(MuJoCoYAMEnv)
    env.model, env.data = fixture.model, fixture.data
    env._task_runtime = fixture.runtime
    env._action_observation_token = None
    env._action_observation_prompt = ""
    env._physics_evaluator = fixture.evaluator
    env._control_decimation = 1
    env._step_task_eval = fixture.evaluator.evaluate_model_data(fixture.model, fixture.data)
    env._render_cameras_flag = False
    env.camera_names = ()
    env.get_state = lambda: np.zeros(14)
    env.chunk_dim = 2
    env.single_timestep_action_dim = 14
    env.cur_step = 0
    env.terminate_on_success = env.terminate_on_failure = False
    env.max_episode_steps = None
    env._sync_prompt_from_task_runtime()

    def step_fixture(action):
        if action[0] == 0:
            result = fixture.sample(1.1)
        elif action[0] == 1:
            result = fixture.carry(-0.50)
        else:
            result = fixture.place(-0.50)
        env._step_task_eval = result
        env._sync_prompt_from_task_runtime()

    env._step_single = step_fixture
    return env


def test_native_step_chunk_keeps_pre_switch_instruction_until_next_caller_action():
    fixture = RelativeGuardFixture()
    fixture.grasp()
    env = synchronous_env(fixture)
    assert env.get_obs()["prompt"] == fixture.runtime._prompt
    actions = np.zeros((2, 14))
    actions[1, 0] = 2
    obs, _, _, terminated, _, _ = env.step_chunk(actions)
    assert obs["prompt"] == fixture.runtime._revised_prompt
    assert fixture.old_success()
    assert not terminated
    assert not fixture.evaluator._revised_action_started
    carry = np.zeros(14)
    carry[0] = 1
    env.step(carry)
    assert fixture.evaluator._revised_action_started
    release = np.zeros(14)
    release[0] = 2
    assert env.step(release)[2]


def test_native_step_uses_returned_observation_identity_after_later_prompt_switch():
    fixture = RelativeGuardFixture()
    fixture.grasp()
    env = synchronous_env(fixture)
    env.get_obs()
    fixture.sample(1.1)
    env._sync_prompt_from_task_runtime()
    release = np.zeros(14)
    release[0] = 2
    obs, _, terminated, _, _ = env.step(release)
    assert obs["prompt"] == fixture.runtime._revised_prompt
    assert not terminated
    assert not fixture.evaluator._revised_action_started
    carry = np.zeros(14)
    carry[0] = 1
    env.step(carry)
    assert env.step(release)[2]

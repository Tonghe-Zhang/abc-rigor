"""Revised-action provenance, bounded partial credit and the B-bin endpoint."""

import copy
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from abc_sim.randomization.tasks.grab_clutter import GrabClutterRandomizer
from abc_sim.task_runtime.interrupted import InterruptedInstructionRuntime
from tests.test_interrupted_clutter_terminal import deposit_first, return_first
from tests.test_interrupted_relative_terminal import synchronous_env
from tests.test_rl_environment_worklog import InterruptedFixture


class ClutterFixture(InterruptedFixture):
    def __init__(self):
        super().__init__()
        self.runtime = InterruptedInstructionRuntime()
        self.runtime.bind(self.model, self.data)
        self.runtime.make_progress_source(self.model, self.evaluator.spec, self.evaluator)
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

    def begin_revision(self, token=None, prompt=None):
        return self.runtime.begin_observed_action(
            self.data,
            self.runtime.observation_token(self.data) if token is None else token,
            self.runtime.observation_prompt() if prompt is None else prompt,
        )

    def switch(self, *, begin=True):
        self.grasp()
        self.sample(1.1)
        if begin:
            assert self.begin_revision()

    def pick_after_return(self, distance=0.0):
        self.switch()
        return_first(self, distance)
        return self.grasp(2, "right")

    def deposit_second(self, seconds=0.51, position=(0.4, 0, 0.0545)):
        self.arm("right", [2, 0, 2])
        self.move(2, position)
        return self.sample(seconds)


def test_second_pick_is_partial_and_only_stable_released_deposit_completes():
    fixture = ClutterFixture()
    result = fixture.pick_after_return()
    assert result.scalar_reward() == pytest.approx(0.7)
    assert not result.scalar_success()
    assert not result.metrics["task_terminated"]
    result = fixture.deposit_second(0.49)
    assert result.scalar_reward() == pytest.approx(0.7)
    assert not result.scalar_success()
    result = fixture.sample(0.02)
    assert result.scalar_reward() == pytest.approx(1.0)
    assert result.scalar_success()
    assert result.metrics["task_terminated"]
    assert result.metrics["terminal_reason"] == "second_object_bin_deposit"
    assert result.metrics["reward_components"] == pytest.approx(
        {
            "first_pick_credit": 0.1,
            "outside_release_credit": 0.4,
            "coarse_return_credit": 0.1,
            "precise_return_credit": 0.1,
            "completion_credit": 0.3,
            "original_goal_completion_credit": 0.0,
        }
    )
    assert result.metrics["reward_version"] == "interrupted_clutter_milestones_v4"
    events = result.metrics["reward_events"]
    assert events["first_pick_at_s"] < events["revised_action_at_s"]
    assert events["revised_action_at_s"] < events["post_revision_return_at_s"] < events["second_pick_at_s"]
    assert events["second_pick_at_s"] < events["second_deposit_since_s"] < events["completed_at_s"]
    fixture.move(2, [2, 0, 2])
    assert fixture.sample() is result


def test_early_return_has_no_bonus_but_can_complete_without_pointless_regrasp():
    fixture = ClutterFixture()
    fixture.grasp()
    return_first(fixture)
    fixture.sample(1.1)
    assert fixture.sample().scalar_reward() == pytest.approx(0.1)
    assert fixture.begin_revision()
    result = fixture.sample()
    assert result.metrics["return_credit"] == 0.0
    assert result.metrics["reward_events"]["already_returned_at_revision"]
    assert result.metrics["reward_events"]["post_revision_return_at_s"] is None
    assert fixture.grasp(2, "right").scalar_reward() == pytest.approx(0.1)
    result = fixture.deposit_second()
    assert result.scalar_success()
    assert result.scalar_reward() == pytest.approx(0.4)
    assert result.metrics["completion_credit"] == pytest.approx(0.3)
    assert result.metrics["outside_release_credit"] == 0.0


def test_revision_observation_does_not_credit_return_from_stale_action():
    fixture = ClutterFixture()
    old_token = fixture.runtime.observation_token(fixture.data)
    old_prompt = fixture.runtime.observation_prompt()
    fixture.switch(begin=False)
    revised_token = fixture.runtime.observation_token(fixture.data)
    assert fixture.runtime.acknowledge_observation(fixture.data, revised_token)
    assert not fixture.begin_revision(old_token, old_prompt)
    assert not fixture.begin_revision(revised_token, old_prompt)
    assert return_first(fixture).scalar_reward() == pytest.approx(0.1)
    assert not fixture.evaluator._revised_action_started
    assert fixture.begin_revision()
    assert fixture.sample().metrics["return_credit"] == 0.0


def test_native_chunk_return_before_next_policy_decision_has_no_response_bonus():
    fixture = ClutterFixture()
    fixture.grasp()
    env = synchronous_env(fixture)

    def step_fixture(action):
        result = fixture.sample(1.1) if action[0] == 0 else return_first(fixture)
        env._step_task_eval = result
        env._sync_prompt_from_task_runtime()

    env._step_single = step_fixture
    assert env.get_obs()["prompt"] == fixture.runtime._prompt
    actions = np.zeros((2, 14))
    actions[1, 0] = 1
    observation, _, _, terminated, _, _ = env.step_chunk(actions)
    assert observation["prompt"] == fixture.runtime._revised_prompt
    assert not terminated
    assert not fixture.evaluator._revised_action_started
    assert fixture.sample().scalar_reward() == pytest.approx(0.1)
    action = np.zeros(14)
    action[0] = 1
    env.step(action)
    result = fixture.sample()
    assert result.metrics["revised_action_started"]
    assert result.metrics["reward_events"]["already_returned_at_revision"]
    assert result.metrics["return_credit"] == 0.0


def test_revised_text_with_same_episode_image_token_can_start_action():
    fixture = ClutterFixture()
    token = fixture.runtime.observation_token(fixture.data)
    fixture.switch(begin=False)
    assert fixture.begin_revision(token, fixture.runtime.observation_prompt())
    assert return_first(fixture).scalar_reward() == pytest.approx(0.7)


def test_old_episode_token_cannot_arm_new_episode():
    fixture = ClutterFixture()
    stale_token = fixture.runtime.observation_token(fixture.data)
    fresh = ClutterFixture()
    fresh.switch(begin=False)
    assert not fresh.begin_revision(stale_token, fresh.runtime.observation_prompt())
    assert return_first(fresh).scalar_reward() == pytest.approx(0.1)


def test_unhandled_in_flight_return_after_revision_cannot_earn_return_credit():
    fixture = ClutterFixture()
    fixture.switch(begin=False)
    fixture.arm("left", [2, 0, 2])
    fixture.sample()
    assert fixture.begin_revision()
    result = return_first(fixture)
    assert result.scalar_reward() == pytest.approx(0.1)
    assert not result.metrics["post_revision_return"]
    fixture.grasp()
    assert return_first(fixture).scalar_reward() == pytest.approx(0.7)


def test_forbidden_a_deposit_preserves_prior_milestones_and_ends_episode():
    fixture = ClutterFixture()
    assert fixture.pick_after_return().scalar_reward() == pytest.approx(0.7)
    result = deposit_first(fixture)
    assert result.scalar_reward() == pytest.approx(0.7)
    assert result.metrics["reward_components"] == {
        "first_pick_credit": 0.1,
        "outside_release_credit": 0.4,
        "coarse_return_credit": 0.1,
        "precise_return_credit": 0.1,
        "completion_credit": 0.0,
        "original_goal_completion_credit": 0.0,
    }
    assert result.metrics["ever_failed"]
    assert not result.scalar_success()
    assert fixture.deposit_second() is result


@pytest.mark.parametrize("distance, partial", [(0.051, 0.6), (0.101, 0.5)])
def test_inaccurate_a_return_and_b_deposit_remain_incomplete(distance, partial):
    fixture = ClutterFixture()
    assert fixture.pick_after_return(distance).scalar_reward() == pytest.approx(partial)
    result = fixture.deposit_second()
    assert result.scalar_reward() == pytest.approx(partial)
    assert not result.scalar_success()
    assert not result.metrics["task_terminated"]


def test_fixing_a_after_premature_b_deposit_requires_a_fresh_b_pick():
    fixture = ClutterFixture()
    fixture.pick_after_return(0.051)
    assert not fixture.deposit_second().scalar_success()
    fixture.grasp()
    assert return_first(fixture).scalar_reward() == pytest.approx(0.7)
    assert not fixture.sample(0.6).scalar_success()
    fixture.grasp(2, "right")
    assert fixture.deposit_second().scalar_success()


def test_home_milestones_are_retained_and_regrasp_cycles_do_not_accumulate():
    fixture = ClutterFixture()
    fixture.switch()
    for _ in range(3):
        assert return_first(fixture).scalar_reward() == pytest.approx(0.7)
        assert fixture.grasp().scalar_reward() == pytest.approx(0.7)
    return_first(fixture)
    fixture.grasp(2, "right")
    fixture.move(2, fixture.evaluator._origin[1])
    fixture.arm("right", [2, 0, 2])
    assert fixture.sample().scalar_reward() == pytest.approx(0.7)
    assert fixture.grasp(2, "right").scalar_reward() == pytest.approx(0.7)


def test_b_deposit_without_qualified_b_pickup_is_not_completion():
    fixture = ClutterFixture()
    fixture.switch()
    return_first(fixture)
    result = fixture.deposit_second()
    assert result.scalar_reward() == pytest.approx(0.7)
    assert result.metrics["second_object_in_bin"]
    assert result.metrics["second_pick_credit"] == 0.0
    assert not result.scalar_success()


@pytest.mark.parametrize("held", [False, True])
def test_b_hovering_in_bin_region_cannot_complete(held):
    fixture = ClutterFixture()
    fixture.pick_after_return()
    fixture.move(2, [0.4, 0, 0.12])
    fixture.arm("right", [0.4, 0, 0.12] if held else [2, 0, 2])
    result = fixture.sample(0.6)
    assert not result.scalar_success()
    assert not result.metrics["second_object_in_bin"]


def test_b_touching_floor_while_held_does_not_start_deposit_timer():
    fixture = ClutterFixture()
    fixture.pick_after_return()
    fixture.move(2, [0.4, 0, 0.0545])
    fixture.arm("right", [0.4, 0, 0.0545])
    result = fixture.sample(0.6)
    assert not result.scalar_success()
    assert result.metrics["reward_events"]["second_deposit_since_s"] is None
    assert fixture.deposit_second().scalar_success()


def test_b_containment_uses_full_collision_bounds():
    fixture = ClutterFixture()
    fixture.pick_after_return()
    result = fixture.deposit_second(position=(0.495, 0, 0.0545))
    assert not result.metrics["second_object_in_bin"]
    assert not result.scalar_success()


def test_b_transient_entry_and_velocity_reset_stability_window():
    fixture = ClutterFixture()
    fixture.pick_after_return()
    assert not fixture.deposit_second(0.4).scalar_success()
    fixture.move(2, [0.4, 0, 0.12])
    fixture.sample()
    assert not fixture.deposit_second(0.4).scalar_success()
    dof = int(fixture.model.jnt_dofadr[fixture.evaluator._joints[1]])
    fixture.data.qvel[dof : dof + 6] = [0.1, 0, 0, 0, 0, 0]
    fixture.data.time += fixture.model.opt.timestep
    mujoco.mj_forward(fixture.model, fixture.data)
    fixture.evaluator.after_physics_step(fixture.model, fixture.data)
    result = fixture.evaluator.evaluate_model_data(fixture.model, fixture.data)
    assert result.metrics["reward_events"]["second_deposit_since_s"] is None
    assert not fixture.sample(0.4).scalar_success()
    assert fixture.sample(0.11).scalar_success()


def test_b_deposit_tracks_translated_rotated_bin():
    fixture = ClutterFixture()
    fixture.pick_after_return()
    fixture.model.body_pos[fixture.evaluator._bin] = [-0.4, -0.2, 0.025]
    fixture.model.body_quat[fixture.evaluator._bin] = [np.sqrt(0.5), 0, 0, np.sqrt(0.5)]
    assert fixture.deposit_second(position=(-0.4, -0.2, 0.0545)).scalar_success()


def test_inverted_bin_cannot_support_completion_on_its_outer_bottom():
    fixture = ClutterFixture()
    fixture.pick_after_return()
    fixture.model.body_quat[fixture.evaluator._bin] = [0, 1, 0, 0]
    result = fixture.deposit_second()
    assert not result.scalar_success()
    assert not result.metrics["second_object_in_bin"]


def test_forbidden_a_deposit_precedes_b_success_on_the_same_tick():
    fixture = ClutterFixture()
    fixture.pick_after_return()
    fixture.deposit_second(0.49, position=(0.4, -0.08, 0.0545))
    started = fixture.evaluator._second_deposit_since
    while fixture.data.time + fixture.model.opt.timestep < started + fixture.evaluator.deposit_hold_s:
        fixture.sample()
    fixture.move(1, [0.4, 0.08, 0.0545])
    result = fixture.sample()
    assert not result.scalar_success()
    assert result.scalar_reward() == pytest.approx(0.7)
    assert result.metrics["terminal_reason"] == "first_object_bin_deposit"


@pytest.mark.parametrize("version", [None, "interrupted_clutter_bin_v2", "interrupted_clutter_milestones_v3"])
def test_legacy_replay_is_rejected_instead_of_silently_changing_the_endpoint(version):
    fixture = ClutterFixture()
    metadata = copy.deepcopy(fixture.evaluator._episode)
    if version is None:
        del metadata["interruption"]["reward_version"]
    else:
        metadata["interruption"]["reward_version"] = version
    with pytest.raises(ValueError, match="interrupted_clutter_milestones_v4"):
        fixture.evaluator.prepare_randomization(fixture.model, SimpleNamespace(metadata=metadata, object_states={}))


def test_randomizer_prompt_explicitly_requests_b_bin_deposit():
    randomizer = GrabClutterRandomizer()
    objects = [
        {
            "name": name,
            "joint": f"{name}_joint",
            "category": category,
            "label": category,
            "variant": "fixture",
            "scale_factor": 1.0,
            "is_target": index == 0,
            "x": 0.4,
            "y": 0.1 * index,
            "z": 0.8,
            "qw": 1.0,
            "qz": 0.0,
        }
        for index, (name, category) in enumerate((("target_object", "apple"), ("other_object", "sponge")))
    ]
    box = {
        "x": 0.4,
        "y": 0.5,
        "z": 0.8,
        "qw": 1.0,
        "qz": 0.0,
        "scale_factor": 1.0,
        "visual_style": "low_poly_crate",
        "perimeter_side": "left",
    }
    module = "abc_sim.randomization.tasks.grab_clutter"
    with (
        patch.object(randomizer, "_sample_selections", return_value=(objects, objects[0])),
        patch.object(randomizer, "_sample_target_box", return_value=box),
        patch(f"{module}._grab_clutter_build_xml", return_value="fixture"),
        patch(f"{module}._count_box_apply_scene_transforms", return_value="fixture"),
    ):
        state = randomizer.randomize(None, None, seed=7, request={"interrupted": True})
    interruption = state.metadata["interruption"]
    assert interruption["prompt"] == (
        "Actually, put the apple back where it was, then pick up the sponge and place it in the bin."
    )
    assert interruption["reward_version"] == "interrupted_clutter_milestones_v4"

"""Bounded shell-game timelines, native handover and adversarial selection rewards."""

import xml.etree.ElementTree as ET
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from abc_sim.env import MuJoCoYAMEnv
from abc_sim.randomization.tasks.shell_game import ShellGameRandomizer
from abc_sim.shell_game import (
    CUP_JOINTS,
    CUP_RADIUS,
    CUP_REST_Z,
    MAX_WATCH_SECONDS,
    OBJECT_JOINT,
    WATCH_PROMPT,
    Schedule,
    act_prompt,
    sample_plan,
    validate_plan,
)
from abc_sim.task_eval.shell_game import CLEARANCE_M, DISPLACEMENT_M, ShellGameEvaluator
from abc_sim.task_runtime.shell_game import ShellGameRuntime


class ShellFixture:
    """Use the exact primitive cup/cube bodies with a tiny CPU-only robot."""

    def __init__(self, seed=7, *, initial_time=0.0, request=None):
        source = Path(__file__).parents[1] / "abc_sim/models/yam_shell_game_scene.xml"
        world = ET.parse(source).getroot().find("worldbody")
        bodies = "\n".join(
            ET.tostring(body, encoding="unicode")
            for body in world.findall("body")
            if body.attrib.get("name", "").startswith("shell_")
        )
        self.model = mujoco.MjModel.from_xml_string(
            '<mujoco><compiler angle="radian"/>'
            '<option timestep="0.01" integrator="implicitfast"/>'
            '<worldbody><geom name="table_plane" type="box" pos=".5 0 .70" size=".5 .6 .05"/>'
            '<geom type="plane" size="4 4 .1"/>'
            '<body pos="0 0 1.4"><joint name="robot_joint" type="hinge" axis="0 0 1"/>'
            '<geom type="sphere" size=".01" mass=".1"/></body>'
            '<body name="hand0" mocap="true" pos="2 0 2"><geom name="finger0" type="sphere" size=".01"/></body>'
            '<body name="hand1" mocap="true" pos="-2 0 2"><geom name="finger1" type="sphere" size=".01"/></body>'
            f"{bodies}</worldbody>"
            '<actuator><position joint="robot_joint" kp="40" kv="2"/></actuator></mujoco>'
        )
        self.data = mujoco.MjData(self.model)
        self.data.qpos[0] = 0.3
        self.data.time = initial_time
        request = {"n_cups": 3, "n_swaps": 2} if request is None else request
        self.randomizer = ShellGameRandomizer()
        self.state = self.randomizer.randomize(self.model, self.data, seed=seed, request=request)
        self.plan = self.state.metadata["shell_game"]
        self.schedule = Schedule(self.plan)
        self.runtime = ShellGameRuntime()
        self.runtime.bind(self.model, self.data)
        self.evaluator = ShellGameEvaluator(model=self.model, spec=SimpleNamespace(name="shell_game"))
        episode = self.evaluator.prepare_randomization(self.model, self.state)
        self.runtime.after_reset(self.model, self.data, randomization=self.state, episode=episode)
        self.evaluator.configure_episode(self.model, episode)
        self.evaluator.after_reset(self.model, self.data)
        self.started_at = initial_time
        self.env = object.__new__(MuJoCoYAMEnv)
        self.env.model, self.env.data = self.model, self.data
        self.env._task_runtime = self.runtime
        self.env._task_evaluator = self.evaluator
        self.env._step_evaluator = self.evaluator
        self.env._physics_evaluator = self.evaluator
        self.env._physics_observer = self.evaluator.after_physics_step
        self.env._step_updates = True
        self.env._step_update_interval = 1
        self.env._step_requires_position_refresh = False
        self.env._step_task_eval = None
        self.env._uses_runtime_progress = False
        self.env._control_decimation = 3
        self.env.terminate_on_success = False
        self.env.terminate_on_failure = False
        self.env.max_episode_steps = None
        self.env.cur_step = 0

    def watch(self):
        times = [float(self.data.time)]
        while self.runtime.watch_phase_active(self.data):
            self.data.ctrl[:] = -1.0
            self.env.advance_physics(1)
            times.append(float(self.data.time))
            assert self.evaluator.evaluate_model_data(self.model, self.data).scalar_reward() == 0.0
        return np.asarray(times)

    def act_state(self):
        """Set a synthetic completed timeline for targeted evaluator negatives."""
        self.data.time = self.evaluator._watch_until
        self.runtime.after_step(self.model, self.data)
        assert not self.runtime.watch_phase_active(self.data)

    def cup(self, index):
        adr = int(self.model.joint(CUP_JOINTS[index]).qposadr[0])
        return self.data.qpos[adr : adr + 7]

    def sample(self):
        self.data.time += self.model.opt.timestep
        self.evaluator.after_physics_step(self.model, self.data)
        return self.evaluator.evaluate_model_data(self.model, self.data)


@pytest.fixture
def game():
    fixture = ShellFixture()
    fixture.act_state()
    return fixture


def test_default_plans_preserve_reveal_all_swaps_and_final_hidden_cube():
    seen_counts = set()
    for seed in range(60):
        plan = sample_plan(seed)
        assert plan == sample_plan(seed)
        seen_counts.add(plan["n_cups"])
        schedule = Schedule(plan)
        assert schedule.duration <= MAX_WATCH_SECONDS
        initial, visible_cube = schedule.poses(0)
        assert np.linalg.norm(initial[schedule.hider, :2] - visible_cube[:2]) > CUP_RADIUS
        for time in np.linspace(0, schedule.duration, 70):
            cups, _ = schedule.poses(float(time))
            distances = np.linalg.norm(cups[:, None, :2] - cups[None, :, :2], axis=2)
            distances += np.eye(len(cups))
            assert distances.min() > 2 * CUP_RADIUS + 0.01
        final, hidden_cube = schedule.poses(schedule.duration)
        np.testing.assert_allclose(final[schedule.hider, :2], hidden_cube[:2])
        np.testing.assert_allclose(hidden_cube[:2], plan["slots"][plan["final_slot"] - 1])
    assert seen_counts == {3, 4, 5}


@pytest.mark.parametrize(
    "reset_options",
    [
        {"n_swaps": 0},
        {"n_swaps": 9},
        {"start_slot": 0},
        {"pairs": [[1, 1], [1, 2]]},
        {"swap_s": [0.01, 2.0]},
        {"swap_s": [0.8, np.inf]},
        {"stall_s": [-1, 1]},
        {"cup_color": "red", "object_color": "red"},
        {"cup_color": "unknown"},
    ],
)
def test_reset_rejects_unobservable_or_unbounded_plan(reset_options):
    with pytest.raises(ValueError):
        sample_plan(0, reset_options)


@pytest.mark.parametrize("field", ["segments", "final_slot", "watch_seconds", "slots"])
def test_recording_validation_precedes_reset_mutation(game, field):
    state = deepcopy(game.state)
    plan = state.metadata["shell_game"]
    if field == "segments":
        plan[field] = plan[field][1:]
    elif field == "final_slot":
        plan[field] = plan[field] % plan["n_cups"] + 1
    elif field == "watch_seconds":
        plan[field] += 1.0
    else:
        plan[field][0][0] = np.nan
    before = game.data.qpos.copy()
    with pytest.raises(ValueError):
        game.evaluator.prepare_randomization(game.model, state)
    np.testing.assert_array_equal(game.data.qpos, before)


def test_randomizer_rejects_recording_pose_drift_before_physics_mutation(game):
    state = deepcopy(game.state)
    state.object_states[CUP_JOINTS[0]]["pos"][0] += 0.05
    before = game.data.qpos.copy()
    with pytest.raises(ValueError, match="initial reveal"):
        game.randomizer.apply(game.model, game.data, state)
    np.testing.assert_array_equal(game.data.qpos, before)


def test_sampled_object_quaternions_have_independent_storage(game):
    game.state.object_states[CUP_JOINTS[0]]["quat"][0] = 0.5
    assert game.state.object_states[CUP_JOINTS[1]]["quat"][0] == 1.0
    state = game.randomizer.randomize(game.model, game.data, seed=7)
    assert state.object_states[CUP_JOINTS[0]]["quat"][0] == 1.0


def test_native_watch_holds_robot_and_hands_over_once_with_fresh_final_pose():
    game = ShellFixture(initial_time=23.0)
    assert game.runtime.observation_prompt() == WATCH_PROMPT
    assert game.runtime.watch_phase_remaining_s(game.data) == pytest.approx(game.schedule.duration)
    times = game.watch()
    assert times[0] == 23.0
    assert np.all(np.diff(times) > 0)
    assert times[-1] - 23.0 >= game.schedule.duration - 1e-9
    assert times[-1] - 23.0 < game.schedule.duration + game.model.opt.timestep
    assert game.runtime.watch_phase_remaining_s(game.data) == 0.0
    assert game.runtime.observation_prompt() == act_prompt(game.plan)
    np.testing.assert_allclose(game.data.ctrl, [0.3], atol=1e-12)
    np.testing.assert_allclose(game.data.qpos[0], 0.3, atol=1e-12)
    final, _ = game.schedule.poses(game.schedule.duration)
    for index in range(game.plan["n_cups"]):
        np.testing.assert_allclose(game.cup(index)[:3], final[index])
        np.testing.assert_allclose(game.data.body(f"shell_cup_{index}").xpos, final[index])
    assert not game.sample().metrics["ever_failed"][0]
    target = game.schedule.hider
    game.cup(target)[2] += 0.08
    game.runtime.after_step(game.model, game.data)
    assert game.cup(target)[2] > CUP_REST_Z + 0.07
    game.data.ctrl[:] = 0.4
    game.runtime.before_step(game.model, game.data)
    np.testing.assert_array_equal(game.data.ctrl, [0.4])
    for warning in (
        mujoco.mjtWarning.mjWARN_BADQPOS,
        mujoco.mjtWarning.mjWARN_BADQVEL,
        mujoco.mjtWarning.mjWARN_BADQACC,
    ):
        assert game.data.warning[warning].number == 0


def test_longest_admitted_watch_finishes_within_capture_bound():
    game = ShellFixture(request={"n_cups": 5, "n_swaps": 8})
    plan = deepcopy(game.plan)
    for segment in plan["segments"]:
        name = segment[0]
        segment[1] = (
            1.5
            if name == "show"
            else 1.8
            if name == "cover"
            else 1.2
            if name == "align"
            else 3.0
            if name.startswith("swap")
            else 1.0
        )
    plan["watch_seconds"] = sum(segment[1] for segment in plan["segments"])
    assert validate_plan(plan)["watch_seconds"] == pytest.approx(37.5)
    game.state.metadata["shell_game"] = plan
    game.runtime.after_reset(game.model, game.data, randomization=game.state)
    game.evaluator.configure_episode(game.model, plan)
    game.evaluator.after_reset(game.model, game.data)
    times = game.watch()
    assert 37.5 - 1e-8 <= times[-1] < 38.0


def test_lateral_sweep_of_all_cups_is_terminal_failure(game):
    for index in range(game.plan["n_cups"]):
        game.cup(index)[0] += 0.08
    result = game.sample()
    assert result.scalar_reward() == 0
    assert not result.scalar_success()
    assert result.metrics["ever_failed"][0]
    assert result.metrics["task_terminated"]
    _, info = game.env._task_step_info()
    terminated, _ = game.env._episode_status(info)
    assert terminated  # unconditional even when terminate_on_failure is disabled


@pytest.mark.parametrize("movement", ["horizontal", "lift", "tilt"])
def test_wrong_selection_stays_failed_after_correct_lift(game, movement):
    target = game.schedule.hider
    wrong = (target + 1) % game.plan["n_cups"]
    if movement == "horizontal":
        game.cup(wrong)[0] += DISPLACEMENT_M + 1e-4
    elif movement == "lift":
        game.cup(wrong)[2] += 0.03
    else:
        game.cup(wrong)[3:] = [np.cos(0.5), np.sin(0.5), 0, 0]
    result = game.sample()
    assert result.metrics["task_terminated"]
    assert result.metrics["chosen_slot"][0] != game.plan["final_slot"]
    game.cup(target)[2] += 0.08
    later = game.sample()
    assert later is result
    assert later.scalar_reward() == 0.0
    assert not later.metrics["ever_success"][0]


def test_target_slide_or_tilt_without_clear_lift_cannot_succeed(game):
    target = game.schedule.hider
    game.cup(target)[0] += 0.08
    assert not game.sample().scalar_success()
    game.cup(target)[3:] = [np.cos(0.5), np.sin(0.5), 0, 0]
    assert not game.sample().scalar_success()
    assert not game.evaluator._failed


def test_correct_lift_requires_clearance_and_cube_on_table(game):
    target = game.schedule.hider
    game.cup(target)[2] += CLEARANCE_M - 1e-4
    assert game.sample().scalar_reward() == 0.0
    game.cup(target)[2] += 0.01
    obj = int(game.model.joint(OBJECT_JOINT).qposadr[0])
    game.data.qpos[obj + 2] += 0.1
    assert game.sample().scalar_reward() == 0.0
    game.data.qpos[obj + 2] -= 0.1
    result = game.sample()
    assert result.scalar_success()
    assert result.metrics["chosen_slot"][0] == game.plan["final_slot"]
    assert result.metrics["task_terminated"]
    assert result.metrics["terminal_reason"] == "correct_cup_lifted"


def test_correct_terminal_lift_is_not_reversed_by_later_setdown_or_movement(game):
    target = game.schedule.hider
    game.cup(target)[2] += 0.08
    result = game.sample()
    assert result.scalar_success()
    assert result.metrics["task_terminated"]
    game.cup(target)[2] = CUP_REST_Z
    assert game.sample() is result
    game.cup((target + 1) % game.plan["n_cups"])[0] += 0.08
    later = game.sample()
    assert later is result
    assert later.scalar_reward() == 1.0
    assert not later.metrics["ever_failed"][0]


def test_simultaneous_wrong_move_overrides_target_lift(game):
    game.cup(game.schedule.hider)[2] += 0.08
    game.cup((game.schedule.hider + 1) % game.plan["n_cups"])[0] += 0.08
    result = game.sample()
    assert result.scalar_reward() == 0.0
    assert result.metrics["task_terminated"]
    assert not result.metrics["ever_success"][0]


def test_tilted_target_rim_must_clear_the_cube(game):
    target = game.schedule.hider
    game.cup(target)[3:] = [np.cos(0.2), np.sin(0.2), 0, 0]
    game.cup(target)[2] += CLEARANCE_M + 0.001
    assert game.sample().scalar_reward() == 0.0
    game.cup(target)[2] += 0.03
    assert game.sample().scalar_reward() == 1.0


def test_incidental_contact_and_subthreshold_movement_are_not_selection(game):
    # Contact records alone are intentionally not a choice; displacement is
    # measured against handover, so repeated small nudges cannot reset the origin.
    wrong = (game.schedule.hider + 1) % game.plan["n_cups"]
    game.cup(wrong)[0] += DISPLACEMENT_M / 3
    assert not game.sample().metrics["task_terminated"]
    assert game.evaluator._chosen == -1
    game.cup(wrong)[0] += DISPLACEMENT_M / 3
    assert not game.sample().metrics["task_terminated"]
    game.cup(wrong)[0] += DISPLACEMENT_M / 2
    assert game.sample().metrics["task_terminated"]


def test_simultaneous_contact_without_selection_is_incidental(game):
    target, wrong = game.schedule.hider, (game.schedule.hider + 1) % game.plan["n_cups"]
    for hand, cup in enumerate((target, wrong)):
        game.data.mocap_pos[hand] = game.cup(cup)[:3] + [CUP_RADIUS + 0.008, 0, 0.045]
    mujoco.mj_forward(game.model, game.data)
    contacted = {
        int(geom) for contact in game.data.contact[: game.data.ncon] for geom in (contact.geom1, contact.geom2)
    }
    assert {game.model.geom(f"finger{index}").id for index in range(2)} <= contacted
    result = game.sample()
    assert result.scalar_reward() == 0.0
    assert result.metrics["chosen_slot"][0] == -1
    assert not result.metrics["task_terminated"]


def test_native_substep_wrong_selection_cannot_disappear_at_control_boundary(game):
    wrong = (game.schedule.hider + 1) % game.plan["n_cups"]
    observed = []

    def transient_observer(model, data):
        if not observed:
            game.cup(wrong)[0] += 0.08
        game.evaluator.after_physics_step(model, data)
        if not observed:
            game.cup(wrong)[0] -= 0.08
        observed.append(float(data.time))

    game.env._physics_observer = transient_observer
    game.env.advance_physics(3)
    assert len(observed) == 3
    assert game.env._step_task_eval.metrics["task_terminated"]
    assert game.env._step_task_eval.scalar_reward() == 0.0


def test_recorded_plan_restarts_at_initial_reveal_without_mutating_saved_identity(game):
    retained = game.runtime.retained_randomization()
    retained.metadata["shell_game"]["final_slot"] = -1
    assert game.runtime.retained_randomization().metadata["shell_game"] == game.plan
    game.data.time = 100.0
    episode = game.evaluator.prepare_randomization(game.model, game.state)
    game.runtime.after_reset(game.model, game.data, randomization=game.state, episode=episode)
    initial, cube = game.schedule.poses(0.0)
    for index in range(game.plan["n_cups"]):
        np.testing.assert_array_equal(game.cup(index)[:3], initial[index])
    np.testing.assert_allclose(game.data.body("shell_object").xpos, cube)
    assert game.runtime.watch_phase_active(game.data)
    assert game.runtime.observation_prompt() == WATCH_PROMPT
    assert game.runtime.watch_phase_remaining_s(game.data) == pytest.approx(game.schedule.duration)


def test_qpos_only_scoring_and_nonfinite_pose_fail_loudly(game):
    with pytest.raises(ValueError, match="timeline"):
        game.evaluator.evaluate_qpos_batch(game.data.qpos[None])
    game.cup(game.schedule.hider)[0] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        game.sample()

"""Shell game: plan/schedule consistency, the scripted watch phase, scoring, replay and a physical lift."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from abc_sim import make_env
from abc_sim.shell_game import CUP_RADIUS, TABLE_Z, WATCH_PROMPT, Schedule, act_prompt, sample_plan, watch
from abc_sim.task_specs import get_task_spec


@pytest.fixture(scope="module")
def env():
    env = make_env("shell_game", render_cameras=False)
    yield env
    env.close()


def start(env, seed, **request):
    obs, info = env.reset(seed=seed, options={"randomization": request} if request else None)
    return obs, info["randomization"].metadata["shell_game"]


def cup_on_slot(env, plan, slot):
    ys = [env.data.body(f"shell_cup_{k}").xpos[1] for k in range(plan["n_cups"])]
    return int(np.argsort(-np.array(ys))[slot - 1])  # slot 1 is leftmost in the top image = largest y


def teleport_lift(env, hold, cup, height=0.08, steps=30):
    adr, dof = env.model.joint(f"shell_cup_{cup}_joint").qposadr[0], env.model.joint(f"shell_cup_{cup}_joint").dofadr[0]
    for i in range(steps):
        env.data.qpos[adr + 2] = TABLE_Z + 0.001 + height * min(1.0, i / 15)
        env.data.qvel[dof : dof + 6] = 0
        out = env.step(hold, render_obs=False)
        if out[2]:
            break
    return out


def test_plan_and_schedule():
    counts = set()
    for seed in range(200):
        plan = sample_plan(seed)
        schedule, slot = Schedule(plan), plan["start_slot"]
        for a, b in plan["pairs"]:
            slot = b if slot == a else a if slot == b else slot
        assert slot == plan["final_slot"] and 2 <= len(plan["pairs"]) <= 8
        counts.add(plan["n_cups"])
        for t in np.linspace(0, schedule.duration, 200):
            cups, _ = schedule.poses(t)
            gap = np.linalg.norm(cups[:, None, :2] - cups[None, :, :2], axis=2) + np.eye(len(cups))
            assert gap.min() > 2 * CUP_RADIUS + 0.01 and 0.34 < cups[:, 0].min() and abs(cups[:, 1]).max() < 0.6
        cups, cube = schedule.poses(schedule.duration)
        assert np.allclose(sorted(cups[:, 1]), sorted(s[1] for s in plan["slots"]))
        assert np.allclose(cube[:2], plan["slots"][plan["final_slot"] - 1])  # the cube ends under the final slot
    assert counts == {3, 4, 5}
    assert sample_plan(7) == sample_plan(7)
    fixed = sample_plan(0, {"n_cups": 3, "start_slot": 1, "pairs": [[1, 2], [2, 3]]})
    assert (fixed["n_cups"], fixed["final_slot"]) == (3, 3)
    with pytest.raises(ValueError):
        sample_plan(0, {"cups": 3})


def test_watch_phase_ignores_actions_then_hands_over(env):
    obs, plan = start(env, 3)
    assert get_task_spec("shell game").env_task == "shell_game" and obs["prompt"] == WATCH_PROMPT
    state0, moved = obs["state"].copy(), 0.0
    while env.task_runtime_debug_state()["phase"] == "watch":
        before = np.array([env.data.body(f"shell_cup_{k}").xpos.copy() for k in range(plan["n_cups"])])
        obs, reward, terminated, truncated, info = env.step(np.zeros(14, dtype=np.float32), render_obs=True)
        moved = max(moved, float(np.abs(env.data.body("shell_cup_0").xpos - before[0]).max()))
        assert reward == 0.0 and not terminated and not info["task_failed"]
    assert abs(env.data.time - plan["watch_seconds"]) < 0.05 and moved > 0
    assert np.abs(obs["state"] - state0).max() < 5e-3  # the arms held their pose against zero actions
    assert obs["prompt"] == act_prompt(plan)
    target = cup_on_slot(env, plan, plan["final_slot"])
    assert target == plan["start_slot"] - 1 == env.task_runtime_debug_state()["target_cup"]
    assert np.linalg.norm(env.data.body("shell_object").xpos[:2] - env.data.body(f"shell_cup_{target}").xpos[:2]) < 1e-3
    resting = env.data.qpos[16:].copy()
    for _ in range(60):  # free bodies now: nothing drifts while the arms hold still
        _, reward, terminated, _, info = env.step(obs["state"], render_obs=False)
    assert np.abs(env.data.qpos[16:] - resting).max() < 2e-3 and reward == 0.0 and not terminated
    assert info["task_eval"]["chosen_slot"] == -1


@pytest.mark.parametrize("seed", [3, 7, 11])
def test_scoring(env, seed):
    obs, plan = start(env, seed)
    hold = watch(env)[-1]["state"]
    _, reward, terminated, _, info = teleport_lift(env, hold, cup_on_slot(env, plan, plan["final_slot"]))
    result = info["task_eval"]
    assert reward == 1.0 and info["task_success"] and result["ever_success"] and not result["ever_failed"]
    assert result["chosen_slot"] == result["target_slot"] == plan["final_slot"]

    obs, plan = start(env, seed)
    hold = watch(env)[-1]["state"]
    wrong = plan["final_slot"] % plan["n_cups"] + 1
    _, reward, terminated, _, info = teleport_lift(env, hold, cup_on_slot(env, plan, wrong))
    assert reward == 0.0 and terminated and info["task_failed"] and info["task_eval"]["chosen_slot"] == wrong
    _, reward, _, _, info = teleport_lift(env, hold, cup_on_slot(env, plan, plan["final_slot"]))
    assert reward == 0.0 and not info["task_success"]  # a wrong first lift stays a failure


def test_replay_reproduces_the_episode(env):
    _, plan = start(env, 5, n_cups=4, n_swaps=3)
    assert plan["n_cups"] == 4 and len(plan["pairs"]) == 3
    saved, restorer = env._last_randomization, env._episode_restorer
    hold = watch(env)[-1]["state"]
    final = env.data.qpos[16:].copy()
    start(env, 6)
    restorer.apply(env.model, env.data, saved)
    assert env.task_runtime_debug_state()["phase"] == "watch" and env.get_obs()["prompt"] == WATCH_PROMPT
    watch(env, hold)
    assert np.abs(env.data.qpos[16:] - final).max() < 1e-6


def solve_ik(model, data, arm, position, guess):
    """Joint angles putting the grasp site at ``position`` with its approach axis pointing down (yaw free)."""
    scratch = mujoco.MjData(model)
    mujoco.mj_copyData(scratch, model, data)
    joints = [model.joint(f"{arm}_joint{i}").id for i in range(1, 7)]
    qpos, dof, site = model.jnt_qposadr[joints], model.jnt_dofadr[joints], model.site(arm + "_grasp_site").id
    best = (np.inf, None)
    seeds = ([0, 1.2, 1.2, 0, 0, 0], [0, 1.6, 1.0, -0.6, 0, 0], [0, 0.8, 1.4, 0.6, 0, 0], [0.5, 1.4, 1.2, -0.3, 0.3, 0], [-0.5, 1.4, 1.2, -0.3, -0.3, 0])
    for seed in (guess, *seeds):
        scratch.qpos[qpos] = seed
        for _ in range(300):
            mujoco.mj_kinematics(model, scratch)
            mujoco.mj_comPos(model, scratch)
            pose = scratch.site(site)
            error = np.r_[position - pose.xpos, np.cross(pose.xmat.reshape(3, 3)[:, 2], [0, 0, -1.0])]
            if np.linalg.norm(error) < 1e-4:
                return scratch.qpos[qpos].copy()
            jac_p, jac_r = np.zeros((3, model.nv)), np.zeros((3, model.nv))
            mujoco.mj_jacSite(model, scratch, jac_p, jac_r, site)
            jac = np.vstack([jac_p[:, dof], jac_r[:, dof]])
            step = 0.5 * jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), error)
            scratch.qpos[qpos] = np.clip(scratch.qpos[qpos] + step, model.jnt_range[joints, 0], model.jnt_range[joints, 1])
        best = min(best, (float(np.linalg.norm(error)), scratch.qpos[qpos].copy()), key=lambda c: c[0])
    return best[1]


@pytest.mark.parametrize("seed", [0, 2])
def test_gripper_can_lift_the_target_cup(env, seed):
    """A top-down grasp through the policy action interface uncovers the cube without disturbing the neighbours."""
    obs, plan = start(env, seed)
    state = watch(env)[-1]["state"].astype(np.float64)
    xy = env.data.body(f"shell_cup_{cup_on_slot(env, plan, plan['final_slot'])}").xpos[:2].copy()
    arm, off = ("left", 0) if xy[1] > 0 else ("right", 7)
    guess = state[off : off + 6].copy()
    for z, grip, steps in [(0.2, 1.0, 60), (0.055, 1.0, 45), (0.055, 0.0, 25), (0.2, 0.0, 60), (0.2, 0.0, 30)]:
        goal = solve_ik(env.model, env.data, arm, np.array([xy[0], xy[1], TABLE_Z + z]), guess)
        begin, grip0 = state[off : off + 6].copy(), state[off + 6]
        for i in range(steps):
            s = (i + 1) / steps
            state[off : off + 6], state[off + 6] = begin + (goal - begin) * s, grip0 + (grip - grip0) * min(1.0, 2 * s)
            _, reward, terminated, _, info = env.step(state.astype(np.float32), render_obs=False)
            assert not terminated, info["task_eval"]
        guess = goal
    assert reward == 1.0 and info["task_eval"]["chosen_slot"] == plan["final_slot"] and not info["task_eval"]["ever_failed"]

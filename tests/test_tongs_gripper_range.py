"""Policy gripper openings follow the compiled actuator travel for each hand."""

import sys
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

CASES = [
    (
        "linear",
        ((0.0, 0.0475), (0.0, 0.0475)),
        ((0.0, 0.011875, 0.02375, 0.035625, 0.0475),) * 2,
    ),
    (
        "crank",
        ((0.0, 0.039574), (0.0, 0.039574)),
        ((0.0, 0.0098935, 0.019787, 0.0296805, 0.039574),) * 2,
    ),
    (
        "mixed-offset",
        ((-0.01, 0.0375), (0.005, 0.044574)),
        (
            (-0.01, 0.001875, 0.01375, 0.025625, 0.0375),
            (0.005, 0.0148935, 0.024787, 0.0346805, 0.044574),
        ),
    ),
]


def _task(bounds):
    spec = mujoco.MjSpec()
    free = spec.worldbody.add_body()
    free.add_freejoint()
    free.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01, 0, 0], mass=0.1)
    for name, limits in (
        ("left_joint1", (-2.0, 2.0)),
        ("left_gripper", bounds[0]),
        ("right_joint1", (-2.0, 2.0)),
        ("right_gripper", bounds[1]),
    ):
        body = spec.worldbody.add_body()
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01, 0, 0], mass=0.1)
        body.add_joint(name=name, type=mujoco.mjtJoint.mjJNT_SLIDE)
        spec.add_actuator(
            name=name,
            target=name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            ctrlrange=limits,
            ctrllimited=True,
        )
    model = spec.compile()
    result = SimpleNamespace(reward=np.array([0.0]))
    return SimpleNamespace(
        model=model,
        data=mujoco.MjData(model),
        action_names=[model.actuator(i).name for i in range(model.nu)],
        action_low=model.actuator_ctrlrange[:, 0].copy(),
        action_high=model.actuator_ctrlrange[:, 1].copy(),
        _jq=[model.jnt_qposadr[j] for j in model.actuator_trnid[:, 0]],
        evaluator=SimpleNamespace(evaluate_model_data=lambda model, data: result),
    )


@pytest.fixture(params=CASES, ids=lambda case: case[0])
def env(request, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "plugins"))
    import abc_tongs_tasks
    from abc_tongs_tasks import TongsAbcEnv

    _, bounds, positions = request.param
    monkeypatch.setattr(
        abc_tongs_tasks, "_strict_tongs_grasp", lambda evaluator, hold_steps: evaluator
    )
    env = TongsAbcEnv.__new__(TongsAbcEnv)
    env.mode = "pp"
    env.task = _task(bounds)
    env.task_kwargs = {}
    env.fixed_prompt = "test gripper opening"
    env._scatter = lambda seed: None
    env._finish_build(11)
    return env, np.asarray(bounds), positions


@pytest.mark.parametrize(
    "index", range(5), ids=["closed", "quarter", "half", "three-quarters", "open"]
)
def test_policy_openings_convert_to_physical_travel_and_back(env, index):
    env, _, positions = env
    opening = index / 4
    action = np.array([0.2, opening, -0.3, 1 - opening])
    expected = [0.2, positions[0][index], -0.3, positions[1][4 - index]]
    np.testing.assert_allclose(env._ctrl(action), expected, atol=1e-15)
    env.data.qpos[env._jq] = expected
    np.testing.assert_allclose(env.get_state(), action, atol=1e-15)
    np.testing.assert_array_equal(action, [0.2, opening, -0.3, 1 - opening])


def test_native_action_clipping_and_unclipped_state_are_preserved(env):
    env, bounds, _ = env
    np.testing.assert_allclose(
        env._ctrl([3, -1, -3, 2]), [2, bounds[0, 0], -2, bounds[1, 1]]
    )
    env.data.qpos[env._jq] = [
        0.2,
        bounds[0, 0] - np.diff(bounds[0])[0] / 4,
        -0.3,
        bounds[1, 1] + np.diff(bounds[1])[0] / 4,
    ]
    np.testing.assert_allclose(env.get_state(), [0.2, -0.25, -0.3, 1.25], atol=1e-15)
    with pytest.raises(ValueError, match="action must have 4 entries"):
        env._ctrl([0.0, 1.0])


def test_rebuilding_refreshes_bounds_without_changing_home_state_or_targets(env):
    env, _, _ = env
    env.task = _task(((0.002, 0.012), (-0.004, 0.016)))
    env.data.qpos[env.task._jq] = [0.1, 0.0045, -0.2, 0.011]
    env.data.ctrl[:] = [0.3, 0.007, -0.4, 0.006]
    qpos, ctrl = env.data.qpos.copy(), env.data.ctrl.copy()
    env._finish_build(23)
    assert env.seed == 23
    np.testing.assert_allclose(
        env._ctrl([0.1, 0.25, -0.2, 0.75]), [0.1, 0.0045, -0.2, 0.011]
    )
    np.testing.assert_allclose(env.get_state(), [0.1, 0.25, -0.2, 0.75])
    np.testing.assert_array_equal(env.data.qpos, qpos)
    np.testing.assert_array_equal(env.data.ctrl, ctrl)


@pytest.mark.parametrize("field", ["action_low", "action_high"])
def test_stale_package_bounds_fail_during_build(env, field):
    env, _, _ = env
    getattr(env.task, field)[env._grip[0]] += 0.001
    with pytest.raises(ValueError, match="gripper action bounds.*compiled"):
        env._finish_build(23)


@pytest.fixture
def native_task(env, monkeypatch):
    from abc_sim import config
    from abc_tongs_tasks import recep

    env, bounds, positions = env
    pack_task = env.task

    class Evaluator:
        def __init__(self, **kwargs):
            pass

        def _bind(self, model):
            pass

        def after_reset(self, model, data):
            pass

        def evaluate_model_data(self, model, data):
            return SimpleNamespace(reward=np.array([0.0]))

    class BreadTask:
        def _setup_gripper(self, model):
            pass

        def _obs(self):
            return self.data.qpos[self._jq].copy()

    modules = {
        "bread_env_v3": SimpleNamespace(BE=object),
        "bread_env_v4": SimpleNamespace(),
        "bread_reward": SimpleNamespace(BreadTongsEvaluator=Evaluator),
        "bread_tasks": SimpleNamespace(BreadTask=BreadTask, SETTLE_STEPS=0),
        "pick_env": SimpleNamespace(PickEnv=object),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(recep, "_CACHE", {})
    monkeypatch.setattr(recep, "_evaluator_class", lambda module: Evaluator)
    env_cls, _, task_cls = recep.classes()

    def init_scene(self, **kwargs):
        self.model, self.data = pack_task.model, pack_task.data
        self.params = {
            "pick_place": {
                "targets": [],
                "distractors": [],
                "dest": "bag",
                "receptacle": {},
                "n_targets": 0,
            }
        }

    monkeypatch.setattr(env_cls, "__init__", init_scene)
    monkeypatch.setattr(env_cls, "goal_half", lambda self: np.ones(3), raising=False)
    robots = {
        "left": SimpleNamespace(init_q=[0.1, 0, 0, 0, 0, 0, 1.0]),
        "right": SimpleNamespace(init_q=[-0.2, 0, 0, 0, 0, 0, 1.0]),
    }
    monkeypatch.setattr(
        config, "get_i2rt_sim_config", lambda: SimpleNamespace(robots=robots)
    )
    task = task_cls.__new__(task_cls)
    task.seed, task.robot, task.env_kw, task.eval_kw = 11, "test", {}, {}
    env.task = task
    return env, robots, bounds, positions


@pytest.mark.parametrize("index", range(5))
def test_native_task_reset_uses_normalized_home_openings(native_task, index):
    env, robots, _, positions = native_task
    robots["left"].init_q[6] = index / 4
    robots["right"].init_q[6] = 1 - index / 4
    expected = [0.1, positions[0][index], -0.2, positions[1][4 - index]]
    for seed in (23, 24):
        observation = env.task.reset(seed=seed)
        env._finish_build(seed)
        np.testing.assert_allclose(observation, expected)
        np.testing.assert_allclose(env.data.ctrl, expected)
        np.testing.assert_allclose(
            env.get_state(), [0.1, index / 4, -0.2, 1 - index / 4]
        )
        np.testing.assert_allclose(env._ctrl(env.get_state()), expected)
        np.testing.assert_array_equal(env.data.qvel, 0)


def test_native_task_reset_still_rejects_invalid_home_openings(native_task):
    env, robots, _, _ = native_task
    robots["left"].init_q[6] = 1.25
    with pytest.raises(ValueError, match="ABC home pose must lie within"):
        env.task.reset(seed=23)

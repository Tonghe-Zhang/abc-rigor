"""Cap resets reject invalid physics before admitting an episode."""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from abc_sim.randomization.core import RandomizationSamplingError


@pytest.fixture
def cap_reset(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "plugins"))
    monkeypatch.delenv("DEPLOY_INIT_Q", raising=False)
    import abc_cap_tasks as cap
    from abc_sim import layout

    bodies, actuators = [], []
    for index in range(14):
        kind, bounds = ("slide", "0 .05") if index in (6, 13) else ("hinge", "-3 3")
        bodies.append(f'<body><joint name="j{index}" type="{kind}"/><geom size=".01"/></body>')
        actuators.append(f'<position joint="j{index}" ctrlrange="{bounds}"/>')
    model = mujoco.MjModel.from_xml_string(
        f"""
        <mujoco>
          <option gravity="0 0 0"/>
          <default><geom contype="0" conaffinity="0"/></default>
          <worldbody>
            <body name="container" pos="1 2 3"><freejoint/><geom size=".02"/></body>
            {"".join(bodies)}
          </worldbody>
          <actuator>
            {"".join(actuators)}
            <general joint="j0" dyntype="filter" dynprm=".1" gainprm="0"/>
          </actuator>
        </mujoco>
        """
    )
    scene = {
        "model": model,
        "R": {
            "qpos0": model.qpos0.copy(),
            "ctrl": np.zeros((1, model.nu)),
            "joint_offset": np.zeros(14),
            "grip_idx": np.array([6, 13]),
            "grip_scale": 0.0475,
            "actuator_ids": np.arange(14),
            "act_bias": np.zeros(14),
        },
    }
    calls = SimpleNamespace(scatter=[], evaluator=[], data=None)
    container = {
        "bid": model.body("container").id,
        "family": "paint_jar",
        "colour": "teal",
        "lid_word": "lid",
    }
    monkeypatch.setattr(cap, "build", lambda *args, **kwargs: scene)
    monkeypatch.setattr(cap, "containers", lambda _: [container])
    monkeypatch.setattr(cap, "_hide_legacy_wrist_visuals", lambda _: None)
    monkeypatch.setattr(cap.CapAbcEnv, "POLICY_CAMERAS", {})
    monkeypatch.setattr(cap.abc_hw, "resolve_variant", lambda *args: None)

    def evaluator(*args):
        calls.evaluator.append(args)
        return SimpleNamespace(after_reset=lambda *args: None)

    monkeypatch.setattr(cap, "CapEvaluator", evaluator)

    def make_env(*, scatter_effect=None, scatter_result=None, layout_mode="scatter", fixture=None):
        def scatter(m, d, rng, **kwargs):
            calls.data = d
            calls.scatter.append(rng.bit_generator.state)
            if scatter_effect is not None:
                scatter_effect(d)
            if scatter_result is not None:
                return scatter_result
            return {
                "moved": True,
                "attempts": 1,
                "drift": 0.0,
                "groups": [],
                "kept_shifted": [],
            }

        monkeypatch.setattr(layout, "scatter", scatter)
        return cap.CapAbcEnv(
            seed=15838,
            task_kwargs={"fixture": fixture, "p_fixture": 1.0, "layout": layout_mode},
        )

    return SimpleNamespace(make_env=make_env, calls=calls, cap=cap, scene=scene)


@pytest.mark.parametrize(
    "warning_name",
    [
        "mjWARN_INERTIA",
        "mjWARN_BADQPOS",
        "mjWARN_BADQVEL",
        "mjWARN_BADQACC",
        "mjWARN_BADCTRL",
    ],
)
def test_reset_rejects_numerical_warning_from_scatter(cap_reset, warning_name):
    kind = getattr(mujoco.mjtWarning, warning_name)

    def warn(data):
        data.warning[kind].number = 2
        data.warning[kind].lastinfo = 111

    with pytest.raises(RandomizationSamplingError) as caught:
        cap_reset.make_env(scatter_effect=warn)

    message = str(caught.value)
    assert "open_cap seed 15838: reset scatter" in message
    assert warning_name in message and "count=2" in message and "lastinfo=111" in message
    assert cap_reset.calls.data.warning[kind].number == 2
    assert cap_reset.calls.evaluator == []


@pytest.mark.parametrize(
    "field",
    [
        "time",
        "qpos",
        "qvel",
        "qacc",
        "act",
        "act_dot",
        "ctrl",
        "qacc_warmstart",
        "qfrc_applied",
        "xfrc_applied",
    ],
)
def test_reset_rejects_nonfinite_dynamic_state_from_scatter(cap_reset, field):
    def corrupt(data):
        if field == "time":
            data.time = np.nan
        else:
            getattr(data, field).flat[0] = np.nan

    with pytest.raises(RandomizationSamplingError, match="reset scatter.*nonfinite"):
        cap_reset.make_env(scatter_effect=corrupt)

    assert np.isnan(np.asarray(getattr(cap_reset.calls.data, field)).flat[0])
    assert cap_reset.calls.evaluator == []


@pytest.mark.parametrize("moved", [False, True])
def test_reset_rejects_scatter_fallback_even_when_kept_groups_moved(cap_reset, moved):
    result = {
        "moved": moved,
        "attempts": 12,
        "reason": "unsettled drift 0.042",
        "groups": [],
        "kept_shifted": [{"names": ["fixture"], "shift": [0.1, 0]}] if moved else [],
    }
    with pytest.raises(RandomizationSamplingError) as caught:
        cap_reset.make_env(scatter_result=result)

    message = str(caught.value)
    assert "open_cap seed 15838: reset scatter retained an unvalidated layout" in message
    assert "12 attempts" in message and "unsettled drift 0.042" in message
    assert f"moved={moved}" in message
    assert cap_reset.calls.evaluator == []


@pytest.mark.parametrize("layout_mode", ["scatter", "package"])
def test_reset_rejects_home_forward_warning_before_layout_or_evaluator(cap_reset, monkeypatch, layout_mode):
    forward = mujoco.mj_forward
    seen = []

    def warn(model, data):
        forward(model, data)
        data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number = 1
        data.warning[mujoco.mjtWarning.mjWARN_BADQACC].lastinfo = 7
        seen.append(data)

    monkeypatch.setattr(mujoco, "mj_forward", warn)
    with pytest.raises(RandomizationSamplingError, match="reset home forward.*mjWARN_BADQACC"):
        cap_reset.make_env(layout_mode=layout_mode)

    assert len(seen) == 1
    assert cap_reset.calls.scatter == []
    assert cap_reset.calls.evaluator == []


def test_reset_rejects_nonfinite_replay_before_forward(cap_reset, monkeypatch):
    cap_reset.scene["R"]["qpos0"][0] = np.inf

    def forward(*args):
        pytest.fail("Invalid replay qpos reached forward dynamics")

    monkeypatch.setattr(mujoco, "mj_forward", forward)
    with pytest.raises(RandomizationSamplingError, match="reset home initialization.*nonfinite"):
        cap_reset.make_env()

    assert cap_reset.calls.scatter == []
    assert cap_reset.calls.evaluator == []


def test_reset_rejects_fixture_warning_before_scatter(cap_reset, monkeypatch):
    def place_fixture(model, data, rng, fixture):
        data.warning[mujoco.mjtWarning.mjWARN_BADQVEL].number = 1
        data.warning[mujoco.mjtWarning.mjWARN_BADQVEL].lastinfo = 23
        return {"names": [fixture], "centre": [0.5, 0.0], "vacated": []}

    monkeypatch.setattr(cap_reset.cap, "place_fixture", place_fixture)
    with pytest.raises(RandomizationSamplingError, match="reset fixture placement.*mjWARN_BADQVEL"):
        cap_reset.make_env(fixture="fixture")

    assert cap_reset.calls.scatter == []
    assert cap_reset.calls.evaluator == []


def test_reset_classifies_exhausted_fixture_placement_as_sampling_failure(cap_reset, monkeypatch):
    attempts = []

    def place_fixture(model, data, rng, fixture):
        attempts.append((fixture, rng.bit_generator.state))
        return None

    monkeypatch.setattr(cap_reset.cap, "place_fixture", place_fixture)
    with pytest.raises(RandomizationSamplingError) as caught:
        cap_reset.make_env(fixture="fixture")

    assert str(caught.value) == (
        "open_cap seed 15838: no back-edge spot for fixture 'fixture' clear of the arms"
    )
    assert attempts == [("fixture", np.random.default_rng([15838, 5522]).bit_generator.state)]
    assert cap_reset.calls.scatter == []
    assert cap_reset.calls.evaluator == []


@pytest.mark.parametrize("layout_mode", ["scatter", "package"])
def test_valid_reset_preserves_seed_prompt_and_dynamic_state(cap_reset, layout_mode):
    env = cap_reset.make_env(layout_mode=layout_mode)
    before = {name: getattr(env.data, name).copy() for name in ("qpos", "qvel", "qacc", "ctrl", "act", "act_dot")}
    original_prompt, original_targets = env.prompt, env.targets.copy()
    original_layout = env.layout_info
    env._build(15838)

    assert env.seed == 15838 and env.cur_step == 0 and env.t0 == 0.0
    assert env.prompt == original_prompt and env.targets == original_targets
    assert env.layout_info == original_layout
    for name, value in before.items():
        np.testing.assert_array_equal(getattr(env.data, name), value)
    np.testing.assert_allclose(env.get_state(), env.hold_action())
    assert len(cap_reset.calls.evaluator) == 2
    if layout_mode == "scatter":
        assert cap_reset.calls.scatter[0] == cap_reset.calls.scatter[1]
    else:
        assert cap_reset.calls.scatter == []

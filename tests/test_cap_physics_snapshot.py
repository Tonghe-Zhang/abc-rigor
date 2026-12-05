"""Opt-in cap diagnostics retain one native tick without changing physics or failures."""

import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest


@pytest.fixture
def cap_snapshot(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "plugins"))
    monkeypatch.delenv("DEPLOY_INIT_Q", raising=False)
    # Native MuJoCo can emit its own warning log during the actual instability test.
    monkeypatch.chdir(tmp_path)
    import abc_cap_tasks as cap

    bodies, actuators = [], []
    for index in range(14):
        kind, bounds = ("slide", "0 .05") if index in (6, 13) else ("hinge", "-3 3")
        bodies.append(
            f'<body><joint name="j{index}" type="{kind}"/>'
            '<geom size=".05" mass="1"/></body>'
        )
        side = "left" if index < 7 else "right"
        actuators.append(
            f'<position name="{side}_{index}" joint="j{index}" ctrlrange="{bounds}"/>'
        )
    model = mujoco.MjModel.from_xml_string(
        f"""
        <mujoco>
          <option gravity="0 0 0" timestep=".002"/>
          <size nuserdata="2"/>
          <default><geom contype="0" conaffinity="0"/></default>
          <worldbody>
            <body name="container" pos="1 2 3">
              <freejoint name="container_joint"/><geom size=".02" mass="1"/>
            </body>
            <body name="mocap_target" mocap="true" pos="1 0 0"/>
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
        "swaps": [],
        "adds": [],
    }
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
    variant = SimpleNamespace(
        name="test_station", metadata=lambda: {"name": "test_station"}
    )
    monkeypatch.setattr(cap.abc_hw, "resolve_variant", lambda *args: variant)

    def evaluator(*args):
        ticks = []
        return SimpleNamespace(
            ever_success=False,
            ticks=ticks,
            after_reset=lambda *args: None,
            after_physics_step=lambda m, d: ticks.append(float(d.time)),
        )

    monkeypatch.setattr(cap, "CapEvaluator", evaluator)

    def make_env(directory=None, *, seed=15838):
        return cap._make(
            seed=seed,
            physics_failure_snapshot_dir=directory,
            task_kwargs={"layout": "package", "fixture": None},
        )

    return SimpleNamespace(cap=cap, make_env=make_env)


def _native_state(model, data):
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(model, spec))
    mujoco.mj_getState(model, data, state, spec)
    return state


def _captures(directory):
    return sorted(directory.glob("cap-physics-*/capture"))


def _warning_step(model, data):
    data.time += model.opt.timestep
    warning = data.warning[mujoco.mjtWarning.mjWARN_BADQACC]
    warning.number += 1
    warning.lastinfo = 3


def test_default_off_and_healthy_native_ticks_are_identical(
    cap_snapshot, tmp_path, monkeypatch
):
    directory = tmp_path / "not_created_on_healthy_ticks"
    baseline = cap_snapshot.make_env()
    armed = cap_snapshot.make_env(directory)
    assert baseline._physics_failure_snapshot is None
    recorder = armed._physics_failure_snapshot
    buffers = tuple(
        id(getattr(recorder, name)) for name in ("state", "ctrl", "action", "command")
    )

    def unexpected_metadata(*args):
        pytest.fail("Healthy ticks must not serialize metadata or publish files")

    monkeypatch.setattr(recorder, "_metadata", unexpected_metadata)
    for offset in (0.0, 0.01, -0.01, 0.02):
        action = armed.hold_action()
        action[[0, 7]] += offset
        for env in (baseline, armed):
            env.apply_action(action, physics_steps=4)
        np.testing.assert_array_equal(
            _native_state(armed.model, armed.data),
            _native_state(baseline.model, baseline.data),
        )
        np.testing.assert_array_equal(armed.data.qacc, baseline.data.qacc)
        assert armed.cur_step == baseline.cur_step
        assert armed.evaluator.ticks == baseline.evaluator.ticks

    assert buffers == tuple(
        id(getattr(recorder, name)) for name in ("state", "ctrl", "action", "command")
    )
    assert not recorder.attempted
    assert not directory.exists()
    assert all(warning.number == 0 for warning in armed.data.warning)


@pytest.mark.parametrize(
    "warning_name", ["mjWARN_BADQPOS", "mjWARN_BADQVEL", "mjWARN_BADQACC"]
)
def test_capture_precedes_native_autoreset_and_publishes_pair_atomically(
    cap_snapshot, tmp_path, monkeypatch, caplog, warning_name
):
    directory = tmp_path / "snapshots"
    env = cap_snapshot.make_env(directory)
    env.apply_action(env.hold_action(), physics_steps=5)
    env.data.userdata[:] = [3.0, 7.0]
    env.data.qfrc_applied[:] = 0.125
    env.data.xfrc_applied[:] = 0.25
    env.data.qacc_warmstart[:] = 0.5
    env.data.act[:] = 0.75
    env.data.mocap_pos[:] = [2.0, 3.0, 4.0]
    kind = getattr(mujoco.mjtWarning, warning_name)
    expected = {}

    def autoreset(model, data):
        expected["state"] = _native_state(model, data)
        expected["ctrl"] = data.ctrl.copy()
        expected["time"] = float(data.time)
        mujoco.mj_resetData(model, data)
        data.warning[kind].number = 1
        data.warning[kind].lastinfo = 3

    monkeypatch.setattr(mujoco, "mj_step", autoreset)
    rename = Path.rename
    publications = []

    def publish(source, destination):
        assert source.name == ".pending"
        assert not destination.exists()
        assert {path.name for path in source.iterdir()} == {
            "state.npz",
            "metadata.json",
        }
        assert json.loads((source / "metadata.json").read_text())["format_version"] == 1
        publications.append(destination)
        return rename(source, destination)

    monkeypatch.setattr(Path, "rename", publish)
    action = env.hold_action()
    action[env.grip_idx] = 0.0
    action[0] += 0.2
    env.apply_action(action)

    (destination,) = _captures(directory)
    assert publications == [destination]
    with np.load(destination / "state.npz", allow_pickle=False) as arrays:
        assert set(arrays.files) == {
            "integration_state",
            "ctrl",
            "input_action",
            "actuator_command",
            "dof_joint_id",
            "actuator_trnid",
        }
        np.testing.assert_array_equal(arrays["integration_state"], expected["state"])
        np.testing.assert_array_equal(arrays["ctrl"], expected["ctrl"])
        np.testing.assert_array_equal(arrays["input_action"], action)
        np.testing.assert_array_equal(arrays["actuator_command"], env._ctrl(action))
        assert not np.array_equal(
            arrays["ctrl"][env.act_ids[env.grip_idx]],
            arrays["actuator_command"][env.grip_idx],
        )
        np.testing.assert_array_equal(arrays["dof_joint_id"], env.model.dof_jntid)
        np.testing.assert_array_equal(
            arrays["actuator_trnid"], env.model.actuator_trnid
        )
    metadata = json.loads((destination / "metadata.json").read_text())
    assert metadata["pre_time"] == expected["time"] > metadata["post_time"] == 0.0
    assert metadata["native_step"] == 5
    assert metadata["fresh_warnings"] == [warning_name]
    assert metadata["warnings"][warning_name] == {"before": [0, 0], "after": [1, 3]}
    assert metadata["reset_identity"]["seed"] == 15838
    assert metadata["reset_identity"]["reset_index"] == 1
    assert metadata["model_dimensions"]["nv"] == env.model.nv
    assert metadata["model_options"]["timestep"] == env.model.opt.timestep
    assert metadata["mujoco"]["native_version"] == mujoco.mj_versionString()
    assert metadata["calibration"]["variant"]["name"] == "test_station"
    assert metadata["calibration"]["hardware"]["actuators"]["left_0"]["gain"] == 1.0
    assert metadata["joints"][0]["name"] == "container_joint"
    assert "Matching reconstructed MjModel" in metadata["replay"]["requires"]
    assert env.data.warning[kind].number == 1
    assert env.evaluator.ticks[-1] == 0.0 and env.cur_step == 6
    assert str(destination) in caplog.text and "seed=15838" in caplog.text
    assert (
        sum(path.stat().st_size for path in destination.iterdir())
        <= cap_snapshot.cap._PHYSICS_SNAPSHOT_MAX_BYTES
    )


def test_actual_native_warning_replays_from_saved_integration_state(
    cap_snapshot, tmp_path
):
    directory = tmp_path / "native_replay"
    env = cap_snapshot.make_env(directory)
    env.apply_action(env.hold_action(), physics_steps=5)
    env.data.qvel[0] = 1e20
    action = env.hold_action()
    action[0] += 0.1
    env.apply_action(action)
    warning = mujoco.mjtWarning.mjWARN_BADQVEL
    assert env.data.warning[warning].number > 0
    (destination,) = _captures(directory)
    metadata = json.loads((destination / "metadata.json").read_text())
    replay = mujoco.MjData(env.model)
    with np.load(destination / "state.npz", allow_pickle=False) as arrays:
        mujoco.mj_setState(
            env.model,
            replay,
            arrays["integration_state"],
            metadata["replay"]["state_spec"],
        )
        np.testing.assert_array_equal(replay.ctrl, arrays["ctrl"])
        assert replay.qvel[0] == 1e20
    # The saved boundary already includes gripper delay and controls: replay the native tick directly.
    mujoco.mj_step(env.model, replay)
    assert replay.warning[warning].number == env.data.warning[warning].number
    assert replay.warning[warning].lastinfo == env.data.warning[warning].lastinfo == 0
    np.testing.assert_array_equal(
        _native_state(env.model, replay), _native_state(env.model, env.data)
    )
    np.testing.assert_array_equal(replay.qacc, env.data.qacc)
    assert metadata["pre_time"] > metadata["post_time"]


def test_only_first_attempt_across_resets_and_new_instances_never_overwrite(
    cap_snapshot, tmp_path, monkeypatch
):
    directory = tmp_path / "snapshots"
    env = cap_snapshot.make_env(directory)
    monkeypatch.setattr(mujoco, "mj_step", _warning_step)
    env.apply_action(env.hold_action(), physics_steps=3)
    (first,) = _captures(directory)
    original = {path.name: path.read_bytes() for path in first.iterdir()}
    env._build(15839)
    env.apply_action(env.hold_action(), physics_steps=3)
    assert _captures(directory) == [first]
    another = cap_snapshot.make_env(directory)
    another.apply_action(another.hold_action())
    assert len(_captures(directory)) == 2
    assert original == {path.name: path.read_bytes() for path in first.iterdir()}


def test_stale_and_other_warnings_do_not_trigger(cap_snapshot, tmp_path, monkeypatch):
    directory = tmp_path / "snapshots"
    env = cap_snapshot.make_env(directory)
    env.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number = 2

    def other_warnings(model, data):
        data.time += model.opt.timestep
        data.warning[mujoco.mjtWarning.mjWARN_INERTIA].number += 1
        data.warning[mujoco.mjtWarning.mjWARN_BADCTRL].number += 1

    monkeypatch.setattr(mujoco, "mj_step", other_warnings)
    env.apply_action(env.hold_action())
    assert not directory.exists() and not env._physics_failure_snapshot.attempted
    monkeypatch.setattr(mujoco, "mj_step", _warning_step)
    env.apply_action(env.hold_action())
    (destination,) = _captures(directory)
    metadata = json.loads((destination / "metadata.json").read_text())
    assert metadata["warnings"]["mjWARN_BADQACC"] == {"before": [2, 0], "after": [3, 3]}
    assert metadata["warnings"]["mjWARN_BADCTRL"]["before"][0] == 1
    assert metadata["warnings"]["mjWARN_INERTIA"]["before"][0] == 1


@pytest.mark.parametrize("failure_at", [None, "native_step", "evaluator"])
def test_write_failure_is_visible_and_preserves_original_execution(
    cap_snapshot, tmp_path, monkeypatch, caplog, failure_at
):
    directory = tmp_path / "snapshots"
    env = cap_snapshot.make_env(directory)
    original_error = RuntimeError("original physics or evaluator error")
    attempts = []
    original_open = Path.open

    def failing_open(path, *args, **kwargs):
        if path.name == "metadata.json" and args == ("xb",):
            attempts.append(path)
            raise OSError("snapshot disk unavailable")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", failing_open)

    def native_step(model, data):
        _warning_step(model, data)
        if failure_at == "native_step":
            raise original_error

    monkeypatch.setattr(mujoco, "mj_step", native_step)
    ticks = []

    def evaluate(model, data):
        ticks.append(data.time)
        if failure_at == "evaluator":
            raise original_error

    env.evaluator.after_physics_step = evaluate
    if failure_at is None:
        env.apply_action(env.hold_action(), physics_steps=2)
        assert len(ticks) == env.cur_step == 2
    else:
        with pytest.raises(RuntimeError) as caught:
            env.apply_action(env.hold_action())
        assert caught.value is original_error
        assert env.cur_step == 0
        assert len(ticks) == (failure_at == "evaluator")
    assert len(attempts) == 1
    assert not _captures(directory)
    assert env._physics_failure_snapshot.attempted
    assert env.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0
    assert "physics snapshot write failed" in caplog.text
    assert "snapshot disk unavailable" in caplog.text
    assert "seed=15838" in caplog.text


@pytest.mark.parametrize("limited_part", ["npz", "json"])
def test_byte_limit_is_enforced_before_filesystem_io(
    cap_snapshot, tmp_path, monkeypatch, caplog, limited_part
):
    directory = tmp_path / "snapshots"
    env = cap_snapshot.make_env(directory)
    if limited_part == "npz":
        monkeypatch.setattr(cap_snapshot.cap, "_PHYSICS_SNAPSHOT_MAX_BYTES", 1024)
        monkeypatch.setattr(cap_snapshot.cap, "_PHYSICS_SNAPSHOT_JSON_BYTES", 512)
    else:
        monkeypatch.setattr(cap_snapshot.cap, "_PHYSICS_SNAPSHOT_JSON_BYTES", 128)
    monkeypatch.setattr(mujoco, "mj_step", _warning_step)
    env.apply_action(env.hold_action(), physics_steps=2)
    assert env.cur_step == 2 and len(env.evaluator.ticks) == 2
    assert not directory.exists()
    assert env._physics_failure_snapshot.attempted
    assert (
        f"physics snapshot {limited_part.upper()} exceeds its byte limit" in caplog.text
    )


def test_pre_step_capture_failure_leaves_native_step_running(
    cap_snapshot, tmp_path, monkeypatch, caplog
):
    directory = tmp_path / "snapshots"
    env = cap_snapshot.make_env(directory)

    def failed_capture(*args):
        raise RuntimeError("native snapshot unavailable")

    monkeypatch.setattr(mujoco, "mj_getState", failed_capture)
    env.apply_action(env.hold_action(), physics_steps=2)
    assert env.cur_step == len(env.evaluator.ticks) == 2
    assert env.data.time == 2 * env.model.opt.timestep
    assert not directory.exists()
    assert env._physics_failure_snapshot.attempted
    assert "physics snapshot pre-step capture failed" in caplog.text
    assert "native snapshot unavailable" in caplog.text

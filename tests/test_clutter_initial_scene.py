"""Matching clutter prompts, native settlement, and original-task replay."""

import copy
import xml.etree.ElementTree as ET
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mujoco
import numpy as np
import pytest

from abc_sim.env import MuJoCoYAMEnv
from abc_sim.randomization.tasks.grab_clutter import GrabClutterRandomizer
from abc_sim.task_eval.grab_clutter import GrabClutterTargetInBoxEvaluator
from abc_sim.task_eval.interrupted import InterruptedClutterEvaluator
from abc_sim.task_runtime.registry import make_task_runtime
from abc_sim.task_specs import get_task_spec
from tests.test_rl_conveyor import fixture_xml


@pytest.mark.parametrize("seed", [0, 1, 7, 29])
def test_seeded_variants_have_identical_initial_prompt_and_sampled_scene(seed):
    randomizer = GrabClutterRandomizer()

    def selections(rng):
        objects = [
            {
                "name": name,
                "joint": f"{name}_joint",
                "category": label,
                "label": label,
                "variant": "fixture",
                "scale_factor": float(rng.uniform(0.8, 1.2)),
                "is_target": i == 0,
                "x": float(rng.uniform(0.3, 0.7)),
                "y": 0.1 * i,
                "z": 0.8,
                "qw": 1.0,
                "qz": 0.0,
            }
            for i, (name, label) in enumerate((("target_object", "apple"), ("other_object", "sponge")))
        ]
        return objects, objects[0]

    def box(rng):
        return {
            "x": float(rng.uniform(0.3, 0.7)),
            "y": 0.5,
            "z": 0.8,
            "qw": 1.0,
            "qz": 0.0,
            "scale_factor": float(rng.uniform(0.8, 1.2)),
            "visual_style": "low_poly_crate",
            "perimeter_side": "left",
        }

    with (
        patch.object(randomizer, "_sample_selections", side_effect=selections),
        patch.object(randomizer, "_sample_target_box", side_effect=box),
        patch("abc_sim.randomization.tasks.grab_clutter._grab_clutter_build_xml", return_value="fixture"),
        patch("abc_sim.randomization.tasks.grab_clutter._count_box_apply_scene_transforms", return_value="fixture"),
    ):
        original = randomizer.randomize(None, None, seed=seed)
        interrupted = randomizer.randomize(None, None, seed=seed, request={"interrupted": True})
    assert original.metadata["prompt"] == interrupted.metadata["prompt"] == "Pick up the apple and place it in the bin."
    assert original.object_states == interrupted.object_states
    assert original.scale_states == interrupted.scale_states
    assert original.metadata == {
        k: v for k, v in interrupted.metadata.items() if k not in {"interrupted", "interruption"}
    }
    assert (
        get_task_spec("grab_specific_object_from_clutter").prompt
        == get_task_spec("rl_grab_specific_object_from_clutter").prompt
    )


def native_scene():
    xml = fixture_xml(2).replace("conveyor_object_1", "target_object")
    xml = xml.replace("conveyor_bin", "grab_clutter_target_box")
    root = ET.fromstring(xml)
    table = root.find(".//geom[@name='conveyor_belt_surface']")
    table.set("name", "table_plane")
    table.set("size", "1 1 .015")
    container = root.find(".//body[@name='grab_clutter_target_box']")
    container.set("pos", ".4 0 .026")
    ET.SubElement(container, "freejoint", name="grab_clutter_target_box_joint")
    ET.SubElement(
        container, "site", name="grab_clutter_target_box_goal_region", type="box", size=".10 .15 .16", pos="0 0 .09"
    )
    root.find(".//body[@name='target_object']").set("pos", "0 .42 .10")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    metadata = {
        "prompt": "Pick up the apple and place it in the bin.",
        "target_object": "target_object",
        "initial_scene_version": "clutter_settled_v1",
        "target_box_body": "grab_clutter_target_box",
        "target_box_goal_site": "grab_clutter_target_box_goal_region",
        "target_box_floor_geom": "grab_clutter_target_box_bottom",
        "objects": [{"name": "target_object"}, {"name": "conveyor_object_2"}],
    }
    states = {}
    for name in ("target_object_joint", "conveyor_object_2_joint", "grab_clutter_target_box_joint"):
        address = model.jnt_qposadr[model.joint(name).id]
        states[name] = {
            "pos": data.qpos[address : address + 3].tolist(),
            "quat": data.qpos[address + 3 : address + 7].tolist(),
        }
    return model, data, SimpleNamespace(metadata=metadata, object_states=states)


def finalize_native_companion(model, data, state):
    spec = get_task_spec("grab_specific_object_from_clutter")
    evaluator = GrabClutterTargetInBoxEvaluator(model=model, spec=spec)
    runtime = make_task_runtime(spec, model, data)
    env = SimpleNamespace(
        model=model,
        data=data,
        _step_evaluator=evaluator,
        _task_runtime=runtime,
        _physics_evaluator=None,
        _step_updates=False,
        _validate_physics_observation_cadence=Mock(),
        _refresh_task_textures=Mock(),
        _reset_camera_backend=Mock(),
        _sync_prompt_from_task_runtime=Mock(),
    )
    env.prepare_randomization = MuJoCoYAMEnv.prepare_randomization.__get__(env)
    assert env.prepare_randomization(state) is None
    MuJoCoYAMEnv.finalize_randomization(env, state, restorer=SimpleNamespace(_env_ref=env))
    return runtime, evaluator


def test_registry_companion_and_interrupted_settle_to_exact_same_native_scene():
    model, original_data, original_state = native_scene()
    interrupted_data = mujoco.MjData(model)
    mujoco.mj_forward(model, interrupted_data)
    initial = original_data.qpos.copy()
    interrupted_state = copy.deepcopy(original_state)
    interrupted_state.metadata["interruption"] = {
        "kind": "clutter",
        "delay_s": 1.0,
        "first_body": "target_object",
        "second_body": "conveyor_object_2",
        "prompt": "Actually, return the apple and put the sponge in the bin.",
        "reward_version": "interrupted_clutter_milestones_v4",
    }
    evaluator = InterruptedClutterEvaluator(model=model, spec=get_task_spec("rl_grab_specific_object_from_clutter"))
    episode = evaluator.prepare_randomization(model, interrupted_state)
    interrupted_runtime = make_task_runtime(evaluator.spec, model, interrupted_data)
    interrupted_runtime.make_progress_source(model, evaluator.spec, evaluator)
    interrupted_runtime.after_reset(model, interrupted_data, randomization=interrupted_state, episode=episode)
    original_runtime, original_evaluator = finalize_native_companion(model, original_data, original_state)
    assert type(original_evaluator) is GrabClutterTargetInBoxEvaluator
    assert original_state.metadata["prompt"] == interrupted_runtime.observation_prompt()
    assert not np.array_equal(initial, original_data.qpos)
    np.testing.assert_array_equal(original_data.qpos, interrupted_data.qpos)
    np.testing.assert_array_equal(original_data.qvel, interrupted_data.qvel)
    assert original_data.time == interrupted_data.time == 0.0
    assert original_state.object_states == interrupted_state.object_states
    assert original_state.metadata["interruption_initial_settled"]
    assert interrupted_state.metadata["interruption_initial_settled"]

    retained = original_runtime.retained_randomization()
    expected = original_data.qpos.copy()
    for name, pose in retained.object_states.items():
        address = model.jnt_qposadr[model.joint(name).id]
        original_data.qpos[address : address + 7] = pose["pos"] + pose["quat"]
    original_data.qvel[:] = 0
    mujoco.mj_forward(model, original_data)
    with patch(
        "abc_sim.task_runtime.interrupted.mujoco.mj_step", side_effect=AssertionError("Replay must not resettle")
    ):
        original_runtime.after_reset(model, original_data, randomization=retained)
    np.testing.assert_array_equal(original_data.qpos, expected)
    assert original_runtime.retained_randomization().object_states == retained.object_states

    target = model.jnt_qposadr[model.joint("target_object_joint").id]
    box = model.body("grab_clutter_target_box").id
    original_data.qpos[target : target + 3] = original_data.xpos[box] + [0, 0, 0.03]
    mujoco.mj_forward(model, original_data)
    result = original_evaluator.evaluate_qpos_batch(original_data.qpos[None])
    assert result.scalar_success()
    assert result.scalar_reward() == 1.0
    original_evaluator.reset()
    original_data.qpos[target + 2] += 1.0
    shaped = original_evaluator.evaluate_qpos_batch(original_data.qpos[None])
    assert shaped.scalar_reward() == 1.0
    assert not shaped.scalar_success()


def test_fresh_native_companion_static_reset_preserves_scene_without_a_recording():
    model, data, _ = native_scene()
    runtime = make_task_runtime("grab_specific_object_from_clutter", model, data)
    initial = data.qpos.copy()
    assert runtime.retained_randomization() is None
    runtime.after_reset(model, data)
    np.testing.assert_array_equal(data.qpos, initial)
    assert runtime.retained_randomization() is None
    assert not hasattr(runtime, "observation_prompt")


def test_legacy_companion_recording_preserves_exact_unsettled_poses():
    model, data, state = native_scene()
    del state.metadata["initial_scene_version"]
    saved = copy.deepcopy(state)
    initial = data.qpos.copy()
    with patch(
        "abc_sim.task_runtime.interrupted.mujoco.mj_step", side_effect=AssertionError("Legacy replay must not resettle")
    ):
        runtime, _ = finalize_native_companion(model, data, state)
    np.testing.assert_array_equal(data.qpos, initial)
    assert state.metadata == saved.metadata
    assert state.object_states == saved.object_states
    assert runtime.retained_randomization().object_states == saved.object_states


def test_unknown_companion_scene_version_rejects_without_mutating_physics():
    model, data, state = native_scene()
    state.metadata["initial_scene_version"] = "unknown"
    initial = data.qpos.copy()
    with pytest.raises(ValueError, match="Unsupported clutter initial scene version"):
        finalize_native_companion(model, data, state)
    np.testing.assert_array_equal(data.qpos, initial)

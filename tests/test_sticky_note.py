"""CPU contracts for note composition, delivered views, and causal placement."""

import os
from dataclasses import asdict, replace
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from abc_sim.randomization.core import RandomizationState
from abc_sim.sticky_note import (
    NOTE_COLORS,
    NOTE_FONT_SIZE,
    NOTE_GLYPH_HEIGHT,
    NOTE_HALF,
    OBJECTS,
    Command,
    apply_plan,
    command_catalog,
    compositional_split,
    note_pixels,
    public_prompt,
    sample_plan,
)
from abc_sim.task_eval.sticky_note import StickyNoteEvaluator
from abc_sim.task_specs import get_task_spec
from scripts.build_sticky_note_scene import build_scene


def fixture_world(seed=0):
    source = """<mujoco><option timestep=".002"/><asset/><worldbody>
    <geom name="table_plane" type="plane" pos="0 0 .75" size="1 1 .1"/>
    <camera name="left" pos=".55 0 1.1" fovy="40"/>
    <camera name="right" pos=".55 0 1.1" fovy="40"/>
    <camera name="top" pos=".55 0 1.65" fovy="58"/>
    <body name="left_link_left_finger" pos="-2 0 0">
    <geom name="test_finger" type="sphere" size=".01"/></body>
    </worldbody><keyframe><key name="home" qpos=""/></keyframe></mujoco>"""
    model = mujoco.MjModel.from_xml_string(build_scene(source))
    data = mujoco.MjData(model)
    plan = sample_plan(seed, {"surface": "table"})
    apply_plan(model, data, plan)
    for i, position in enumerate(plan["object_positions"]):
        data.joint(f"sticky_object_{i}_joint").qpos[:] = (*position, 1, 0, 0, 0)
    mujoco.mj_forward(model, data)
    evaluator = StickyNoteEvaluator(model=model, spec=get_task_spec("sticky_note_instruction"))
    evaluator.configure_episode(model, plan)
    return model, data, plan, evaluator


def close_camera(model, data, plan, camera="left"):
    selected = plan["note_colors"].index(plan["selected_color"])
    model.camera(camera).pos[:] = np.asarray(plan["note_positions"][selected]) + (0, 0, 0.15)
    model.camera(camera).quat[:] = (1, 0, 0, 0)
    mujoco.mj_forward(model, data)


def read_selected(model, data, plan, evaluator):
    close_camera(model, data, plan)
    evidence = evaluator.capture_reading_evidence(model, data, ("left",), ((480, 640),))
    assert evidence.readability == 1
    assert evaluator.admit_reading_evidence(data, evidence)
    assert evaluator.begin_observed_action(data, evidence.token, public_prompt(plan))
    return evidence


def test_composition_binding_and_split():
    seen = set()
    for split in ("train", "heldout"):
        for seed in range(150):
            plan = sample_plan(seed, {"split": split})
            assert sample_plan(seed, {"split": split}) == plan
            assert set(plan["note_colors"]) == set(NOTE_COLORS)
            commands = [Command(**value) for value in plan["commands"]]
            assert len(set(commands)) == 3
            assert all(compositional_split(c) == split for c in commands)
            assert all(c.text not in public_prompt(plan) for c in commands)
            selected = plan["note_colors"].index(plan["selected_color"])
            seen.add(
                (split, plan["surface"], plan["selected_color"], commands[selected].kind, commands[selected].mover)
            )
    assert {item[3] for item in seen} == {"pad", "bin", "relative"}
    assert {item[4] for item in seen} == set(range(len(OBJECTS)))
    for split in ("train", "heldout"):
        assert {item[4] for item in seen if item[0] == split} == set(range(len(OBJECTS)))
    assert {item[1] for item in seen} == {"table", "board"}
    assert not set(c for c in command_catalog() if compositional_split(c) == "train") & set(
        c for c in command_catalog() if compositional_split(c) == "heldout"
    )


def test_matched_scene_text_intervention_changes_only_text_and_goal():
    plan = sample_plan(19)
    changed = plan["commands"][1:] + plan["commands"][:1]
    twin = sample_plan(19, {"commands": changed})
    assert public_prompt(twin) == public_prompt(plan)
    for key in ("object_positions", "note_positions", "note_colors", "bin_positions", "pad_positions"):
        assert twin[key] == plan[key]
    slot = plan["note_colors"].index(plan["selected_color"])
    assert twin["commands"][slot] != plan["commands"][slot]
    assert not np.array_equal(
        note_pixels(plan["note_colors"][slot], Command(**plan["commands"][slot])),
        note_pixels(twin["note_colors"][slot], Command(**twin["commands"][slot])),
    )


def test_table_notes_have_full_table_support_and_board_notes_are_separate():
    local_corners = np.array([(x, y, 0) for x in (-NOTE_HALF[0], NOTE_HALF[0]) for y in (-NOTE_HALF[1], NOTE_HALF[1])])
    for surface in ("table", "board"):
        for seed in range(100):
            plan = sample_plan(seed, {"surface": surface})
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, np.asarray(plan["note_quaternion"]))
            corners = np.asarray(plan["note_positions"])[:, None, :] + local_corners @ rotation.reshape(3, 3).T
            if surface == "table":
                assert corners[:, :, 0].min() > 0.3025
                assert corners[:, :, 0].max() < 0.8975
                assert np.abs(corners[:, :, 1]).max() < 0.65
            else:
                assert corners[:, :, 2].min() > 0.75
                assert np.all(corners[:-1, :, 1].max(axis=1) < corners[1:, :, 1].min(axis=1))
                centers = np.asarray(plan["note_positions"])
                np.testing.assert_allclose(
                    (centers - centers.mean(axis=0)) @ rotation.reshape(3, 3)[:, 2], 0, atol=1e-14
                )


def test_invalid_and_home_commands_are_rejected():
    with pytest.raises(ValueError):
        Command("home", 0, 0)
    with pytest.raises(ValueError):
        sample_plan(0, {"selected_color": "red"})
    with pytest.raises(ValueError):
        sample_plan(0, {"commands": [asdict(Command("pad", 0, 0))] * 3})


def test_every_printed_instruction_fits_and_uses_the_declared_glyph_scale():
    from PIL import ImageFont

    bounds = ImageFont.load_default(size=NOTE_FONT_SIZE).getbbox("H")
    assert bounds[3] - bounds[1] == NOTE_GLYPH_HEIGHT
    for command in command_catalog():
        pixels = note_pixels("yellow", command)
        assert pixels.shape == (256, 512, 3)
        assert np.any(np.max(pixels, axis=-1) < 20)


@pytest.mark.parametrize(
    ("command", "expected_lines"),
    [
        (Command("pad", 2, 0), ("Put the green ball", "on the orange pad.")),
        (Command("bin", 3, 1), ("Put the yellow cube", "in the black bin.")),
        (Command("relative", 0, 0, "right"), ("Put the red cube", "to the right of the orange block.")),
    ],
)
def test_printed_instruction_keeps_complete_mover_and_destination_clauses(monkeypatch, command, expected_lines):
    from PIL import ImageDraw

    drawn_text = []
    original = ImageDraw.ImageDraw.multiline_text

    def capture_text(draw, xy, text, *args, **kwargs):
        drawn_text.append(text)
        return original(draw, xy, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "multiline_text", capture_text)
    note_pixels("yellow", command)
    assert drawn_text == ["\n".join(expected_lines)]
    assert " ".join(drawn_text[0].splitlines()) == command.text


def test_note_text_faces_robot_and_uses_centered_readable_layout():
    for surface in ("table", "board"):
        plan = sample_plan(19, {"surface": surface})
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, np.asarray(plan["note_quaternion"]))
        axes = rotation.reshape(3, 3)
        # Screen right is robot-right (-Y); the top of table text points away (+X).
        assert axes[1, 0] < -.98
        up = np.array((1, 0, 0) if surface == "table" else (0, 0, 1))
        assert axes[:, 1] @ up > .98
    for command in command_catalog():
        ink = np.max(note_pixels("yellow", command), axis=-1) < 32
        y, x = np.nonzero(ink)
        assert x.min() >= 24 and x.max() < 488
        assert y.min() >= 24 and y.max() < 232
        assert abs((x.min() + x.max()) / 2 - 255.5) < 3
        assert abs((y.min() + y.max()) / 2 - 127.5) < 3


def test_delivered_view_gate_top_wrong_color_replay_and_forgery():
    model, data, plan, evaluator = fixture_world()
    top = evaluator.capture_reading_evidence(model, data, ("top",), ((480, 640),))
    assert top.readability == 0
    assert evaluator.admit_reading_evidence(data, top)
    assert evaluator._read_time is None
    close_camera(model, data, plan)
    evidence = evaluator.capture_reading_evidence(model, data, ("left",), ((480, 640),))
    assert evidence.readability == 1
    assert evaluator._read_time is None  # capture alone does not mean delivery
    assert not evaluator.begin_observed_action(data, evidence.token, public_prompt(plan))
    assert evaluator.admit_reading_evidence(data, evidence)
    assert not evaluator.admit_reading_evidence(data, evidence)
    assert not evaluator.begin_observed_action(data, top.token, public_prompt(plan))
    assert evaluator.begin_observed_action(data, evidence.token, public_prompt(plan))
    assert evaluator.evaluate_model_data(model, data).reward[0] == pytest.approx(0.2)
    evaluator.reset()
    assert not evaluator.admit_reading_evidence(data, evidence)
    assert evaluator._read_time is None
    bad = evaluator.capture_reading_evidence(model, data, ("top",), ((480, 640),))
    assert not evaluator.admit_reading_evidence(data, replace(bad, readability=1))


def test_nonselected_clipped_backside_and_too_close_views_fail():
    model, data, plan, evaluator = fixture_world()
    selected = plan["note_colors"].index(plan["selected_color"])
    for camera_position, quaternion in (
        (np.asarray(plan["note_positions"][(selected + 1) % 3]) + (0, 0, 0.15), (1, 0, 0, 0)),
        (np.asarray(plan["note_positions"][selected]) + (0, 0, 0.02), (1, 0, 0, 0)),
        (np.asarray(plan["note_positions"][selected]) - (0, 0, 0.15), (0, 1, 0, 0)),
        (np.asarray(plan["note_positions"][selected]) + (0.12, 0, 0.15), (1, 0, 0, 0)),
    ):
        model.camera("left").pos[:] = camera_position
        model.camera("left").quat[:] = quaternion
        mujoco.mj_forward(model, data)
        assert evaluator.capture_reading_evidence(model, data, ("left",), ((480, 640),)).readability == 0


def test_occluded_text_does_not_unlock_execution():
    model, data, plan, evaluator = fixture_world()
    close_camera(model, data, plan)
    selected = plan["note_colors"].index(plan["selected_color"])
    # A larger board blocks the center and text rays.
    model.body("sticky_whiteboard").pos[:] = np.asarray(plan["note_positions"][selected]) + (0, 0, 0.05)
    model.body("sticky_whiteboard").quat[:] = (1, 0, 0, 0)
    mujoco.mj_forward(model, data)
    assert evaluator.capture_reading_evidence(model, data, ("left",), ((480, 640),)).readability == 0


def test_nonrendered_camera_collision_geometry_does_not_occlude_text():
    model, data, plan, evaluator = fixture_world()
    close_camera(model, data, plan)
    selected = plan["note_colors"].index(plan["selected_color"])
    board = model.geom("sticky_whiteboard_geom")
    model.body("sticky_whiteboard").pos[:] = np.asarray(plan["note_positions"][selected]) + (0, 0, 0.05)
    model.body("sticky_whiteboard").quat[:] = (1, 0, 0, 0)
    board.group[:] = 3
    mujoco.mj_forward(model, data)
    assert evaluator.capture_reading_evidence(model, data, ("left",), ((480, 640),)).readability == 1
    board.group[:] = 0
    mujoco.mj_forward(model, data)
    assert evaluator.capture_reading_evidence(model, data, ("left",), ((480, 640),)).readability == 0


def test_delivered_crop_and_resize_determine_readability():
    model, data, plan, evaluator = fixture_world()
    close_camera(model, data, plan)
    original = evaluator.capture_reading_evidence(model, data, ("left",), ((480, 640),))
    assert original.readability == 1
    geometry = {"capture_size": [480, 640], "output_size": [48, 64], "crop": [0, 0, 640, 480]}
    resized = evaluator.capture_reading_evidence(
        model,
        data,
        ("left",),
        ((48, 64),),
        camera_geometry={"left": geometry},
    )
    assert resized.readability == 0
    geometry.update(output_size=[480, 320], crop=[0, 0, 320, 480])
    clipped = evaluator.capture_reading_evidence(
        model,
        data,
        ("left",),
        ((480, 320),),
        camera_geometry={"left": geometry},
    )
    assert clipped.readability == 0
    with pytest.raises(ValueError, match="geometry"):
        evaluator.capture_reading_evidence(
            model,
            data,
            ("left",),
            ((240, 320),),
            camera_geometry={"left": geometry},
        )


def test_guessed_pre_read_goal_and_no_manipulation_cannot_complete():
    model, data, plan, evaluator = fixture_world()
    slot = plan["note_colors"].index(plan["selected_color"])
    plan["commands"][slot] = asdict(Command("pad", 0, 1))
    evaluator.configure_episode(model, plan)
    joint = model.joint("sticky_object_0_joint")
    data.qpos[joint.qposadr[0] : joint.qposadr[0] + 3] = (0.64, 0, 0.772)
    mujoco.mj_forward(model, data)
    assert evaluator.evaluate_model_data(model, data).reward[0] == 0
    read_selected(model, data, plan, evaluator)
    data.time += 1
    assert evaluator.evaluate_model_data(model, data).reward[0] <= 0.2 + 1e-6
    assert evaluator._must_leave_goal
    assert not evaluator._manipulated


def test_native_supported_placement_requires_read_then_fresh_manipulation():
    model, data, plan, evaluator = fixture_world()
    slot = plan["note_colors"].index(plan["selected_color"])
    plan["commands"][slot] = asdict(Command("pad", 0, 1))
    evaluator.configure_episode(model, plan)
    evidence = read_selected(model, data, plan, evaluator)
    assert evaluator.begin_observed_action(data, evidence.token, public_prompt(plan))
    # Solved contact of the named mover with a finger establishes causal manipulation.
    model.body("left_link_left_finger").pos[:] = data.body("sticky_object_0").xpos + (0.02, 0, 0)
    mujoco.mj_forward(model, data)
    evaluator.evaluate_model_data(model, data)
    assert evaluator._touched_after_read
    model.body("left_link_left_finger").pos[:] = (-2, 0, 0)
    data.joint("sticky_object_0_joint").qpos[:3] = (0.64, 0, 0.773)
    data.joint("sticky_object_0_joint").qvel[:] = 0
    for _ in range(500):
        mujoco.mj_step(model, data)
        mujoco.mj_fwdPosition(model, data)
        result = evaluator.evaluate_model_data(model, data)
    assert result.success[0]
    assert result.reward[0] == pytest.approx(1)
    assert result.metrics["task_terminated"][0]
    # Repeated reads cannot accumulate additional reward.
    assert not evaluator.admit_reading_evidence(data, evidence)
    assert evaluator.evaluate_model_data(model, data).reward[0] == pytest.approx(1)
    # The next verifier boundary must retain a completion already observed natively.
    data.joint("sticky_object_0_joint").qpos[:3] = (-1, -1, 1)
    mujoco.mj_forward(model, data)
    assert evaluator.evaluate_model_data(model, data).metrics["task_terminated"][0]
    assert evaluator.evaluate_model_data(model, data).reward[0] == pytest.approx(1)


def test_replay_plan_validation_is_before_mutation():
    model, data, plan, evaluator = fixture_world()
    state = RandomizationState(0, {}, metadata={"sticky_note": plan, "prompt": public_prompt(plan)})
    assert evaluator.prepare_randomization(model, state) == plan
    state.metadata["prompt"] += " Put the red cube in the black bin."
    with pytest.raises(ValueError):
        evaluator.prepare_randomization(model, state)


@pytest.mark.skipif(
    os.environ.get("MUJOCO_GL") not in ("egl", "osmesa"), reason="Requires an explicit offscreen GL backend."
)
def test_task_reset_reuploads_distinct_text_pixels():
    from abc_sim.env import MuJoCoYAMEnv
    from abc_sim.task_runtime.sticky_note import StickyNoteRuntime
    from PIL import Image

    model, data, plan, evaluator = fixture_world()
    close_camera(model, data, plan)
    model.camera("left").quat[:] = plan["note_quaternion"]
    mujoco.mj_forward(model, data)
    runtime = StickyNoteRuntime()
    runtime.bind(model, data)
    with mujoco.Renderer(model, height=480, width=640) as renderer:
        env = SimpleNamespace(
            _task_runtime=runtime,
            _render_cameras_flag=True,
            _camera_provider=None,
            model=model,
            renderer=renderer,
        )
        renderer.update_scene(data, camera="left")
        original = renderer.render().copy()
        # A frontal view must preserve the printed bitmap's vertical direction.
        focal = 240 / np.tan(np.deg2rad(model.camera("left").fovy[0]) / 2)
        half_pixels = np.array([0.05, 0.035]) * focal / (0.15 - 0.0012)
        lower = np.round([320, 240] - half_pixels).astype(int)
        upper = np.round([320, 240] + half_pixels).astype(int)
        paper = Image.fromarray(original[lower[1] : upper[1], lower[0] : upper[0]]).resize((512, 256))
        slot = plan["note_colors"].index(plan["selected_color"])
        expected = note_pixels(plan["note_colors"][slot], Command(**plan["commands"][slot]))
        actual_brightness, expected_brightness = np.max(np.asarray(paper), axis=-1), np.max(expected, axis=-1)
        actual_ink = actual_brightness < np.median(actual_brightness) * 0.5
        expected_ink = expected_brightness < np.median(expected_brightness) * 0.5
        # Small rendered glyphs are antialiased; compare their spatial extent
        # without requiring the source bitmap's individual black pixels.
        actual_positions, expected_positions = np.argwhere(actual_ink), np.argwhere(expected_ink)
        assert len(actual_positions) > 0
        assert abs(actual_positions[:, 0].mean() - expected_positions[:, 0].mean()) < 3
        np.testing.assert_allclose(actual_positions.min(axis=0), expected_positions.min(axis=0), atol=3)
        np.testing.assert_allclose(actual_positions.max(axis=0), expected_positions.max(axis=0), atol=3)
        changed = {**plan, "commands": plan["commands"][1:] + plan["commands"][:1]}
        runtime.after_reset(model, data, episode=changed)
        renderer.update_scene(data, camera="left")
        assert np.array_equal(renderer.render(), original)
        MuJoCoYAMEnv._refresh_task_textures(env)
        renderer.update_scene(data, camera="left")
        assert not np.array_equal(renderer.render(), original)
        runtime.after_reset(model, data, episode=plan)
        MuJoCoYAMEnv._refresh_task_textures(env)
        renderer.update_scene(data, camera="left")
        np.testing.assert_array_equal(renderer.render(), original)

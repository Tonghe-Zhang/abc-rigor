"""Delivered-view milestones and causal, supported sticky-note placement."""

from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass

import mujoco
import numpy as np

from abc_sim.sticky_note import (
    NOTE_GLYPH_HEIGHT,
    NOTE_HALF,
    Command,
    goal_xy,
    note_pixels,
    public_prompt,
    validate_plan,
)
from abc_sim.task_eval.base import TaskEvalResult
from abc_sim.task_eval.contacts import gripper_geom_ids, subtree_geom_ids

_GENERATIONS = itertools.count()


@dataclass(frozen=True)
class ReadingEvidence:
    """Capture-local geometry evidence, never serialized into policy inputs."""

    token: tuple[int, int]
    capture_time: float
    approach: float
    readability: float
    camera: str


class StickyNoteEvaluator:
    """Own chronological milestones; reward reads do not accumulate payments."""

    requires_step_updates = True
    requires_position_refresh = True

    def __init__(self, *, model, spec):
        self.model, self.spec = model, spec
        self._object_bodies = [model.body(f"sticky_object_{i}").id for i in range(4)]
        self._object_geoms = [subtree_geom_ids(model, body) for body in self._object_bodies]
        self._grippers = gripper_geom_ids(model)
        self._plan = None
        self.reset()

    def validate_model(self, model):
        for name in ("left", "right"):
            model.camera(name)
        for i in range(3):
            model.geom(f"sticky_note_face_{i}")

    def prepare_randomization(self, model, state):
        if state is None:
            raise ValueError("Sticky-note instruction following requires a sampled episode.")
        plan = validate_plan(state.metadata["sticky_note"])
        if state.metadata["prompt"] != public_prompt(plan):
            raise ValueError("Sticky-note public prompt differs from selected note color.")
        return plan

    def configure_episode(self, model, episode):
        self.model = model
        self._plan = copy.deepcopy(episode)
        self._selected = episode["note_colors"].index(episode["selected_color"])
        self._command = Command(**episode["commands"][self._selected])
        ink = np.argwhere(np.max(note_pixels(episode["selected_color"], self._command), axis=-1) < 32)
        samples = ink[np.linspace(0, len(ink) - 1, min(64, len(ink)), dtype=int)]
        self._text_ray_points = np.column_stack(
            (
                ((samples[:, 1] + 0.5) / 512 - 0.5) * 2 * NOTE_HALF[0],
                (0.5 - (samples[:, 0] + 0.5) / 256) * 2 * NOTE_HALF[1],
                np.zeros(len(samples)),
            )
        )

    def reset(self, *, nworld=1):
        if nworld != 1:
            raise ValueError("Sticky-note reading requires one chronological native world.")
        self._generation = next(_GENERATIONS)
        self._sequence = 0
        self._captured = {}
        self._last_token = None
        self._admitted = set()
        self._admitted_times = {}
        self._read_time = None
        self._read_token = None
        self._approach = self._readability = 0.0
        self._action_after_read = False
        self._manipulated = False
        self._touched_after_read = False
        self._must_leave_goal = False
        self._stable_since = None
        self._ever_success = False
        self._terminal_result = None
        self._wrong_objects = set()

    def _view_quality(self, data, camera, shape, geometry=None):
        """Project into delivered pixels; the OCR thresholds require calibration."""
        if camera not in ("left", "right"):
            return 0.0, 0.0
        camera_id = self.model.camera(camera).id
        body = self.model.body(f"sticky_note_{self._selected}").id
        rotation = data.xmat[body].reshape(3, 3)
        center = data.xpos[body] + rotation[:, 2] * 0.0012
        eye = data.cam_xpos[camera_id]
        distance = float(np.linalg.norm(eye - center))
        if not 0.07 <= distance <= 0.40:
            return 0.0, 0.0
        cosine = float(rotation[:, 2] @ ((eye - center) / distance))
        if cosine <= 0.65:
            return 0.0, 0.0
        local = np.array([(x, y, 0) for x in (-NOTE_HALF[0], NOTE_HALF[0]) for y in (-NOTE_HALF[1], NOTE_HALF[1])])
        points = center + local @ rotation.T
        view = (points - eye) @ data.cam_xmat[camera_id].reshape(3, 3)
        depth = -view[:, 2]
        if np.any(depth <= 0):
            return 0.0, 0.0
        height, width = shape
        if geometry is None:
            capture_height, capture_width = shape
            crop = np.array([0, 0, width, height], dtype=float)
        else:
            capture_height, capture_width = geometry["capture_size"]
            crop = np.asarray(geometry["crop"], dtype=float)
            if (
                tuple(geometry["output_size"]) != tuple(shape)
                or crop.shape != (4,)
                or not np.isfinite(crop).all()
                or not 0 <= crop[0] < crop[2] <= capture_width
                or not 0 <= crop[1] < crop[3] <= capture_height
            ):
                raise ValueError("Delivered note-view geometry is inconsistent.")
        sensor = self.model.cam_sensorsize[camera_id]
        if np.all(sensor > 0):
            intrinsic = self.model.cam_intrinsic[camera_id]
            scale = np.array([capture_width, capture_height]) / sensor
            fx, fy = intrinsic[:2] * scale
            cx, cy = np.array([capture_width, capture_height]) / 2 + intrinsic[2:] * scale * [-1, 1]
        else:
            fx = fy = 0.5 * capture_height / np.tan(np.deg2rad(self.model.cam_fovy[camera_id]) / 2)
            cx, cy = capture_width / 2, capture_height / 2
        pixels = np.column_stack((cx + fx * view[:, 0] / depth, cy - fy * view[:, 1] / depth))
        pixels = (pixels - crop[:2]) * np.array([width, height]) / (crop[2:] - crop[:2])
        if np.any(pixels < 5) or np.any(pixels[:, 0] > width - 5) or np.any(pixels[:, 1] > height - 5):
            return 0.0, 0.0
        # Sample the actual ink positions so short lines cannot sit between rays.
        face = self.model.geom(f"sticky_note_face_{self._selected}").id
        hit = np.array([-1], dtype=np.int32)
        visible_groups = mujoco.MjvOption().geomgroup
        for local_point in self._text_ray_points:
            point = center + rotation @ local_point
            direction = point - eye
            length = float(np.linalg.norm(direction))
            result = mujoco.mj_ray(self.model, data, eye, direction / length, visible_groups, True, -1, hit)
            if hit[0] != face or result < 0 or abs(result - length) > 0.003:
                return 0.0, 0.0
        # Minimum projected text-line axis accounts for foreshortening.
        paper_height_px = min(np.linalg.norm(pixels[1] - pixels[0]), np.linalg.norm(pixels[3] - pixels[2]))
        glyph_px = paper_height_px * NOTE_GLYPH_HEIGHT / 256
        approach = min(1.0, max(0.0, (distance - 0.07) / 0.04), max(0.0, (0.40 - distance) / 0.16))
        readability = min(1.0, max(0.0, (glyph_px - 5) / 3), max(0.0, (cosine - 0.65) / 0.20))
        return approach, readability

    def capture_reading_evidence(self, model, data, cameras, image_shapes, *, camera_geometry=None):
        if model is not self.model:
            raise ValueError("Reading evidence belongs to a different model.")
        qualities = [
            (
                self._view_quality(data, camera, shape, None if camera_geometry is None else camera_geometry[camera]),
                camera,
            )
            for camera, shape in zip(cameras, image_shapes, strict=True)
        ]
        (approach, readability), camera = max(qualities, key=lambda item: (item[0][1], item[0][0]))
        token = (self._generation, self._sequence)
        self._sequence += 1
        evidence = ReadingEvidence(token, float(data.time), approach, readability, camera)
        self._captured[token] = evidence
        self._last_token = token
        return evidence

    def admit_reading_evidence(self, data, evidence):
        if (
            not isinstance(evidence, ReadingEvidence)
            or evidence.token in self._admitted
            or self._captured.pop(evidence.token, None) != evidence
        ):
            return False
        if evidence.capture_time > float(data.time) or evidence.token[0] != self._generation:
            return False
        self._admitted.add(evidence.token)
        self._admitted_times[evidence.token] = evidence.capture_time
        self._approach = max(self._approach, evidence.approach)
        self._readability = max(self._readability, evidence.readability)
        if evidence.readability == 1.0 and self._read_time is None:
            self._approach = 1.0
            self._read_time = float(data.time)
            self._read_token = evidence.token
            self._read_capture_time = evidence.capture_time
            self._read_position = data.xpos[self._object_bodies[self._command.mover]].copy()
            self._must_leave_goal = goal_xy(self._command, self._read_position, self._plan)
        return True

    def begin_observed_action(self, data, token, observed_prompt):
        self._action_after_read = bool(
            self._read_time is not None
            and token in self._admitted_times
            and token >= self._read_token
            and self._admitted_times[token] >= self._read_capture_time
            and observed_prompt == public_prompt(self._plan)
        )
        return self._action_after_read

    def evaluate_qpos_batch(self, qpos_batch):
        raise NotImplementedError("Sticky-note scoring needs delivered views and native contact history.")

    def evaluate_model_data(self, model, data):
        if self._plan is None:
            raise RuntimeError("Sticky-note scoring requires its configured episode.")
        if self._terminal_result is not None:
            return self._terminal_result
        command = self._command
        body = self._object_bodies[command.mover]
        position = data.xpos[body]
        joint = int(model.body_jntadr[body])
        dof = int(model.jnt_dofadr[joint])
        robot_contact = False
        supported = False
        support = model.geom("table_plane").id
        if command.kind == "bin":
            support = model.geom(f"sticky_bin_floor_{command.target}").id
        elif command.kind == "pad":
            support = model.geom(f"sticky_pad_geom_{command.target}").id
        force = np.zeros(6)
        for index, contact in enumerate(data.contact[: data.ncon]):
            first, second = int(contact.geom1), int(contact.geom2)
            if first not in self._object_geoms[command.mover] and second not in self._object_geoms[command.mover]:
                continue
            other = second if first in self._object_geoms[command.mover] else first
            mujoco.mj_contactForce(model, data, index, force)
            if contact.dist <= 0 or force[0] > 0.001:
                robot_contact |= other in self._grippers
                supported |= other == support and force[0] > 0.001
        current_goal = goal_xy(command, position, self._plan)
        if self._read_time is not None and self._action_after_read:
            self._touched_after_read |= robot_contact
            if self._touched_after_read and np.linalg.norm(position - self._read_position) > 0.025:
                self._manipulated = True
            if not current_goal:
                self._must_leave_goal = False
            for index, geoms in enumerate(self._object_geoms):
                if index != command.mover and any(
                    (int(c.geom1) in geoms and int(c.geom2) in self._grippers)
                    or (int(c.geom2) in geoms and int(c.geom1) in self._grippers)
                    for c in data.contact[: data.ncon]
                ):
                    self._wrong_objects.add(index)
        stable = (
            self._manipulated
            and not self._must_leave_goal
            and current_goal
            and supported
            and not robot_contact
            and np.linalg.norm(data.qvel[dof : dof + 3]) < 0.015
            and np.linalg.norm(data.qvel[dof + 3 : dof + 6]) < 0.15
        )
        if not stable:
            self._stable_since = None
        elif self._stable_since is None:
            self._stable_since = float(data.time)
        execution = bool(stable and float(data.time) - self._stable_since >= 0.25)
        self._ever_success |= execution
        reward = 0.04 * self._approach + 0.16 * self._readability + 0.80 * float(execution)
        result = TaskEvalResult(
            np.array([reward], dtype=np.float32),
            np.array([execution]),
            {
                "ever_success": np.array([self._ever_success]),
                "ever_failed": np.array([False]),
                "task_terminated": np.array([execution]),
                "read_complete": np.array([self._read_time is not None]),
                "readability_quality": np.array([self._readability]),
                "approach_quality": np.array([self._approach]),
                "execution_score": np.array([float(execution)]),
                "post_read_manipulation": np.array([self._manipulated]),
                "wrong_object_count": np.array([len(self._wrong_objects)]),
                "readability_calibrated": np.array([False]),
                "reward_components": {
                    "approach_credit": 0.04 * self._approach,
                    "readability_credit": 0.16 * self._readability,
                    "execution_credit": 0.80 * float(execution),
                },
            },
        )
        if execution:
            self._terminal_result = result
        return result

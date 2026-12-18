"""Chronological correct-cup selection and lift scoring for the shell game."""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

from abc_sim.shell_game import (
    CUP_JOINTS,
    CUP_RADIUS,
    CUP_REST_Z,
    OBJECT_HALF,
    OBJECT_JOINT,
    TABLE_Z,
    Schedule,
    validate_plan,
)
from abc_sim.task_eval.base import TaskEvalResult
from abc_sim.task_specs import SimTaskSpec

# Selection uses the upstream 2 cm movement tolerance on both translation axes.
# Contact without a movement beyond this tolerance is incidental. Actual robot
# qualification must establish that this tolerance admits stable correct grasps.
LIFT_M = 0.02
DISPLACEMENT_M = LIFT_M
TILT_COS = 0.8
CLEARANCE_M = 2 * OBJECT_HALF + 0.005


class ShellGameEvaluator:
    """Require the selected target to lift clear while other cups remain in place.

    Every native physics tick is observed after the scripted handover. Wrong-cup
    displacement, lift or tilt is a permanent terminal failure. A lateral sweep
    cannot earn success; simultaneous target and wrong-cup movement fails.
    """

    requires_step_updates = True
    requires_position_refresh = False
    evaluation_interval_steps = 1

    def __init__(self, *, model: mujoco.MjModel, spec: SimTaskSpec):
        self.spec = spec
        self._plan = None
        self.validate_model(model)
        self._cups = np.array([int(model.joint(name).qposadr[0]) for name in CUP_JOINTS])
        self._object = int(model.joint(OBJECT_JOINT).qposadr[0])
        self.reset()

    def validate_model(self, model: mujoco.MjModel) -> None:
        for name in (*CUP_JOINTS, OBJECT_JOINT):
            joint = model.joint(name)
            if model.jnt_type[joint.id] != mujoco.mjtJoint.mjJNT_FREE:
                raise ValueError(f"Shell-game joint {name!r} must be free.")

    def prepare_randomization(self, model: mujoco.MjModel, state: Any | None) -> dict | None:
        self.validate_model(model)
        if state is None:
            return None
        return validate_plan(state.metadata["shell_game"])

    def configure_episode(self, model: mujoco.MjModel, episode: dict) -> None:
        self.validate_model(model)
        self._plan = validate_plan(episode)
        schedule = Schedule(self._plan)
        self._final_positions, _ = schedule.poses(schedule.duration)
        self._slot_of = np.argsort(schedule.final_cups) + 1
        self.reset()

    def reset(self, *, nworld: int = 1) -> None:
        if nworld != 1:
            raise ValueError("Shell-game scoring requires a native single-world watch timeline.")
        self._failed = False
        self._succeeded = False
        self._chosen = -1
        self._reason = ""
        self._watch_until = None
        self._last_time = None
        self._result = self._make_result(active=False)

    def after_reset(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self._last_time = float(data.time)
        if self._plan is not None:
            # The runtime pins the final pose after the last watch physics tick.
            ticks = int(np.ceil(self._plan["watch_seconds"] / model.opt.timestep - 1e-9))
            self._watch_until = float(data.time) + ticks * model.opt.timestep

    def after_physics_step(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        now = float(data.time)
        if self._last_time is None or now < self._last_time:
            raise ValueError("Shell-game physics must follow a configured reset in time order.")
        if now == self._last_time:
            return
        self._last_time = now
        if self._plan is None or now <= self._watch_until + 1e-9:
            return
        if self._failed or self._succeeded:
            return
        n, target = self._plan["n_cups"], self._plan["start_slot"] - 1
        cups = data.qpos[self._cups[:n, None] + np.arange(7)]
        obj = data.qpos[self._object : self._object + 3]
        if not np.isfinite(cups).all() or not np.isfinite(obj).all():
            raise ValueError("Nonfinite shell-game poses cannot be scored.")
        quat = cups[:, 3:]
        norm = (quat * quat).sum(axis=1)
        if np.any(norm <= 0):
            raise ValueError("Shell-game cup quaternions must be nonzero.")
        upright = 1 - 2 * (quat[:, 1] ** 2 + quat[:, 2] ** 2) / norm
        height = cups[:, 2] - CUP_REST_Z
        displacement = np.linalg.norm(cups[:, :2] - self._final_positions[:, :2], axis=1)
        selected = (height >= LIFT_M) | (displacement >= DISPLACEMENT_M) | (upright < TILT_COS)
        wrong = selected.copy()
        wrong[target] = False
        if wrong.any():
            # A simultaneous move must record the wrong choice, not depend on
            # cup ordering or grant credit for the correct cup in that tick.
            if self._chosen < 0:
                self._chosen = int(np.flatnonzero(wrong)[0])
            self._failed = True
            self._succeeded = False
            self._reason = "wrong_cup_moved"
        elif self._chosen < 0 and selected[target]:
            self._chosen = target
        on_table = bool(abs(obj[2] - (TABLE_Z + OBJECT_HALF)) < 0.01)
        w, x, y, z = quat[target]
        axis_xy = 2 * np.asarray([x * z + w * y, y * z - w * x]) / norm[target]
        lowest_rim_height = height[target] - CUP_RADIUS * np.linalg.norm(axis_xy)
        lifted = bool(lowest_rim_height >= CLEARANCE_M and upright[target] >= TILT_COS)
        success = bool(self._chosen == target and lifted and on_table and not self._failed)
        self._succeeded |= success
        if success:
            self._reason = "correct_cup_lifted"
        self._result = self._make_result(
            active=True,
            success=success,
            lifted=lifted,
            on_table=on_table,
            upright=bool(upright[target] >= TILT_COS),
            displacement=displacement,
        )

    def _make_result(
        self,
        *,
        active: bool,
        success: bool = False,
        lifted: bool = False,
        on_table: bool = False,
        upright: bool = False,
        displacement: np.ndarray | None = None,
    ) -> TaskEvalResult:
        chosen_slot = -1 if self._chosen < 0 else int(self._slot_of[self._chosen])
        return TaskEvalResult(
            np.array([float(success)], dtype=np.float32),
            np.array([success]),
            {
                "ever_success": np.array([self._succeeded]),
                "ever_failed": np.array([self._failed]),
                "task_terminated": self._failed or self._succeeded,
                "terminal_reason": self._reason,
                "act_phase": active,
                "chosen_slot": np.array([chosen_slot]),
                "target_slot": np.array([-1 if self._plan is None else self._plan["final_slot"]]),
                "target_cup_lifted": np.array([lifted]),
                "target_cup_upright": np.array([upright]),
                "object_on_table": np.array([on_table]),
                "cup_displacement_m": [] if displacement is None else displacement.tolist(),
                "selection_displacement_m": DISPLACEMENT_M,
            },
        )

    def evaluate_model_data(self, model: mujoco.MjModel, data: mujoco.MjData) -> TaskEvalResult:
        """Read the last native-tick result without re-observing physics."""
        return self._result

    def evaluate_qpos_batch(self, qpos_batch: np.ndarray) -> TaskEvalResult:
        raise ValueError("Shell-game scoring requires the native watch/handover timeline.")

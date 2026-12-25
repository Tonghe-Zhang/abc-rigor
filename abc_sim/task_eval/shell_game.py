"""Scoring for the shell game: uncover the hidden cube without lifting or toppling any other cup."""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

from abc_sim.shell_game import CUP_JOINTS, CUP_RADIUS, CUP_REST_Z, OBJECT_HALF, OBJECT_JOINT, TABLE_Z, Schedule
from abc_sim.task_eval.base import TaskEvalResult
from abc_sim.task_specs import SimTaskSpec

LIFT_M, TILT_COS = 0.02, 0.8


class ShellGameEvaluator:
    """Success: the hiding cup no longer covers the cube (lifted clear or moved off it) and the cube is on the table.

    Lifting (>= 2 cm) or toppling any other cup first is a sticky failure (``ever_failed``), which ends the episode.
    The scripted shuffle never lifts a cup once the cube is covered, so no phase information is needed.
    """

    requires_step_updates = True  # score every control step so a brief wrong lift is not missed
    evaluate_at_control_rate = True

    def __init__(self, *, model: mujoco.MjModel, spec: SimTaskSpec):
        self.spec = spec
        adr = lambda name: int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)])
        self._cups, self._object = np.array([adr(name) for name in CUP_JOINTS]), adr(OBJECT_JOINT)
        self._plan = None
        self.reset()

    def reset(self, *, nworld: int = 1) -> None:
        self._failed = np.zeros(nworld, dtype=bool)
        self._chosen = np.full(nworld, -1)
        self._armed = np.zeros(nworld, dtype=bool)
        self._ever_success = np.zeros(nworld, dtype=bool)

    def configure_from_randomization(self, model: Any, state: Any) -> None:
        self._plan = state.metadata.get("shell_game")
        if self._plan is not None:  # slot (1-based, left to right) each cup stands on after the shuffle
            self._slot_of = np.argsort(Schedule(self._plan).final_cups) + 1

    def evaluate_qpos_batch(self, qpos_batch: np.ndarray) -> TaskEvalResult:
        q = np.asarray(qpos_batch, dtype=np.float64)
        B = q.shape[0]
        if self._plan is None:  # compiled scene without a sampled game
            return TaskEvalResult(np.zeros(B), np.zeros(B, dtype=bool), {"ever_success": np.zeros(B, dtype=bool), "ever_failed": np.zeros(B, dtype=bool)})
        if len(self._failed) != B:
            self.reset(nworld=B)
        n, target = self._plan["n_cups"], self._plan["start_slot"] - 1  # cup k starts on slot k + 1
        cups = q[:, self._cups[:n, None] + np.arange(7)]  # (B, n, 7)
        height = cups[..., 2] - CUP_REST_Z
        qx, qy = cups[..., 4], cups[..., 5]
        upright = 1 - 2 * (qx * qx + qy * qy) / np.maximum((cups[..., 3:] ** 2).sum(-1), 1e-9)  # world-z of the cup axis
        obj = q[:, self._object : self._object + 3]
        gap = np.linalg.norm(cups[:, target, :2] - obj[:, :2], axis=1)
        moved = (height > LIFT_M) | (upright < TILT_COS)
        self._armed |= ~moved.any(1) & (gap < 0.01)  # the opening hop onto the cube is not a choice
        moved &= self._armed[:, None]
        first = np.where(moved.any(1), moved.argmax(1), -1)
        self._chosen = np.where(self._chosen < 0, first, self._chosen)
        others = np.delete(moved, target, axis=1)
        self._failed |= others.any(1)
        revealed = self._armed & ((height[:, target] > 2 * OBJECT_HALF + 0.005) | (gap > CUP_RADIUS + OBJECT_HALF))
        on_table = np.abs(obj[:, 2] - (TABLE_Z + OBJECT_HALF)) < 0.01
        success = revealed & on_table & ~self._failed
        self._ever_success |= success
        final_slot = self._plan["final_slot"]
        return TaskEvalResult(success.astype(np.float32), success, {
            "ever_success": self._ever_success.copy(), "ever_failed": self._failed.copy(), "revealed": revealed, "object_on_table": on_table,
            "chosen_slot": np.where(self._chosen < 0, -1, self._slot_of[self._chosen]), "target_slot": np.full(B, final_slot),
            "target_cup_upright": upright[:, target] > TILT_COS,
            "target_cup_set_down": revealed & (height[:, target] < 0.005) & (upright[:, target] > TILT_COS)})

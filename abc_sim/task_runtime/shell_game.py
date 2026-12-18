"""Scripted reveal and shuffle followed by physical cup selection."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import mujoco

from abc_sim.shell_game import COLORS, CUP_JOINTS, MAX_CUPS, OBJECT_JOINT, WATCH_PROMPT, Schedule, act_prompt

_UPRIGHT = (1.0, 0.0, 0.0, 0.0)


class ShellGameRuntime:
    """Hold the robot through the complete watch timeline and hand over once."""

    def bind(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        joints = [model.joint(name) for name in (*CUP_JOINTS, OBJECT_JOINT)]
        if any(model.jnt_type[joint.id] != mujoco.mjtJoint.mjJNT_FREE for joint in joints):
            raise ValueError("Shell-game objects require free joints.")
        self._qpos = [int(joint.qposadr[0]) for joint in joints]
        self._dof = [int(joint.dofadr[0]) for joint in joints]
        self._cup_geoms = [model.geom(f"shell_cup_{k}_visual").id for k in range(MAX_CUPS)]
        self._object_geom = model.geom("shell_object_geom").id
        if any(value != mujoco.mjtTrn.mjTRN_JOINT for value in model.actuator_trntype):
            raise ValueError("Shell-game hold requires joint position actuators.")
        self._ctrl_qpos = model.jnt_qposadr[model.actuator_trnid[:, 0]]
        self._schedule, self._hold, self._phase = None, None, "idle"
        self._initial_randomization = None
        self._started_at = float(data.time)

    def after_reset(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        *,
        randomization: Any = None,
        episode: dict | None = None,
    ) -> None:
        plan = (
            episode
            if episode is not None
            else (None if randomization is None else randomization.metadata["shell_game"])
        )
        self._schedule = None if plan is None else Schedule(plan)
        self._initial_randomization = deepcopy(randomization)
        self._hold = data.qpos[self._ctrl_qpos].copy()
        self._started_at = float(data.time)
        self._phase = "idle" if plan is None else "watch"
        if plan is not None:
            model.geom_rgba[self._cup_geoms, :3] = COLORS[plan["cup_color"]]
            model.geom_rgba[self._object_geom, :3] = COLORS[plan["object_color"]]
            data.ctrl[:] = self._hold
            self._write(data, 0.0)
            mujoco.mj_forward(model, data)

    def retained_randomization(self) -> Any:
        """Replay the initial sampled reveal when a nonrandomized reset is requested."""
        return deepcopy(self._initial_randomization)

    def watch_phase_active(self, data: mujoco.MjData) -> bool:
        """Expose only whether scripted observation is still required."""
        return self._phase == "watch"

    def watch_phase_remaining_s(self, data: mujoco.MjData) -> float:
        """Bound remaining capture time without exposing target or swap metadata."""
        if not self.watch_phase_active(data):
            return 0.0
        return max(0.0, self._schedule.duration - (float(data.time) - self._started_at))

    def _write(self, data: mujoco.MjData, elapsed: float) -> None:
        cups, obj = self._schedule.poses(elapsed)
        for k, pos in enumerate([*cups, obj]):
            k = k if k < len(cups) else MAX_CUPS
            data.qpos[self._qpos[k] : self._qpos[k] + 7] = (*pos, *_UPRIGHT)
            data.qvel[self._dof[k] : self._dof[k] + 6] = 0.0

    def before_step(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        if self.watch_phase_active(data):
            data.ctrl[:] = self._hold
            self._write(data, float(data.time) - self._started_at)

    def after_step(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        if not self.watch_phase_active(data):
            return
        elapsed = float(data.time) - self._started_at
        self._write(data, elapsed)
        # Refresh rendered poses after the scripted writes, including the final
        # anchor. Native controls remain the held pose at this boundary.
        mujoco.mj_fwdPosition(model, data)
        if elapsed + 1e-9 >= self._schedule.duration:
            self._phase = "act"

    def observation_prompt(self) -> str:
        return act_prompt(self._schedule.plan) if self._phase == "act" else WATCH_PROMPT

    def debug_state(self) -> dict[str, Any]:
        if self._schedule is None:
            return {"phase": self._phase}
        plan = self._schedule.plan
        return {
            "phase": self._phase,
            "watch_seconds": self._schedule.duration,
            "n_cups": plan["n_cups"],
            "start_slot": plan["start_slot"],
            "final_slot": plan["final_slot"],
            "pairs": deepcopy(plan["pairs"]),
            "target_cup": self._schedule.hider,
        }

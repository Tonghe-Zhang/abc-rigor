"""Runtime for the shell game: a scripted shuffle the robot must watch, then a free phase in which it acts."""

from __future__ import annotations

from typing import Any

import mujoco

from abc_sim.shell_game import COLORS, CUP_JOINTS, MAX_CUPS, OBJECT_JOINT, WATCH_PROMPT, Schedule, act_prompt

_UPRIGHT = (1.0, 0.0, 0.0, 0.0)


class ShellGameRuntime:
    """Watch phase: cups and cube follow the plan and the arms hold their pose (actions are ignored).

    Afterwards cups and cube are ordinary free bodies and the prompt asks for the lift.
    """

    def bind(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        joint = lambda name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        geom = lambda name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        self._qpos = [int(model.jnt_qposadr[joint(name)]) for name in (*CUP_JOINTS, OBJECT_JOINT)]
        self._dof = [int(model.jnt_dofadr[joint(name)]) for name in (*CUP_JOINTS, OBJECT_JOINT)]
        self._cup_geoms = [geom(f"shell_cup_{k}_visual") for k in range(MAX_CUPS)]
        self._object_geom = geom("shell_object_geom")
        self._ctrl_qpos = model.jnt_qposadr[model.actuator_trnid[:, 0]]  # position actuators: ctrl = joint target
        self._schedule, self._hold, self._phase = None, None, "idle"

    def after_reset(self, model: mujoco.MjModel, data: mujoco.MjData, *, randomization: Any = None) -> None:
        plan = None if randomization is None else randomization.metadata.get("shell_game")
        self._schedule = None if plan is None else Schedule(plan)
        self._hold = data.qpos[self._ctrl_qpos].copy()
        self._phase = "idle" if plan is None else "watch"
        if plan is not None:
            model.geom_rgba[self._cup_geoms, :3] = COLORS[plan["cup_color"]]
            model.geom_rgba[self._object_geom, :3] = COLORS[plan["object_color"]]
            self._write(data, 0.0)
            mujoco.mj_forward(model, data)

    def _watching(self, data: mujoco.MjData) -> bool:
        return self._schedule is not None and data.time < self._schedule.duration

    def _write(self, data: mujoco.MjData, t: float) -> None:
        cups, obj = self._schedule.poses(t)
        for k, pos in enumerate([*cups, obj]):
            k = k if k < len(cups) else MAX_CUPS
            data.qpos[self._qpos[k] : self._qpos[k] + 7] = (*pos, *_UPRIGHT)
            data.qvel[self._dof[k] : self._dof[k] + 6] = 0.0

    def before_step(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        if self._watching(data):
            data.ctrl[:] = self._hold
            self._write(data, data.time)

    def after_step(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        if self._schedule is not None and data.time <= self._schedule.duration + model.opt.timestep:
            self._write(data, data.time)  # also pins the resting poses on the hand-over step
        if self._schedule is not None and not self._watching(data):
            self._phase = "act"

    def observation_prompt(self) -> str:
        return act_prompt(self._schedule.plan) if self._phase == "act" else WATCH_PROMPT

    def debug_state(self) -> dict[str, Any]:
        if self._schedule is None:
            return {"phase": self._phase}
        plan = self._schedule.plan
        return {"phase": self._phase, "watch_seconds": self._schedule.duration, "n_cups": plan["n_cups"],
                "start_slot": plan["start_slot"], "final_slot": plan["final_slot"], "pairs": plan["pairs"],
                "target_cup": self._schedule.hider}

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from typing import Any

import mujoco

from abc_sim.shell_game import CUP_JOINTS, CUP_REST_Z, MAX_CUPS, OBJECT_HALF, OBJECT_JOINT, TABLE_Z, sample_plan

from ..core import RandomizationState, SceneRandomizer

_UPRIGHT = [1.0, 0.0, 0.0, 0.0]


class ShellGameRandomizer(SceneRandomizer):
    """Sample a shell-game plan; the runtime plays it. Unused cups are parked on the floor behind the station."""

    def randomize(self, model: Any, data: Any, seed: int | None = None, request: Any | None = None) -> RandomizationState:
        if is_dataclass(request) and not isinstance(request, type):
            request = asdict(request)
        plan = sample_plan(seed, request)
        states = {CUP_JOINTS[k]: {"pos": [*plan["slots"][k], CUP_REST_Z], "quat": _UPRIGHT} for k in range(plan["n_cups"])}
        states |= {CUP_JOINTS[k]: {"pos": [-2.0 - 0.2 * k, 1.2, 0.001], "quat": _UPRIGHT} for k in range(plan["n_cups"], MAX_CUPS)}
        states[OBJECT_JOINT] = {"pos": [*plan["object_xy"], TABLE_Z + OBJECT_HALF], "quat": _UPRIGHT}
        self._apply_states(model, data, states)
        mujoco.mj_forward(model, data)
        return RandomizationState(seed=0 if seed is None else int(seed), object_states=states, metadata={"shell_game": plan})

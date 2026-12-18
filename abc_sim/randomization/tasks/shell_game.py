from __future__ import annotations

from dataclasses import asdict, is_dataclass
from typing import Any

import mujoco
import numpy as np

from abc_sim.shell_game import (
    CUP_JOINTS,
    CUP_REST_Z,
    MAX_CUPS,
    OBJECT_HALF,
    OBJECT_JOINT,
    TABLE_Z,
    sample_plan,
    validate_plan,
)

from ..core import RandomizationState, SceneRandomizer

_UPRIGHT = (1.0, 0.0, 0.0, 0.0)


def _initial_states(plan: dict) -> dict[str, dict[str, list[float]]]:
    states = {
        CUP_JOINTS[k]: {"pos": [*plan["slots"][k], CUP_REST_Z], "quat": list(_UPRIGHT)} for k in range(plan["n_cups"])
    }
    states.update(
        {
            CUP_JOINTS[k]: {"pos": [-2.0 - 0.2 * k, 1.2, 0.001], "quat": list(_UPRIGHT)}
            for k in range(plan["n_cups"], MAX_CUPS)
        }
    )
    states[OBJECT_JOINT] = {"pos": [*plan["object_xy"], TABLE_Z + OBJECT_HALF], "quat": list(_UPRIGHT)}
    return states


class ShellGameRandomizer(SceneRandomizer):
    """Sample a shell-game plan; the runtime plays it. Unused cups are parked on the floor behind the station."""

    def randomize(
        self, model: Any, data: Any, seed: int | None = None, request: Any | None = None
    ) -> RandomizationState:
        if is_dataclass(request) and not isinstance(request, type):
            request = asdict(request)
        plan = sample_plan(seed, request)
        states = _initial_states(plan)
        state = RandomizationState(
            seed=0 if seed is None else int(seed), object_states=states, metadata={"shell_game": plan}
        )
        self._validate_scene(model, state)
        self._apply_states(model, data, states)
        mujoco.mj_forward(model, data)
        return state

    def _validate_scene(self, model: Any, state: RandomizationState) -> None:
        plan = validate_plan(state.metadata["shell_game"])
        expected = _initial_states(plan)
        if state.scale_states or state.object_states.keys() != expected.keys():
            raise ValueError("Shell-game replay must contain the complete unscaled initial scene.")
        for name, pose in expected.items():
            joint = model.joint(name)
            if model.jnt_type[joint.id] != mujoco.mjtJoint.mjJNT_FREE:
                raise ValueError(f"Shell-game joint {name!r} must be free.")
            actual = state.object_states[name]
            if actual.keys() != pose.keys() or any(
                np.asarray(actual[key]).shape != np.asarray(value).shape
                or not np.allclose(actual[key], value, atol=1e-9, rtol=0)
                for key, value in pose.items()
            ):
                raise ValueError("Shell-game replay poses must match the initial reveal in the saved plan.")

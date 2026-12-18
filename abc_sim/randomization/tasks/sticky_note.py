"""Sample and replay sticky-note commands without leaking their text in prompts."""

import mujoco

from abc_sim.sticky_note import apply_plan, public_prompt, sample_plan, validate_plan

from ..core import RandomizationState, SceneRandomizer


class StickyNoteRandomizer(SceneRandomizer):
    def prepare_reset(self, *, request=None, randomize=True, seed=None, keep_arm_state=False):
        if not randomize and getattr(self._env_ref, "_last_randomization", None) is None:
            raise ValueError("Sticky-note tasks need a sampled episode or retained replay.")

    def randomize(self, model, data, seed=None, request=None):
        plan = sample_plan(0 if seed is None else seed, request)
        states = {
            f"sticky_object_{index}_joint": {"pos": position, "quat": [1, 0, 0, 0]}
            for index, position in enumerate(plan["object_positions"])
        }
        apply_plan(model, data, plan)
        self._apply_states(model, data, states)
        mujoco.mj_forward(model, data)
        return RandomizationState(
            seed=0 if seed is None else int(seed),
            object_states=states,
            metadata={"sticky_note": plan, "prompt": public_prompt(plan)},
        )

    def _validate_scene(self, model, state):
        plan = validate_plan(state.metadata["sticky_note"])
        if state.metadata["prompt"] != public_prompt(plan) or state.scale_states:
            raise ValueError("Invalid sticky-note replay prompt or scales.")
        expected = {
            f"sticky_object_{index}_joint": {"pos": position, "quat": [1, 0, 0, 0]}
            for index, position in enumerate(plan["object_positions"])
        }
        if state.object_states != expected:
            raise ValueError("Sticky-note replay poses differ from its sampled initial scene.")

    def _restore_scene(self, model, data, state):
        apply_plan(model, data, state.metadata["sticky_note"])
        self._apply_states(model, data, state.object_states)
        mujoco.mj_forward(model, data)
        return state

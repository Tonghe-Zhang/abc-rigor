"""Task-local reading evidence and action delivery for three colored notes."""

import copy

from abc_sim.sticky_note import apply_plan, public_prompt
from abc_sim.task_eval.sticky_note import StickyNoteEvaluator


class StickyNoteRuntime:
    def bind(self, model, data):
        self._source = None
        self._randomization = None
        self._texture_ids = tuple(model.texture(f"sticky_note_texture_{i}").id for i in range(3))

    def make_progress_source(self, model, spec, evaluator):
        if evaluator is None:
            evaluator = StickyNoteEvaluator(model=model, spec=spec)
        if not isinstance(evaluator, StickyNoteEvaluator):
            raise ValueError("Sticky-note runtime requires the matching evaluator.")
        self._source = evaluator
        return evaluator

    def retained_randomization(self):
        return copy.deepcopy(self._randomization)

    def after_reset(self, model, data, *, randomization=None, episode):
        self._randomization = copy.deepcopy(randomization)
        self._plan = episode
        apply_plan(model, data, episode)

    def changed_texture_ids(self):
        return self._texture_ids

    def on_task_evaluation(self, result):
        pass

    def before_step(self, model, data):
        pass

    def after_step(self, model, data):
        pass

    def observation_prompt(self):
        return public_prompt(self._plan)

    def start_observation_phase(self, data, *, paced=True):
        pass

    def observation_token(self, data):
        return self._source._last_token

    def acknowledge_observation(self, data, token):
        return token in self._source._admitted

    def capture_reading_evidence(self, model, data, cameras, image_shapes, *, camera_geometry=None):
        return self._source.capture_reading_evidence(
            model,
            data,
            cameras,
            image_shapes,
            camera_geometry=camera_geometry,
        )

    def admit_reading_evidence(self, data, evidence):
        return self._source.admit_reading_evidence(data, evidence)

    def begin_observed_action(self, data, token, observed_prompt):
        return self._source.begin_observed_action(data, token, observed_prompt)

    def debug_state(self):
        return {"phase": "execute" if self._source._read_time is not None else "read", "readability_calibrated": False}

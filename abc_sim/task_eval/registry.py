"""Task evaluator registry."""

from __future__ import annotations

from typing import TypeAlias

import mujoco

from abc_sim.task_eval.ball_tray import BallTrayBalancingEvaluator
from abc_sim.task_eval.base import TaskEvaluator
from abc_sim.task_eval.bottles import BottlesInBinEvaluator, PutBottlesInBinEvaluator
from abc_sim.task_eval.bottles_upright import BottlesUprightEvaluator
from abc_sim.task_eval.chess import ChessBoardSetupEvaluator
from abc_sim.task_eval.conveyor import ConveyorPickObjectsInBinEvaluator
from abc_sim.task_eval.count_box import CountIntoOpaqueBoxEvaluator
from abc_sim.task_eval.dishrack import DishrackEvaluator
from abc_sim.task_eval.grab_clutter import GrabClutterTargetInBoxEvaluator
from abc_sim.task_eval.inhand_transfer import InhandTransferOtherSideEvaluator
from abc_sim.task_eval.interrupted import (
    InterruptedClutterEvaluator,
    InterruptedRelativeEvaluator,
)
from abc_sim.task_eval.lego_blocks import LegoBlocksSortingEvaluator
from abc_sim.task_eval.marker_cap import MarkerCapEvaluator
from abc_sim.task_eval.marker_drawer import MarkerDrawerEvaluator
from abc_sim.task_eval.mug_tree import MugOnRackEvaluator
from abc_sim.task_eval.mug_tree_v2 import MugOnRackV2Evaluator
from abc_sim.task_eval.mugs import MugFlipUprightEvaluator
from abc_sim.task_eval.multi_drawer import (
    MultiDrawerSearchTargetInBinEvaluator,
    ShapedMultiDrawerSearchEvaluator,
)
from abc_sim.task_eval.nuts_bolts import NutsBoltsSortingEvaluator
from abc_sim.task_eval.pack_and_pour_fruit import PackAndPourFruitEvaluator
from abc_sim.task_eval.pack_suitcase import PackSuitcaseEvaluator
from abc_sim.task_eval.pour import PourBeadsInContainerEvaluator
from abc_sim.task_eval.put_relative import PutRelativeEvaluator
from abc_sim.task_eval.rl_conveyor import RLConveyorEvaluator
from abc_sim.task_eval.shape_matching import ShapeMatchingEvaluator
from abc_sim.task_eval.shell_game import ShellGameEvaluator
from abc_sim.task_eval.spell import SpellWordEvaluator
from abc_sim.task_eval.spelling_placement import FreePlacementSpellingEvaluator
from abc_sim.task_eval.spelling_placement_v2 import SpellingPlacementV2Evaluator
from abc_sim.task_eval.sticky_note import StickyNoteEvaluator
from abc_sim.task_eval.sweep import SweepAwayEvaluator
from abc_sim.task_specs import SimTaskSpec, maybe_get_task_spec

TaskEvaluatorFactory: TypeAlias = type[TaskEvaluator]


_TASK_EVALUATORS: dict[str, TaskEvaluatorFactory] = {
    "marker_cap": MarkerCapEvaluator,
    "shell_game": ShellGameEvaluator,
    "sticky_note_instruction": StickyNoteEvaluator,
    "marker_drawer": MarkerDrawerEvaluator,
    "rl_grab_clutter": InterruptedClutterEvaluator,
    "rl_put_relative": InterruptedRelativeEvaluator,
    "shape_matching": ShapeMatchingEvaluator,
    "pack_and_pour_fruit": PackAndPourFruitEvaluator,
    "pack_suitcase": PackSuitcaseEvaluator,
    "bottles_upright": BottlesUprightEvaluator,
    "bottles_in_bin": BottlesInBinEvaluator,
    "put_bottles_in_bin": PutBottlesInBinEvaluator,
    "chess_board_setup": ChessBoardSetupEvaluator,
    "conveyor_pick_objects_in_bin": ConveyorPickObjectsInBinEvaluator,
    "rl_conveyor_pick": RLConveyorEvaluator,
    "count_into_opaque_box": CountIntoOpaqueBoxEvaluator,
    "dishrack_plates_in_rack": DishrackEvaluator,
    "mug_flip_upright": MugFlipUprightEvaluator,
    "sweep_away": SweepAwayEvaluator,
    "nuts_bolts_sorting": NutsBoltsSortingEvaluator,
    "lego_blocks_sorting": LegoBlocksSortingEvaluator,
    "grab_clutter_target_in_box": GrabClutterTargetInBoxEvaluator,
    "inhand_transfer_other_side": InhandTransferOtherSideEvaluator,
    "mug_on_rack": MugOnRackEvaluator,
    "mug_on_rack_v2": MugOnRackV2Evaluator,
    "multi_drawer_target_in_bin": MultiDrawerSearchTargetInBinEvaluator,
    "multi_drawer_search_shaped_v2": ShapedMultiDrawerSearchEvaluator,
    "ball_tray_balancing": BallTrayBalancingEvaluator,
    "pour_beads_in_container": PourBeadsInContainerEvaluator,
    "put_relative": PutRelativeEvaluator,
    "spell_word": SpellWordEvaluator,
    "abc-spelling-free-placement-v1": FreePlacementSpellingEvaluator,
    "abc-spelling-placement-v2": SpellingPlacementV2Evaluator,
}


def make_task_evaluator(
    model: mujoco.MjModel,
    task: str | SimTaskSpec | None,
    options: dict[str, object] | None = None,
) -> TaskEvaluator | None:
    """Instantiate a task evaluator for a task name/spec if one is configured.

    ``options`` are extra evaluator keyword arguments (for example the flags
    that restore an earlier scoring rule); they override the spec's.
    """

    spec = task if isinstance(task, SimTaskSpec) else maybe_get_task_spec(task)
    if spec is None or spec.evaluator_name is None:
        return None

    evaluator_cls = _TASK_EVALUATORS.get(spec.evaluator_name)
    if evaluator_cls is None:
        from abc_sim.plugins import get_external_evaluator

        evaluator_cls = get_external_evaluator(spec.evaluator_name)
    if evaluator_cls is None:
        raise KeyError(f"Unknown task evaluator {spec.evaluator_name!r} for task {spec.name!r}")

    return evaluator_cls(model=model, spec=spec, **{**spec.evaluator_kwargs(), **(options or {})})

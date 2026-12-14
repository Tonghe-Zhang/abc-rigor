"""Chronological pickup-triggered clutter and relative-placement objectives."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import mujoco
import numpy as np

from abc_sim.task_eval.base import TaskEvalResult
from abc_sim.task_eval.contacts import subtree_geom_ids
from abc_sim.task_eval.put_relative import PutRelativeEvaluator


class InterruptedPickupEvaluator:
    """Own the one-shot pickup clock and task-local solved-contact evidence."""

    evaluation_interval_steps = 1
    requires_step_updates = True
    requires_position_refresh = False
    kind = ""

    def __init__(self, *, model, spec):
        self.model, self.spec = model, spec
        self._episode = None
        self.reset()

    def validate_model(self, model):
        model.geom("table_plane")
        for arm in ("left", "right"):
            model.body(f"{arm}_arm")
            for finger in ("left", "right"):
                model.joint(f"{arm}_{finger}_finger")

    def prepare_randomization(self, model, state):
        self.validate_model(model)
        if state is None:
            raise ValueError("Interrupted tasks require a recorded episode.")
        episode = copy.deepcopy(state.metadata)
        definition = episode["interruption"]
        if definition["kind"] != self.kind or not 1.0 <= definition["delay_s"] <= 2.0:
            raise ValueError("Invalid interrupted-task definition.")
        names = {obj["name"] for obj in episode["objects"]}
        if definition["first_body"] not in names:
            raise ValueError("The first pickup must name an episode object.")
        if self.kind == "clutter":
            if definition["second_body"] not in names - {definition["first_body"]}:
                raise ValueError("The second pickup must name a distinct episode object.")
        else:
            revised = definition["directive"]
            if (
                revised["mover_object"] != definition["first_body"]
                or revised["reference_object"] not in names
                or revised["reference_object"] in {definition["first_body"], episode["reference_object"]}
            ):
                raise ValueError("The revised directive needs the same mover and a new reference.")
        episode["object_states"] = copy.deepcopy(state.object_states)
        return episode

    def configure_episode(self, model, episode):
        self.model = model
        self._episode = copy.deepcopy(episode)
        definition = episode["interruption"]
        names = [definition["first_body"]]
        if self.kind == "clutter":
            names.append(definition["second_body"])
        self._bodies = [model.body(name).id for name in names]
        self._geoms = [subtree_geom_ids(model, body) for body in self._bodies]
        self._joints = [int(model.body_jntadr[body]) for body in self._bodies]
        self._table = model.geom("table_plane").id
        self._robot = set().union(*(subtree_geom_ids(model, model.body(f"{arm}_arm").id) for arm in ("left", "right")))
        self._fingers = {}
        for hand, arm in enumerate(("left", "right")):
            for side, finger in enumerate(("left", "right")):
                joint = model.joint(f"{arm}_{finger}_finger").id
                for geom in subtree_geom_ids(model, int(model.jnt_bodyid[joint])):
                    self._fingers[geom] = hand, side
        self._points = [PutRelativeEvaluator._body_extent_points(model, body) for body in self._bodies]
        if self.kind == "relative":
            revised = definition["directive"]
            self._relative = PutRelativeEvaluator(model=model, spec=self.spec)
            self._relative.configure_from_randomization(
                model,
                SimpleNamespace(metadata=revised, object_states=episode["object_states"]),
            )
        self.reset()

    def reset(self, *, nworld=1):
        if nworld != 1:
            raise ValueError("Interrupted tasks require one native physics observer per world.")
        self._first_lift_at = self._switch_at = None
        self._grasp_since = np.full(2, np.nan)
        self._origin = None
        self._previous_time = None
        self._result = TaskEvalResult(
            np.array([0.0]),
            np.array([False]),
            {
                "interruption_switched": False,
                "ever_success": np.array([False]),
            },
        )

    def after_reset(self, model, data):
        self._origin = data.xpos[self._bodies].copy()
        self._previous_time = float(data.time)

    def evaluate_qpos_batch(self, qpos_batch):
        raise NotImplementedError("Interrupted tasks require chronological solved contacts.")

    def evaluate_model_data(self, model, data):
        return self._result

    def _physical_state(self, data):
        count = len(self._bodies)
        fingers = np.zeros((count, 2, 2), dtype=bool)
        robot = np.zeros(count, dtype=bool)
        table = np.zeros(count, dtype=bool)
        other_support = np.zeros(count, dtype=bool)
        penetrating = np.zeros(count, dtype=bool)
        force = np.zeros(6)
        for c in range(data.ncon):
            contact = data.contact[c]
            g1, g2 = int(contact.geom1), int(contact.geom2)
            for index, geoms in enumerate(self._geoms):
                if (g1 in geoms) == (g2 in geoms):
                    continue
                other, sign = (g2, -1) if g1 in geoms else (g1, 1)
                mujoco.mj_contactForce(self.model, data, c, force)
                if contact.dist > 0 and force[0] <= 0:
                    continue
                robot[index] |= other in self._robot
                penetrating[index] |= contact.dist < -0.002
                if other in self._fingers and force[0] > 0.001:
                    hand, side = self._fingers[other]
                    fingers[index, hand, side] = True
                if force[0] > 0.001 and sign * contact.frame[2] > 0.5:
                    table[index] |= other == self._table
                    other_support[index] |= other != self._table and other not in self._robot
        settled = []
        within_table = []
        for body, joint, points in zip(self._bodies, self._joints, self._points):
            dof = int(self.model.jnt_dofadr[joint])
            velocity = data.qvel[dof : dof + 6]
            settled.append(np.linalg.norm(velocity[:3]) <= 0.03 and np.linalg.norm(velocity[3:]) <= 0.25)
            world = points @ data.xmat[body].reshape(3, 3).T + data.xpos[body]
            local = world - data.geom_xpos[self._table]
            within_table.append(np.all(np.abs(local[:, :2]) <= self.model.geom_size[self._table, :2] + 0.002))
        valid_table = table & ~other_support & ~robot & ~penetrating & np.asarray(settled) & np.asarray(within_table)
        lifted = (data.xpos[self._bodies, 2] >= self._origin[:, 2] + 0.05) & ~table & ~other_support & ~penetrating
        self._robot_contact = robot
        return fingers.all(axis=2).any(axis=1) & lifted, valid_table

    def after_physics_step(self, model, data):
        now = float(data.time)
        if not np.isclose(now - self._previous_time, model.opt.timestep, rtol=1e-7, atol=1e-12):
            raise ValueError("Interrupted tasks must observe every physics tick exactly once.")
        self._previous_time = now
        grasp, valid_table = self._physical_state(data)
        starts = self._grasp_since[: len(grasp)]
        starts[~grasp] = np.nan
        starts[grasp & np.isnan(starts)] = now
        held = grasp & (now >= starts + 0.05)
        if self._first_lift_at is None and held[0]:
            self._first_lift_at = now
        definition = self._episode["interruption"]
        if (
            self._first_lift_at is not None
            and self._switch_at is None
            and now >= self._first_lift_at + definition["delay_s"]
        ):
            self._switch_at = now
        self._result = self._score(data, held, valid_table)

    def _metrics(self):
        return {
            "interruption_switched": self._switch_at is not None,
            "first_lift_at_s": self._first_lift_at,
            "interruption_at_s": self._switch_at,
            "interruption_delay_s": self._episode["interruption"]["delay_s"],
        }


class InterruptedClutterEvaluator(InterruptedPickupEvaluator):
    kind = "clutter"
    reward_version = "interrupted_clutter_milestones_v4"
    deposit_hold_s = 0.5

    def prepare_randomization(self, model, state):
        episode = super().prepare_randomization(model, state)
        if episode["interruption"].get("reward_version") != self.reward_version:
            raise ValueError(f"Clutter replay requires an {self.reward_version} episode.")
        return episode

    def configure_episode(self, model, episode):
        super().configure_episode(model, episode)
        self._bin = model.body(episode["target_box_body"]).id
        self._bin_site = model.site(episode["target_box_goal_site"]).id
        self._bin_floor = model.geom(episode["target_box_floor_geom"]).id

    def reset(self, *, nworld=1):
        super().reset(nworld=nworld)
        self._task_terminated = False
        self._revised_action_started = False
        self._revised_action_at = None
        self._first_grasp_contact_retained = False
        self._return_pending = False
        self._release_pending = False
        self._outside_release_at = None
        self._coarse_return_at = None
        self._precise_return_at = None
        # Return provenance survives later loss of current physical validity.
        self._return_qualified = False
        self._returned_before_revision = False
        self._first_return_at = None
        self._second_pick_ready = False
        self._second_pick_at = None
        self._second_deposit_eligible = False
        self._second_deposit_since = None
        self._completed_at = None
        self._result.metrics.update(
            task_terminated=False,
            ever_failed=False,
            terminal_reason=None,
            first_object_in_bin=False,
            original_goal_completed=False,
            reward_version=self.reward_version,
            reward_components={
                "first_pick_credit": 0.0,
                "outside_release_credit": 0.0,
                "coarse_return_credit": 0.0,
                "precise_return_credit": 0.0,
                "completion_credit": 0.0,
                "original_goal_completion_credit": 0.0,
            },
            reward_events=self._events(),
        )

    def begin_revised_action(self, data):
        """Capture handling and return state at the first revised-action boundary."""
        if self._switch_at is None:
            raise ValueError("A revised action requires the instruction to have switched.")
        if self._revised_action_started or self._task_terminated:
            return
        self._revised_action_started = True
        self._revised_action_at = float(data.time)
        grasp, valid_table = self._physical_state(data)
        self._returned_before_revision = bool(valid_table[0] and self._return_distance(data) <= 0.05)
        handled = bool(grasp[0] or (self._first_grasp_contact_retained and self._robot_contact[0]))
        self._return_pending = handled
        self._release_pending = handled
        self._second_pick_ready = bool(self._returned_before_revision and not grasp[1])

    def _return_distance(self, data):
        return float(np.linalg.norm(data.xpos[self._bodies[0], :2] - self._origin[0, :2]))

    def _events(self):
        return {
            "revised_action_at_s": self._revised_action_at,
            "first_pick_at_s": self._first_lift_at,
            "outside_release_at_s": self._outside_release_at,
            "coarse_return_at_s": self._coarse_return_at,
            "precise_return_at_s": self._precise_return_at,
            "post_revision_return_at_s": self._first_return_at,
            "already_returned_at_revision": self._returned_before_revision,
            "second_pick_at_s": self._second_pick_at,
            "second_deposit_since_s": self._second_deposit_since,
            "completed_at_s": self._completed_at,
        }

    def _outside_bin_opening(self, data):
        """Require the first object's collision bounds to clear the bin opening."""
        body = self._bodies[0]
        world = self._points[0] @ data.xmat[body].reshape(3, 3).T + data.xpos[body]
        local = (world - data.site_xpos[self._bin_site]) @ data.site_xmat[self._bin_site].reshape(3, 3)
        lower, upper = local[:, :2].min(axis=0), local[:, :2].max(axis=0)
        extent = self.model.site_size[self._bin_site, :2]
        return bool(np.any((upper < -extent) | (lower > extent)))

    def _deposited_in_bin(self, data, index, *, full_extent=False):
        """Require containment, release and an upward support path to the bin."""
        body = self._bodies[index]
        points = data.xpos[body][None]
        if full_extent:
            points = self._points[index] @ data.xmat[body].reshape(3, 3).T + data.xpos[body]
            floor_rotation = data.geom_xmat[self._bin_floor].reshape(3, 3)
            if floor_rotation[2, 2] < 0.95:
                return False
            floor_local = (points - data.geom_xpos[self._bin_floor]) @ floor_rotation
            if np.any(floor_local[:, 2] < self.model.geom_size[self._bin_floor, 2] - 0.002):
                return False
        local = (points - data.site_xpos[self._bin_site]) @ data.site_xmat[self._bin_site].reshape(3, 3)
        if not np.all(np.abs(local) <= self.model.site_size[self._bin_site] + (0.002 if full_extent else 0.0)):
            return False
        supports = []
        force = np.zeros(6)
        for contact_index in range(data.ncon):
            contact = data.contact[contact_index]
            g1, g2 = int(contact.geom1), int(contact.geom2)
            mujoco.mj_contactForce(self.model, data, contact_index, force)
            if contact.dist > 0 and force[0] <= 0:
                continue
            if (g1 in self._geoms[index]) != (g2 in self._geoms[index]):
                other = g2 if g1 in self._geoms[index] else g1
                if other in self._robot or (full_extent and contact.dist < -0.002):
                    return False
            if force[0] <= 0.001 or abs(contact.frame[2]) <= 0.5:
                continue
            supported, supporter = (g2, g1) if contact.frame[2] > 0 else (g1, g2)
            if supporter == self._table or supporter in self._robot:
                continue
            supports.append(
                (
                    int(self.model.body_rootid[self.model.geom_bodyid[supported]]),
                    int(self.model.body_rootid[self.model.geom_bodyid[supporter]]),
                )
            )
        supported_bodies = {self._bin}
        for _ in range(len(supports)):
            additions = {body for body, support in supports if support in supported_bodies} - supported_bodies
            if not additions:
                break
            supported_bodies.update(additions)
        return body in supported_bodies

    def after_physics_step(self, model, data):
        if self._task_terminated:
            return
        if self._deposited_in_bin(data, 0):
            self._task_terminated = True
            components = dict(self._result.metrics["reward_components"])
            original_success = not self._revised_action_started
            if original_success:
                self._completed_at = float(data.time)
                components["original_goal_completion_credit"] = 1.0 - sum(components.values())
            self._result = TaskEvalResult(
                np.array([sum(components.values())]),
                np.array([original_success]),
                {
                    **self._metrics(),
                    **components,
                    "return_credit": components["coarse_return_credit"] + components["precise_return_credit"],
                    "second_pick_credit": 0.0,
                    "reward_version": self.reward_version,
                    "reward_components": components,
                    "reward_events": self._events(),
                    "ever_success": np.array([original_success]),
                    "task_terminated": True,
                    "ever_failed": not original_success,
                    "terminal_reason": "original_goal_bin_deposit" if original_success else "first_object_bin_deposit",
                    "first_object_in_bin": True,
                    "original_goal_completed": original_success,
                    "revised_action_started": self._revised_action_started,
                    "terminated_at_s": float(data.time),
                },
            )
            return
        super().after_physics_step(model, data)

    def _score(self, data, held, valid_table):
        now = float(data.time)
        self._first_grasp_contact_retained = bool(
            self._robot_contact[0] and (held[0] or self._first_grasp_contact_retained)
        )
        distance = self._return_distance(data)
        accurate_return = bool(valid_table[0] and distance <= 0.05)
        if self._revised_action_started:
            self._return_pending |= bool(held[0])
            self._release_pending |= bool(held[0])
            if self._release_pending and not self._robot_contact[0]:
                self._release_pending = False
                if self._outside_release_at is None and self._outside_bin_opening(data):
                    self._outside_release_at = now
            if self._return_pending and valid_table[0]:
                self._return_pending = False
                self._return_qualified = True
                if self._first_return_at is None:
                    self._first_return_at = now
        if self._return_qualified and valid_table[0]:
            if distance <= 0.10 and self._coarse_return_at is None:
                self._coarse_return_at = now
            if distance <= 0.05 and self._precise_return_at is None:
                self._precise_return_at = now
        eligible_return = accurate_return and (self._return_qualified or self._returned_before_revision)
        if not eligible_return:
            self._second_pick_ready = False
        elif np.isnan(self._grasp_since[1]):
            self._second_pick_ready = True
        if (
            self._revised_action_started
            and eligible_return
            and self._second_pick_ready
            and held[1]
            and self._grasp_since[1] > self._revised_action_at
        ):
            if self._second_pick_at is None:
                self._second_pick_at = now
            self._second_deposit_eligible = accurate_return
            self._second_pick_ready = False
        if not accurate_return:
            self._second_deposit_eligible = False

        second_in_bin = self._deposited_in_bin(data, 1, full_extent=True)
        dof = int(self.model.jnt_dofadr[self._joints[1]])
        velocity = data.qvel[dof : dof + 6]
        stable = np.linalg.norm(velocity[:3]) <= 0.03 and np.linalg.norm(velocity[3:]) <= 0.25
        deposit = bool(self._second_deposit_eligible and accurate_return and second_in_bin and stable)
        if not deposit:
            self._second_deposit_since = None
        elif self._second_deposit_since is None:
            self._second_deposit_since = now
        success = bool(deposit and now >= self._second_deposit_since + self.deposit_hold_s)
        components = {
            "first_pick_credit": 0.10 * (self._first_lift_at is not None),
            "outside_release_credit": 0.40 * (self._outside_release_at is not None),
            "coarse_return_credit": 0.10 * (self._coarse_return_at is not None),
            "precise_return_credit": 0.10 * (self._precise_return_at is not None),
            "completion_credit": 0.30 * success,
            "original_goal_completion_credit": 0.0,
        }
        if success:
            self._completed_at = now
            self._task_terminated = True
        return TaskEvalResult(
            np.array([sum(components.values())]),
            np.array([success]),
            {
                **self._metrics(),
                **components,
                "return_credit": components["coarse_return_credit"] + components["precise_return_credit"],
                "second_pick_credit": 0.0,
                "reward_version": self.reward_version,
                "reward_components": components,
                "reward_events": self._events(),
                "return_distance_m": distance,
                "accurate_return": accurate_return,
                "post_revision_return": self._return_qualified,
                "second_pick_eligible_return": eligible_return,
                "revised_action_started": self._revised_action_started,
                "second_object_in_bin": second_in_bin,
                "second_bin_deposit_eligible": self._second_deposit_eligible,
                "ever_success": np.array([success]),
                "task_terminated": self._task_terminated,
                "ever_failed": False,
                "terminal_reason": "second_object_bin_deposit" if success else None,
                "terminated_at_s": self._completed_at,
                "first_object_in_bin": False,
                "original_goal_completed": False,
            },
        )


class InterruptedRelativeEvaluator(InterruptedPickupEvaluator):
    kind = "relative"

    def configure_episode(self, model, episode):
        super().configure_episode(model, episode)
        self._original_relative = PutRelativeEvaluator(model=model, spec=self.spec)
        self._original_relative.configure_from_randomization(
            model,
            SimpleNamespace(metadata=episode, object_states=episode["object_states"]),
        )

    def reset(self, *, nworld=1):
        super().reset(nworld=nworld)
        self._task_terminated = False
        self._revised_action_started = False
        self._placement_pending = False
        self._result.metrics.update(
            task_terminated=False,
            ever_failed=False,
            terminal_reason=None,
            superseded_goal_satisfied=False,
            revised_action_started=False,
        )
        self._earned_result = self._result
        self._earned_at = None

    def after_reset(self, model, data):
        super().after_reset(model, data)
        self._initial_footprint = self._footprint_bounds(data)

    def _footprint_bounds(self, data):
        """World-XY bounds of the mover's projected collision-geometry corners."""
        body = self._bodies[0]
        points = self._points[0] @ data.xmat[body].reshape(3, 3).T + data.xpos[body]
        return points[:, :2].min(axis=0), points[:, :2].max(axis=0)

    def _clear_of_initial_footprint(self, data):
        lower, upper = self._footprint_bounds(data)
        initial_lower, initial_upper = self._initial_footprint
        return bool(np.any(upper < initial_lower) or np.any(initial_upper < lower))

    def begin_revised_action(self, data):
        if self._switch_at is None:
            raise ValueError("A revised action requires the instruction to have switched.")
        self._revised_action_started = True
        self._physical_state(data)
        self._placement_pending |= bool(self._robot_contact[0])

    def after_physics_step(self, model, data):
        if self._task_terminated:
            return
        super().after_physics_step(model, data)
        if not self._task_terminated and self._result.reward[0] > self._earned_result.reward[0]:
            self._earned_result = self._result
            self._earned_at = float(data.time)

    def _score(self, data, held, valid_table):
        if self._switch_at is None:
            return TaskEvalResult(
                np.array([0.0]),
                np.array([False]),
                {
                    **self._metrics(),
                    "task_terminated": False,
                    "ever_failed": False,
                    "terminal_reason": None,
                    "superseded_goal_satisfied": False,
                    "revised_action_started": False,
                },
            )
        if self._revised_action_started:
            self._placement_pending |= bool(self._robot_contact[0])
        new_placement = self._placement_pending and bool(valid_table[0])
        if new_placement:
            self._placement_pending = False
        native = self._relative.evaluate_qpos_batch(data.qpos[None])
        goal = self._relative._goal
        mover = data.xpos[self._bodies[0], :2]
        reference = data.qpos[goal["reference_adr"] : goal["reference_adr"] + 2]
        distance = float(np.linalg.norm(mover - reference))
        # Existing native scales define the full neighborhood and its falloff.
        radius = np.hypot(self._relative.along_max_m, self._relative.perp_max_m)
        approach = float(
            np.clip(
                1.0 - max(distance - radius, 0.0) / self._relative.partial_reward_range_m,
                0.0,
                1.0,
            )
        )
        along = float(native.metrics["mover_along_m"][0])
        perp = float(native.metrics["mover_perp_m"][0])
        edge = max(float(native.metrics["reference_edge_m"][0]), self._relative.along_min_m)
        boundary_error = (
            max(edge - along, 0.0)
            + max(along - self._relative.along_max_m, 0.0)
            + max(perp - min(self._relative.perp_max_m, max(along, 0.0)), 0.0)
        )
        relation = float(np.clip(1.0 - boundary_error / self._relative.partial_reward_range_m, 0.0, 1.0))
        # Wrong-side proximity earns approach only.
        relation *= valid_table[0] and along >= edge
        initial_ref = np.asarray(self._episode["object_states"][f"{goal['reference']}_joint"]["pos"])
        reference_stationary = np.linalg.norm(reference - initial_ref[:2]) <= 0.03
        relation *= reference_stationary
        success = bool(native.success[0] and valid_table[0] and reference_stationary)
        if new_placement and not success and self._clear_of_initial_footprint(data):
            original = self._original_relative.evaluate_qpos_batch(data.qpos[None])
            old_goal = self._original_relative._goal
            old_reference = data.qpos[old_goal["reference_adr"] : old_goal["reference_adr"] + 2]
            old_origin = np.asarray(self._episode["object_states"][f"{old_goal['reference']}_joint"]["pos"])
            old_reference_stationary = np.linalg.norm(old_reference - old_origin[:2]) <= 0.03
            if bool(original.success[0]) and old_reference_stationary:
                self._task_terminated = True
                return TaskEvalResult(
                    self._earned_result.reward.copy(),
                    np.array([False]),
                    {
                        **self._earned_result.metrics,
                        **self._metrics(),
                        "task_terminated": True,
                        "ever_failed": True,
                        "terminal_reason": "superseded_relative_goal",
                        "superseded_goal_satisfied": True,
                        "terminated_at_s": float(data.time),
                        "preserved_reward_at_s": self._earned_at,
                        "revised_action_started": self._revised_action_started,
                    },
                )
        return TaskEvalResult(
            np.array([0.30 * approach + 0.70 * relation]),
            np.array([success]),
            {
                **self._metrics(),
                "approach_credit": 0.30 * approach,
                "relative_placement_credit": 0.70 * relation,
                "reference_stationary": reference_stationary,
                "ever_success": np.array([success]),
                "task_terminated": False,
                "ever_failed": False,
                "terminal_reason": None,
                "superseded_goal_satisfied": False,
                "revised_action_started": self._revised_action_started,
            },
        )

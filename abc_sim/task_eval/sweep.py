"""Sweep-away task evaluator."""

from __future__ import annotations

import re
from copy import deepcopy
from itertools import product
from typing import Any

import mujoco
import numpy as np

from abc_sim.task_eval.base import TaskEvalResult
from abc_sim.task_eval.contacts import gripper_geom_ids, subtree_geom_ids
from abc_sim.task_specs import SimTaskSpec


def _quat_to_rotmat_batch(quat_batch: np.ndarray) -> np.ndarray:
    quat_batch = np.asarray(quat_batch, dtype=np.float32)
    if quat_batch.ndim != 2 or quat_batch.shape[1] != 4:
        raise ValueError(f"Expected quaternion batch shape (B, 4), got {quat_batch.shape}")

    norm = np.linalg.norm(quat_batch, axis=1, keepdims=True)
    norm = np.where(norm > 0.0, norm, 1.0)
    q = quat_batch / norm
    w, x, y, z = q.T

    return np.stack(
        [
            np.stack([1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)], axis=-1),
            np.stack([2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)], axis=-1),
            np.stack([2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)], axis=-1),
        ],
        axis=1,
    ).astype(np.float32)


_TOOL_HANDLES = ("brush_handle_grip", "dustpan_handle_grip")
_TOOL_CREDIT = 0.1
_DUSTPAN_CREDIT = 0.4
_BIN_CREDIT = 0.4
_NO_ACTOR, _BRUSH, _GRIPPER = 0, 1, 2


def _body_geom_ids(model: mujoco.MjModel, body_name: str) -> set[int]:
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body < 0:
        return set()
    return subtree_geom_ids(model, body)


def _named_geom_ids(model: mujoco.MjModel, geom_name: str) -> set[int]:
    geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
    return {int(geom)} if geom >= 0 else set()


class SweepAwayEvaluator:
    """Retain each tool-handle grasp and one pan and bin milestone per scrap.

    Each named tool handle earns 0.1 once both fingers of one gripper contact it
    together. Each active scrap earns 0.4/N for pan capture and 0.4/N for transfer.
    Pan capture requires a sustained brush arrival on the usable pan floor.
    Bin transfer requires retained tool-transport provenance and a settled,
    supported interior deposit. Hand manipulation invalidates current transport
    provenance; it never erases earned milestones. A direct robot-supported pickup
    followed by a bin deposit ends the episode at its previously earned reward.
    Qpos-only geometric scoring is available explicitly with ``staged_reward=False``.
    """

    pan_settling_seconds = 0.1
    bin_settling_seconds = 0.3
    minimum_weight_fraction = 0.5
    max_penetration_m = 0.002

    evaluation_interval_steps = 1

    def __init__(
        self,
        *,
        model: mujoco.MjModel,
        spec: SimTaskSpec,
        table_bounds: tuple[float, float, float, float] | None = None,
        active_z_min: float = -0.25,
        bin_radial_margin_m: float = 0.005,
        bin_height_margin_m: float = 0.005,
        staged_reward: bool = True,
    ) -> None:
        self.model = model
        self.spec = spec
        self.table_bounds = self._resolve_table_bounds(model, table_bounds)
        self.active_z_min = float(active_z_min)
        self.bin_radial_margin_m = float(bin_radial_margin_m)
        self.bin_height_margin_m = float(bin_height_margin_m)
        self.staged_reward = bool(staged_reward)

        self.trash_names, self._trash_qpos_addrs = self._resolve_trash_qpos_addrs(model)
        self._bin_qpos_adr = self._resolve_joint_qpos_adr(model, "bin_joint")
        self._bin_radius, self._bin_bottom_y, self._bin_top_y = self._resolve_bin_local_bounds(model)
        self._nworld = 1
        self._active_trash_mask = np.zeros((1, len(self.trash_names)), dtype=bool)
        self._fixed_active_trash_mask = False
        self._max_scraps_in_bin = np.zeros((1,), dtype=np.int32)
        self._ever_success = np.zeros((1,), dtype=bool)
        self._carried = np.zeros((1, len(self.trash_names)), dtype=bool)
        self._trash_geom_ids = [_body_geom_ids(model, name) for name in self.trash_names]
        self._gripper_geom_ids = gripper_geom_ids(model)
        self._robot_geom_ids = self._gripper_geom_ids.copy()
        for arm in ("left_arm", "right_arm"):
            self._robot_geom_ids |= _body_geom_ids(model, arm)
        self._support_geom_ids = (
            _body_geom_ids(model, "bin_container")
            | _body_geom_ids(model, "dustpan")
            | _named_geom_ids(model, "table_plane")
        )
        self._brush_geom_ids = _body_geom_ids(model, "brush")
        self._brush_head_geom_ids = _named_geom_ids(model, "brush_head") | {
            geom
            for geom in self._brush_geom_ids
            if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH
            and model.mesh(int(model.geom_dataid[geom])).name.partition("__scaled__")[0] == "brush_col0"
        }
        self._pan_geom_ids = _body_geom_ids(model, "dustpan") - _named_geom_ids(model, "dustpan_handle_grip")
        self._trash_owner = {geom: index for index, geoms in enumerate(self._trash_geom_ids) for geom in geoms}
        self._handle_owner = {
            geom: index for index, name in enumerate(_TOOL_HANDLES) for geom in _named_geom_ids(model, name)
        }
        self._finger_pairs = [
            (_body_geom_ids(model, f"{arm}_link_left_finger"), _body_geom_ids(model, f"{arm}_link_right_finger"))
            for arm in ("left", "right")
        ]
        self._trash_bodies = np.array([model.body(name).id for name in self.trash_names])
        self._pan_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "dustpan")
        self._bin_body = model.body("bin_container").id
        self._bin_geoms = _body_geom_ids(model, "bin_container")
        self._up = -np.asarray(model.opt.gravity) / np.linalg.norm(model.opt.gravity)
        self._weights = model.body_subtreemass[self._trash_bodies] * np.linalg.norm(model.opt.gravity)
        if not np.isfinite(self._weights).all() or np.any(self._weights <= 0):
            raise ValueError("Sweep requires gravity and positive scrap weights.")
        self._reset_sweep_state()

    def _reset_sweep_state(self) -> None:
        shape = (self._nworld, len(self.trash_names))
        self._last_actor = np.full(shape, _NO_ACTOR, dtype=np.int8)
        self._on_pan = np.zeros(shape, dtype=bool)
        self._pan_occupied = np.zeros(shape, dtype=bool)
        self._brushed = np.zeros(shape, dtype=bool)
        self._pan_earned = np.zeros(shape, dtype=bool)
        self._bin_earned = np.zeros(shape, dtype=bool)
        self._tools_grasped = np.zeros((self._nworld, len(_TOOL_HANDLES)), dtype=bool)
        self._arrival_valid = np.zeros(shape, dtype=bool)
        self._pan_dwell = np.zeros(shape)
        self._bin_dwell = np.zeros(shape)
        self._settled_in_bin = np.zeros(shape, dtype=bool)
        self._robot_transport = np.zeros(shape, dtype=bool)
        self._direct_robot_bin = np.zeros(shape, dtype=bool)
        self._task_terminated = False
        self._data = None
        self._previous_time = None
        self._result = None

    def reset(self, *, nworld: int = 1) -> None:
        if nworld != 1 and self.staged_reward:
            raise NotImplementedError("Sweep contact history requires single-world native physics.")
        self._nworld = int(nworld)
        self._active_trash_mask = np.zeros((self._nworld, len(self.trash_names)), dtype=bool)
        self._fixed_active_trash_mask = False
        self._max_scraps_in_bin = np.zeros((self._nworld,), dtype=np.int32)
        self._ever_success = np.zeros((self._nworld,), dtype=bool)
        self._carried = np.zeros((self._nworld, len(self.trash_names)), dtype=bool)
        self._reset_sweep_state()

    def after_reset(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Capture the initial state after native reset randomization and settling."""
        if model is not self.model:
            raise ValueError("Sweep observations must use the evaluator's model.")
        if self._nworld != 1:
            raise ValueError("Reset the sweep evaluator for one world before binding native physics.")
        self._data = data
        self._previous_time = float(data.time)
        self._measure_geometry(data)
        self._observe_model_data(data, elapsed=0.0)

    def after_physics_step(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Record one solved native tick and cache its score."""
        if model is not self.model or data is not self._data:
            raise RuntimeError("Reset sweep contact tracking before observing native physics.")
        if not np.isclose(float(data.time) - self._previous_time, model.opt.timestep, rtol=1e-7, atol=1e-12):
            raise ValueError("Sweep contact history must observe every native physics step exactly once.")
        self._previous_time = float(data.time)
        self._observe_model_data(data)

    def evaluate_model_data(self, model: mujoco.MjModel, data: mujoco.MjData) -> TaskEvalResult:
        """Read the latest observation without changing contact history or scores."""
        if model is not self.model or data is not self._data or self._result is None:
            raise RuntimeError("Reset sweep contact tracking before reading its score.")
        return deepcopy(self._result)

    def _body_vertices(self, data: mujoco.MjData, body: int) -> dict[int, np.ndarray]:
        result = {}
        for geom in subtree_geom_ids(self.model, body):
            if not (self.model.geom_contype[geom] or self.model.geom_conaffinity[geom]):
                continue
            kind = self.model.geom_type[geom]
            size = self.model.geom_size[geom]
            if kind == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = int(self.model.geom_dataid[geom])
                start, count = int(self.model.mesh_vertadr[mesh]), int(self.model.mesh_vertnum[mesh])
                vertices = self.model.mesh_vert[start : start + count]
            elif kind == mujoco.mjtGeom.mjGEOM_BOX:
                vertices = np.array(list(product((-1, 1), repeat=3))) * size
            elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                vertices = np.array(list(product((-1, 1), repeat=3))) * size[0]
            else:
                raise ValueError("Sweep collision geometry requires meshes, boxes, or spheres.")
            world = vertices @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
            result[geom] = (world - data.xpos[body]) @ data.xmat[body].reshape(3, 3)
        return result

    def _measure_geometry(self, data: mujoco.MjData) -> None:
        self._scrap_vertices = [
            np.concatenate(list(self._body_vertices(data, int(body)).values())) for body in self._trash_bodies
        ]
        self._pan_floor = set()
        if self._pan_body < 0:
            return
        geoms = self._body_vertices(data, self._pan_body)
        # These convex pieces make up the authored floor and its rear ramp.
        floor_meshes = {f"dustpan_col{i}" for i in (5, 6, 7, 14, 15)}
        for geom in geoms:
            mesh = int(self.model.geom_dataid[geom])
            if (
                self.model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH
                and self.model.mesh(mesh).name.partition("__scaled__")[0] in floor_meshes
            ):
                self._pan_floor.add(geom)
        if self._pan_floor:
            self._pan_up_axis = 1
        else:
            # Primitive native fixtures declare the usable floor explicitly.
            self._pan_floor = _named_geom_ids(self.model, "pan")
            self._pan_up_axis = 2
        if not self._pan_floor:
            raise ValueError("Sweep dustpan has no recognized usable floor geometry.")
        vertices = np.concatenate([geoms[geom] for geom in self._pan_floor])
        self._pan_lower, self._pan_upper = vertices.min(axis=0), vertices.max(axis=0)
        self._pan_plane_axes = [axis for axis in range(3) if axis != self._pan_up_axis]

    def _placement(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        count = len(self.trash_names)
        pan_inside = np.zeros(count, dtype=bool)
        pan_stable = np.zeros(count, dtype=bool)
        bin_inside = np.zeros(count, dtype=bool)
        bin_stable = np.zeros(count, dtype=bool)
        velocity, container_velocity = np.empty(6), np.empty(6)
        bin_rotation = data.xmat[self._bin_body].reshape(3, 3)
        for index, body in enumerate(self._trash_bodies):
            rotation = data.xmat[body].reshape(3, 3)
            world = self._scrap_vertices[index] @ rotation.T + data.xpos[body]
            local = (world - data.xpos[self._bin_body]) @ bin_rotation
            bin_inside[index] = (
                np.linalg.norm(local[:, [0, 2]], axis=1).max() <= self._bin_radius + self.bin_radial_margin_m
                and local[:, 1].min() >= self._bin_bottom_y - self.bin_height_margin_m
                and local[:, 1].max() <= self._bin_top_y - self.bin_height_margin_m
                and bin_rotation[:, 1] @ self._up >= 0.8
            )
            mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_BODY, int(body), velocity, 0)
            for container, stable, linear_limit, angular_limit in (
                (self._bin_body, bin_stable, 0.02, 0.3),
                (self._pan_body, pan_stable, 0.05, 0.5),
            ):
                if container < 0:
                    continue
                mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_BODY, container, container_velocity, 0)
                relative_linear = (
                    velocity[3:]
                    - container_velocity[3:]
                    - np.cross(container_velocity[:3], data.xpos[body] - data.xpos[container])
                )
                stable[index] = (
                    np.linalg.norm(relative_linear) <= linear_limit
                    and np.linalg.norm(velocity[:3] - container_velocity[:3]) <= angular_limit
                )
            if self._pan_body >= 0:
                local_center = (data.xipos[body] - data.xpos[self._pan_body]) @ data.xmat[self._pan_body].reshape(3, 3)
                axes = self._pan_plane_axes
                pan_inside[index] = (
                    np.all(local_center[axes] >= self._pan_lower[axes])
                    and np.all(local_center[axes] <= self._pan_upper[axes])
                    and local_center[self._pan_up_axis] >= self._pan_lower[self._pan_up_axis]
                )
        return pan_inside, pan_stable, bin_inside, bin_stable

    def _observe_model_data(self, data: mujoco.MjData, elapsed: float | None = None) -> None:
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            raise ValueError("Sweep poses and velocities must be finite.")
        if self._task_terminated:
            return
        elapsed = self.model.opt.timestep if elapsed is None else elapsed
        count = len(self.trash_names)
        scraps: list[set[int]] = [set() for _ in range(count)]
        handles: list[set[int]] = [set() for _ in _TOOL_HANDLES]
        pan_inside, pan_stable, bin_inside, bin_stable = self._placement(data)
        pan_load, bin_load = np.zeros(count), np.zeros(count)
        robot_load = np.zeros(count)
        bin_external_load = np.zeros(count)
        supported_by = [[] for _ in range(count)]
        penetration = np.zeros(count)
        force = np.empty(6)
        for contact_index in range(data.ncon):
            contact = data.contact[contact_index]
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if (
                g1 not in self._trash_owner
                and g2 not in self._trash_owner
                and g1 not in self._handle_owner
                and g2 not in self._handle_owner
            ):
                continue
            mujoco.mj_contactForce(self.model, data, contact_index, force)
            if not np.isfinite(force).all():
                raise ValueError("Sweep contact loads must be finite.")
            if contact.dist > 0 and np.linalg.norm(force[:3]) <= 1e-6:
                continue
            for mine, other, sign in ((g1, g2, -1), (g2, g1, 1)):
                if mine in self._handle_owner:
                    handles[self._handle_owner[mine]].add(other)
                if mine not in self._trash_owner:
                    continue
                index = self._trash_owner[mine]
                if self._trash_owner.get(other) == index:
                    continue
                scraps[index].add(other)
                penetration[index] = max(penetration[index], -float(contact.dist))
                world_force = sign * (force[:3] @ contact.frame.reshape(3, 3))
                upward = float(world_force @ self._up)
                if other in self._robot_geom_ids:
                    robot_load[index] += max(0.0, upward)
                if other in self._pan_floor:
                    rotation = data.xmat[self._pan_body].reshape(3, 3)
                    local_contact = (contact.pos - data.xpos[self._pan_body]) @ rotation
                    center = (data.xipos[self._trash_bodies[index]] - data.xpos[self._pan_body]) @ rotation
                    normal_up = sign * float(contact.frame[:3] @ rotation[:, self._pan_up_axis])
                    if normal_up > 0.5 and center[self._pan_up_axis] > local_contact[self._pan_up_axis]:
                        pan_load[index] += upward
                if other in self._bin_geoms and sign * float(contact.frame[:3] @ self._up) > 0.5:
                    bin_load[index] += upward
                if other in self._trash_owner and upward > 0:
                    supported_by[index].append((self._trash_owner[other], upward))
                elif other not in self._trash_owner and other not in self._bin_geoms:
                    bin_external_load[index] += max(0.0, upward) + np.linalg.norm(world_force - upward * self._up)
        gripper = np.array([bool(t & self._gripper_geom_ids) for t in scraps])
        unsupported = np.array([not bool(t & self._support_geom_ids) for t in scraps])
        self._carried[0] |= gripper & unsupported
        self._robot_transport[0] |= unsupported & (robot_load >= self.minimum_weight_fraction * self._weights)
        robot = np.array([bool(t & self._robot_geom_ids) for t in scraps])
        blocked, brushed_now = self._track_actors(scraps, robot)
        valid_contact = ~blocked & (penetration <= self.max_penetration_m)
        valid_bin_contact = valid_contact & (bin_external_load <= 0.02 * self._weights)
        pan_occupied = pan_inside & (pan_load >= self.minimum_weight_fraction * self._weights)
        pan_supported = pan_occupied & valid_contact
        bin_supported = bin_inside & valid_bin_contact & (bin_load >= self.minimum_weight_fraction * self._weights)
        # Upward force paths allow settled piles rooted in a real container floor.
        for _ in range(count):
            for index, supporters in enumerate(supported_by):
                pan_force = pan_load[index] + sum(load for other, load in supporters if pan_supported[other])
                occupied_force = pan_load[index] + sum(load for other, load in supporters if pan_occupied[other])
                pan_occupied[index] |= pan_inside[index] & (
                    occupied_force >= self.minimum_weight_fraction * self._weights[index]
                )
                bin_force = bin_load[index] + sum(load for other, load in supporters if bin_supported[other])
                pan_supported[index] |= (
                    pan_inside[index]
                    & valid_contact[index]
                    & (pan_force >= self.minimum_weight_fraction * self._weights[index])
                )
                bin_supported[index] |= (
                    bin_inside[index]
                    & valid_bin_contact[index]
                    & (bin_force >= self.minimum_weight_fraction * self._weights[index])
                )
        direct_deposit = bin_supported & self._robot_transport[0] & self._active_trash_mask[0]
        if self.staged_reward and direct_deposit.any():
            self._task_terminated = True
            self._direct_robot_bin[0] = direct_deposit
            earned_reward = self._result.reward.copy()
            self._result = self._score(np.asarray(data.qpos, dtype=np.float32)[None, :])
            self._result.reward[:] = earned_reward
            self._result.success[:] = False
            self._result.metrics.update(
                task_terminated=np.ones(self._nworld, dtype=bool),
                ever_failed=np.ones(self._nworld, dtype=bool),
                terminal_reason="direct_robot_bin_deposit",
                direct_robot_bin_mask=self._direct_robot_bin.copy(),
                robot_transport_mask=self._robot_transport.copy(),
            )
            return
        for index, touching in enumerate(handles):
            if any(touching & left and touching & right for left, right in self._finger_pairs):
                self._tools_grasped[0, index] = True
        arrived = pan_supported & ~self._pan_occupied[0]
        self._arrival_valid[0, arrived] = self._last_actor[0, arrived] == _BRUSH
        self._arrival_valid[0] &= pan_supported & ~blocked
        pan_eligible = pan_supported & pan_stable & self._arrival_valid[0]
        self._pan_dwell[0] = np.where(pan_eligible, self._pan_dwell[0] + elapsed, 0.0)
        captured = pan_eligible & (self._pan_dwell[0] >= self.pan_settling_seconds)
        self._robot_transport[0, captured] = False
        self._pan_earned[0] |= captured
        self._brushed[0] |= captured
        other_support = np.array(
            [
                bool(t - self._pan_geom_ids - self._bin_geoms - self._brush_geom_ids - set(self._trash_owner))
                for t in scraps
            ]
        )
        lost_transport = other_support & ~pan_supported & ~bin_supported
        self._last_actor[0, lost_transport & self._brushed[0] & ~brushed_now & ~blocked] = _NO_ACTOR
        self._brushed[0] &= ~blocked & ~lost_transport
        bin_eligible = bin_supported & bin_stable & self._brushed[0]
        self._bin_dwell[0] = np.where(bin_eligible, self._bin_dwell[0] + elapsed, 0.0)
        self._settled_in_bin[0] = bin_eligible & (self._bin_dwell[0] >= self.bin_settling_seconds)
        self._bin_earned |= self._settled_in_bin
        self._on_pan[0] = pan_supported
        self._pan_occupied[0] = pan_occupied
        self._result = self._score(np.asarray(data.qpos, dtype=np.float32)[None, :])

    def _track_actors(self, scraps: list[set[int]], robot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        brush = np.array([bool(t & self._brush_head_geom_ids) for t in scraps], dtype=bool)
        actor = self._last_actor[0]
        neighbors = [{self._trash_owner[g] for g in touched if g in self._trash_owner} for touched in scraps]
        blocked = np.zeros(len(scraps), dtype=bool)
        brushed_now = np.zeros(len(scraps), dtype=bool)
        remaining = set(range(len(scraps)))
        while remaining:
            component = {remaining.pop()}
            pending = list(component)
            while pending:
                for other in neighbors[pending.pop()] & remaining:
                    remaining.remove(other)
                    component.add(other)
                    pending.append(other)
            indices = list(component)
            if robot[indices].any():
                pusher = _GRIPPER
                blocked[indices] = True
            elif brush[indices].any():
                pusher = _BRUSH
                brushed_now[indices] = True
            else:
                pusher = int(actor[indices].max())
            actor[indices] = pusher
        return blocked, brushed_now

    def evaluate_qpos_batch(self, qpos_batch: np.ndarray) -> TaskEvalResult:
        if self.staged_reward:
            raise NotImplementedError(
                "Sweep scoring requires every native physics step and contact history. "
                "Qpos-only geometric scoring requires staged_reward=False."
            )
        return self._score(qpos_batch)

    @staticmethod
    def _normalize_trash_joint_name(joint_name: str) -> str:
        name = str(joint_name)
        return name.removesuffix("_jnt")

    def set_active_trash_joints(self, active_trash_joints_by_world: Any) -> None:
        """Fix the episode active set from sweep randomization metadata.

        ``active_trash_joints_by_world`` accepts either a single list of joint
        names for one world or a list of per-world joint-name lists.
        """

        if self._nworld == 1 and (
            not isinstance(active_trash_joints_by_world, (list, tuple))
            or (active_trash_joints_by_world and all(isinstance(item, str) for item in active_trash_joints_by_world))
        ):
            per_world = [active_trash_joints_by_world]
        else:
            per_world = list(active_trash_joints_by_world)

        if len(per_world) != self._nworld:
            raise ValueError(f"Expected active trash metadata for {self._nworld} world(s), got {len(per_world)}")

        name_to_index = {name: idx for idx, name in enumerate(self.trash_names)}
        mask = np.zeros((self._nworld, len(self.trash_names)), dtype=bool)
        for world_idx, world_joints in enumerate(per_world):
            if world_joints is None:
                continue
            for joint_name in world_joints:
                trash_name = self._normalize_trash_joint_name(joint_name)
                if trash_name not in name_to_index:
                    raise ValueError(f"Unknown sweep trash joint {joint_name!r}")
                mask[world_idx, name_to_index[trash_name]] = True

        self._active_trash_mask = mask
        self._fixed_active_trash_mask = True

    @staticmethod
    def _resolve_table_bounds(
        model: mujoco.MjModel,
        table_bounds: tuple[float, float, float, float] | None,
    ) -> tuple[float, float, float, float]:
        if table_bounds is not None:
            resolved = tuple(float(value) for value in table_bounds)
            if len(resolved) != 4:
                raise ValueError(f"table_bounds must have 4 entries, got {resolved!r}")
            return resolved

        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table_plane")
        if geom_id >= 0:
            pos = np.asarray(model.geom_pos[geom_id], dtype=np.float64)
            size = np.asarray(model.geom_size[geom_id], dtype=np.float64)
            return (
                float(pos[0] - size[0]),
                float(pos[0] + size[0]),
                float(pos[1] - size[1]),
                float(pos[1] + size[1]),
            )

        return (0.3025, 0.8975, -0.65, 0.65)

    @staticmethod
    def _resolve_joint_qpos_adr(model: mujoco.MjModel, joint_name: str) -> int:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0:
            raise ValueError(f"Joint {joint_name!r} not found in model")
        return int(model.jnt_qposadr[joint_id])

    @staticmethod
    def _resolve_trash_qpos_addrs(model: mujoco.MjModel) -> tuple[list[str], np.ndarray]:
        entries: list[tuple[int, str, int]] = []
        for joint_id in range(model.njnt):
            joint_name = model.jnt(joint_id).name
            if not joint_name:
                continue
            match = re.fullmatch(r"trash_(\d+)_jnt", joint_name)
            if match is None:
                continue
            trash_index = int(match.group(1))
            entries.append(
                (
                    trash_index,
                    f"trash_{trash_index}",
                    int(model.jnt_qposadr[joint_id]),
                )
            )

        if not entries:
            raise ValueError("No trash_*_jnt freejoints found in model")

        entries.sort(key=lambda item: item[0])
        names = [name for _, name, _ in entries]
        addrs = np.asarray([addr for _, _, addr in entries], dtype=np.int32)
        return names, addrs

    @staticmethod
    def _resolve_bin_local_bounds(model: mujoco.MjModel) -> tuple[float, float, float]:
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "gc_inner")
        if geom_id >= 0 and int(model.geom_type[geom_id]) == mujoco.mjtGeom.mjGEOM_MESH:
            mesh_id = int(model.geom_dataid[geom_id])
            start = int(model.mesh_vertadr[mesh_id])
            count = int(model.mesh_vertnum[mesh_id])
            verts = np.asarray(model.mesh_vert[start : start + count], dtype=np.float64)
            geom_rot = np.empty(9, dtype=np.float64)
            mujoco.mju_quat2Mat(geom_rot, np.asarray(model.geom_quat[geom_id], dtype=np.float64))
            geom_rot = geom_rot.reshape(3, 3)
            local_points = verts @ geom_rot.T + np.asarray(model.geom_pos[geom_id], dtype=np.float64)
            radial = np.linalg.norm(local_points[:, [0, 2]], axis=1)
            return (
                float(radial.max()),
                float(local_points[:, 1].min()),
                float(local_points[:, 1].max()),
            )

        return 0.087, -0.084, 0.118

    def _score(self, qpos_batch: np.ndarray) -> TaskEvalResult:
        qpos_batch = np.asarray(qpos_batch, dtype=np.float32)
        if qpos_batch.ndim != 2 or qpos_batch.shape[1] != self.model.nq:
            raise ValueError(f"Expected qpos batch shape (B, {self.model.nq}), got {qpos_batch.shape}")
        if qpos_batch.shape[0] != self._nworld:
            self.reset(nworld=qpos_batch.shape[0])

        trash_positions = np.stack(
            [qpos_batch[:, addr : addr + 3] for addr in self._trash_qpos_addrs],
            axis=1,
        )
        if not self._fixed_active_trash_mask:
            self._active_trash_mask |= (trash_positions[..., 0] >= 0.0) & (trash_positions[..., 2] > self.active_z_min)

        bin_pos = qpos_batch[:, self._bin_qpos_adr : self._bin_qpos_adr + 3]
        bin_quat = qpos_batch[:, self._bin_qpos_adr + 3 : self._bin_qpos_adr + 7]
        rel_world = trash_positions - bin_pos[:, None, :]
        rot_world_from_bin = _quat_to_rotmat_batch(bin_quat)
        rel_bin = np.einsum("bij,bnj->bni", np.swapaxes(rot_world_from_bin, 1, 2), rel_world)

        bin_radial = np.linalg.norm(rel_bin[..., [0, 2]], axis=-1)
        bin_height = rel_bin[..., 1]
        bin_radial_margin = self._bin_radius + self.bin_radial_margin_m - bin_radial
        bin_lower_margin = bin_height - (self._bin_bottom_y - self.bin_height_margin_m)
        bin_upper_margin = (self._bin_top_y + self.bin_height_margin_m) - bin_height
        bin_height_margin = np.minimum(bin_lower_margin, bin_upper_margin)
        in_bin_mask = (
            self._active_trash_mask & (bin_radial_margin >= 0.0) & (bin_lower_margin >= 0.0) & (bin_upper_margin >= 0.0)
        )

        x_min, x_max, y_min, y_max = self.table_bounds
        inside_table_footprint_mask = (
            (trash_positions[..., 0] >= x_min)
            & (trash_positions[..., 0] <= x_max)
            & (trash_positions[..., 1] >= y_min)
            & (trash_positions[..., 1] <= y_max)
        )
        outside_table_footprint_mask = self._active_trash_mask & ~inside_table_footprint_mask
        active_count = self._active_trash_mask.sum(axis=1).astype(np.int32)
        num_scraps_in_bin = in_bin_mask.sum(axis=1).astype(np.int32)
        num_scraps_outside_table_footprint = outside_table_footprint_mask.sum(axis=1).astype(np.int32)
        num_scraps_inside_table_footprint = (
            (self._active_trash_mask & inside_table_footprint_mask).sum(axis=1).astype(np.int32)
        )

        denom = np.maximum(active_count, 1).astype(np.float32)
        staged = self.staged_reward
        brushed = self._brushed & self._active_trash_mask
        if staged:
            pan_milestones = (self._pan_earned & self._active_trash_mask).sum(axis=1)
            bin_milestones = (self._bin_earned & self._active_trash_mask).sum(axis=1)
            reward = _TOOL_CREDIT * self._tools_grasped.sum(axis=1) + np.where(
                active_count > 0, (_DUSTPAN_CREDIT * pan_milestones + _BIN_CREDIT * bin_milestones) / denom, 0.0
            )
            success = (active_count > 0) & (bin_milestones == active_count)
        else:
            reward = np.where(active_count > 0, num_scraps_in_bin.astype(np.float32) / denom, 0.0)
            success = (active_count > 0) & (num_scraps_in_bin == active_count)
        carried_mask = self._carried & self._active_trash_mask
        reward = reward.astype(np.float32)
        self._max_scraps_in_bin = np.maximum(self._max_scraps_in_bin, num_scraps_in_bin)
        self._ever_success |= success

        scraps_in_bin = [
            [name for name, in_bin in zip(self.trash_names, world_mask) if bool(in_bin)] for world_mask in in_bin_mask
        ]
        outside_table_footprint_scraps = [
            [name for name, outside_table in zip(self.trash_names, world_mask) if bool(outside_table)]
            for world_mask in outside_table_footprint_mask
        ]
        active_scraps = [
            [name for name, active in zip(self.trash_names, world_mask) if bool(active)]
            for world_mask in self._active_trash_mask
        ]

        metrics: dict[str, Any] = {
            "num_scraps_in_bin": num_scraps_in_bin,
            "num_scraps_outside_table_footprint": num_scraps_outside_table_footprint,
            "num_scraps_inside_table_footprint": num_scraps_inside_table_footprint,
            "num_active_scraps": active_count,
            "num_scraps_carried_by_gripper": carried_mask.sum(axis=1).astype(np.int32),
            "carried_scraps": [
                [name for name, carried in zip(self.trash_names, world) if bool(carried)] for world in carried_mask
            ],
            "ever_failed": np.zeros(self._nworld, dtype=bool),
            "task_terminated": np.full(self._nworld, self._task_terminated, dtype=bool),
            "terminal_reason": None,
            "direct_robot_bin_mask": self._direct_robot_bin.copy(),
            "robot_transport_mask": self._robot_transport.copy(),
            "staged_reward": staged,
            "tool_handles": list(_TOOL_HANDLES),
            "tools_grasped": self._tools_grasped.copy(),
            "pan_milestone_mask": (self._pan_earned & self._active_trash_mask).copy(),
            "bin_milestone_mask": (self._bin_earned & self._active_trash_mask).copy(),
            "valid_transport_mask": brushed.copy(),
            "pan_settling_seconds": self._pan_dwell.copy(),
            "bin_settling_seconds": self._bin_dwell.copy(),
            "num_scraps_on_dustpan": (self._on_pan & self._active_trash_mask).sum(axis=1).astype(np.int32),
            "num_brushed_scraps_on_dustpan": (self._on_pan & brushed & ~in_bin_mask).sum(axis=1).astype(np.int32),
            "num_brushed_scraps_in_bin": (self._settled_in_bin & self._active_trash_mask).sum(axis=1).astype(np.int32),
            "max_scraps_in_bin_so_far": self._max_scraps_in_bin.copy(),
            "ever_success": self._ever_success.copy(),
            "trash_in_bin_mask": in_bin_mask,
            "trash_outside_table_footprint_mask": outside_table_footprint_mask,
            "trash_active_mask": self._active_trash_mask.copy(),
            "fixed_active_trash_mask": self._fixed_active_trash_mask,
            "scraps_in_bin": scraps_in_bin,
            "outside_table_footprint_scraps": outside_table_footprint_scraps,
            "active_scraps": active_scraps,
            "closest_bin_radial_margin": bin_radial_margin.max(axis=1).astype(np.float32),
            "closest_bin_height_margin": bin_height_margin.max(axis=1).astype(np.float32),
            "trash_names": list(self.trash_names),
            "table_bounds": self.table_bounds,
            "active_z_min": self.active_z_min,
            "bin_radius": self._bin_radius,
            "bin_bottom_y": self._bin_bottom_y,
            "bin_top_y": self._bin_top_y,
        }
        return TaskEvalResult(reward=reward, success=success, metrics=metrics)

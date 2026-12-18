"""Mug flip completion from released, stable base support."""

from __future__ import annotations

import re
from copy import deepcopy
from itertools import product

import mujoco
import numpy as np

from abc_sim.task_eval.base import TaskEvalResult
from abc_sim.task_eval.contacts import gripper_geom_ids, subtree_geom_ids
from abc_sim.task_specs import SimTaskSpec


class MugFlipUprightEvaluator:
    """Award 1/N for each mug standing independently on the table or tray floor.

    Completion requires 0.3 seconds of upright, released, stationary base
    support. Each mug is scored from its current state; toppling removes its
    completion credit. Native solved contacts are required on every tick.
    """

    evaluation_interval_steps = 1
    settling_seconds = 0.3
    max_settling_translation_m = 0.002
    max_settling_rotation_rad = np.deg2rad(2.0)
    minimum_weight_fraction = 0.8
    max_penetration_m = 0.002

    def __init__(self, *, model: mujoco.MjModel, spec: SimTaskSpec, upright_z_min: float = 0.95) -> None:
        self.model, self.spec = model, spec
        self.upright_z_min = float(upright_z_min)
        self.mug_names, self._mug_qpos_addrs = self._resolve_mug_qpos_addrs(model)
        if not self.mug_names:
            raise ValueError("Mug flip requires at least one active mug.")
        self.success_count = len(self.mug_names)
        self._bodies = np.array([model.body(name).id for name in self.mug_names])
        self._owner = {
            geom: index for index, body in enumerate(self._bodies) for geom in subtree_geom_ids(model, int(body))
        }
        self._robot = gripper_geom_ids(model)
        for name in ("left_arm", "right_arm"):
            body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            if body >= 0:
                self._robot |= subtree_geom_ids(model, body)
        self._table = model.geom("table_plane").id
        self._tray = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tray")
        self._supports = {self._table}
        if self._tray >= 0:
            self._supports |= subtree_geom_ids(model, self._tray)
        gravity = np.asarray(model.opt.gravity)
        self._weights = model.body_subtreemass[self._bodies] * np.linalg.norm(gravity)
        if not np.isfinite(self._weights).all() or np.any(self._weights <= 0):
            raise ValueError("Mug flip requires gravity and positive mug weights.")
        self._up = -gravity / np.linalg.norm(gravity)
        self.reset()

    def reset(self, *, nworld: int = 1) -> None:
        if nworld != 1:
            raise NotImplementedError("Mug flip requires a native physics observer per world.")
        self._data = self._previous_time = self._result = None
        self._settling = np.zeros(len(self.mug_names))
        self._support_impulse = np.zeros(len(self.mug_names))
        self._settling_position = np.zeros((len(self.mug_names), 3))
        self._settling_rotation = np.zeros((len(self.mug_names), 3, 3))
        self._previous_eligible = np.zeros(len(self.mug_names), dtype=bool)
        self._max_upright_mugs = 0
        self._ever_success = False

    @staticmethod
    def _resolve_mug_qpos_addrs(model: mujoco.MjModel) -> tuple[list[str], np.ndarray]:
        entries: list[tuple[int, str, int]] = []
        for joint_id in range(model.njnt):
            name = model.jnt(joint_id).name
            if not name:
                continue
            match = re.fullmatch(r"mug_(\d+)_jnt", name)
            if match is None:
                continue
            mug_index = int(match.group(1))
            entries.append((mug_index, f"mug_{mug_index}", int(model.jnt_qposadr[joint_id])))

        entries.sort(key=lambda item: item[0])
        return [name for _, name, _ in entries], np.asarray(
            [adr for _, _, adr in entries],
            dtype=np.int32,
        )

    def _collision_vertices(self, data: mujoco.MjData, body: int) -> dict[int, np.ndarray]:
        points = {}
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
            elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
                angles = np.linspace(0, 2 * np.pi, 32, endpoint=False)
                vertices = np.array(
                    [[size[0] * np.cos(a), size[0] * np.sin(a), z] for a in angles for z in (-size[1], size[1])]
                )
            else:
                raise ValueError("Mug support geometry requires mesh, box, or cylinder collisions.")
            world = vertices @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
            points[geom] = (world - data.xpos[body]) @ data.xmat[body].reshape(3, 3)
        return points

    def _measure_bases(self, data: mujoco.MjData) -> None:
        self._base_z = np.full(len(self.mug_names), np.inf)
        self._base_band = np.zeros(len(self.mug_names))
        for index, body in enumerate(self._bodies):
            vertices = np.concatenate(list(self._collision_vertices(data, int(body)).values()))
            self._base_z[index] = vertices[:, 2].min()
            self._base_band[index] = max(0.002, 0.05 * np.ptp(vertices[:, 2]))
        self._supports = {self._table}
        if self._tray >= 0:
            # Floor pieces span the tray interior and are thin along local Z.
            # Wall/rim pieces have a narrow horizontal extent or reach the rim.
            for geom, vertices in self._collision_vertices(data, self._tray).items():
                extent = np.ptp(vertices, axis=0)
                if min(extent[:2]) > 0.03 and extent[2] < 0.015:
                    self._supports.add(geom)
            if len(self._supports) == 1:
                raise ValueError("Mug flip tray has no measurable interior floor.")

    def after_reset(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        if model is not self.model:
            raise ValueError("Mug flip observer model mismatch.")
        self._data, self._previous_time = data, float(data.time)
        self._measure_bases(data)
        self._observe(data, 0.0)

    def after_physics_step(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        if model is not self.model or data is not self._data:
            raise RuntimeError("Reset mug flip tracking before observing physics.")
        elapsed = float(data.time) - self._previous_time
        if not np.isclose(elapsed, model.opt.timestep, rtol=1e-7, atol=1e-12):
            raise ValueError("Mug flip must observe every physics tick exactly once.")
        self._previous_time = float(data.time)
        self._observe(data, elapsed)

    def evaluate_model_data(self, model: mujoco.MjModel, data: mujoco.MjData) -> TaskEvalResult:
        if model is not self.model or data is not self._data or self._result is None:
            raise RuntimeError("Reset mug flip tracking before reading its score.")
        return deepcopy(self._result)

    def evaluate_qpos_batch(self, qpos_batch: np.ndarray) -> TaskEvalResult:
        raise NotImplementedError("Mug flip requires solved contacts, release and continuous settling.")

    def _observe(self, data: mujoco.MjData, elapsed: float) -> None:
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            raise ValueError("Mug flip poses and velocities must be finite.")
        count = len(self.mug_names)
        support = np.zeros(count)
        external_load = np.zeros(count)
        external_forces: list[dict[int, np.ndarray]] = [{} for _ in range(count)]
        touching_robot = np.zeros(count, dtype=bool)
        penetration = np.zeros(count)
        force = np.empty(6)
        table_rotation = data.geom_xmat[self._table].reshape(3, 3)
        for contact_index in range(data.ncon):
            contact = data.contact[contact_index]
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if g1 not in self._owner and g2 not in self._owner:
                continue
            mujoco.mj_contactForce(self.model, data, contact_index, force)
            if not np.isfinite(force).all():
                raise ValueError("Mug flip contact loads must be finite.")
            physical = contact.dist <= 0 or np.linalg.norm(force[:3]) > 1e-6
            for mine, other, sign in ((g1, g2, -1), (g2, g1, 1)):
                if mine not in self._owner or self._owner.get(other) == self._owner[mine]:
                    continue
                index = self._owner[mine]
                body = self._bodies[index]
                touching_robot[index] |= other in self._robot and physical
                penetration[index] = max(penetration[index], -float(contact.dist))
                world_force = sign * (force[:3] @ contact.frame.reshape(3, 3))
                upward = float(world_force @ self._up)
                local = (contact.pos - data.xpos[body]) @ data.xmat[body].reshape(3, 3)
                table_local = (contact.pos - data.geom_xpos[self._table]) @ table_rotation
                in_table = np.all(np.abs(table_local[:2]) <= self.model.geom_size[self._table, :2])
                base_contact = abs(local[2] - self._base_z[index]) <= self._base_band[index]
                upward_normal = sign * float(contact.frame[:3] @ self._up) >= 0.8
                if other in self._supports and base_contact and upward_normal and in_table:
                    support[index] += upward
                else:
                    other_mug = self._owner.get(other)
                    if other_mug is not None:
                        other_body = self._bodies[other_mug]
                        other_rotation = data.xmat[other_body].reshape(3, 3)
                        other_local = (contact.pos - data.xpos[other_body]) @ other_rotation
                        supporting_other_base = (
                            upward <= 0
                            and sign * float(contact.frame[:3] @ self._up) <= -0.8
                            and other_rotation[:, 2] @ self._up >= self.upright_z_min
                            and abs(other_local[2] - self._base_z[other_mug]) <= self._base_band[other_mug]
                        )
                        if supporting_other_base:
                            # This mug carries the other mug's base. Tangential
                            # friction in that downward load is not support for
                            # this mug; its own base must still bear the weight.
                            continue
                    root = int(self.model.body_rootid[self.model.geom_bodyid[other]])
                    external_forces[index].setdefault(root, np.zeros(3))
                    external_forces[index][root] += world_force
        for index, forces in enumerate(external_forces):
            for world_force in forces.values():
                # Downward loads from another mug do not help this mug stand.
                upward = float(world_force @ self._up)
                lateral = np.linalg.norm(world_force - upward * self._up)
                external_load[index] += max(0.0, upward) + lateral
        position = data.xpos[self._bodies]
        rotation = data.xmat[self._bodies].reshape(count, 3, 3)
        upright_z = rotation[:, :, 2] @ self._up
        beginning = ~self._previous_eligible
        self._settling_position[beginning] = position[beginning]
        self._settling_rotation[beginning] = rotation[beginning]
        translation = np.linalg.norm(position - self._settling_position, axis=1)
        rotation_trace = np.einsum("nij,nij->n", self._settling_rotation, rotation)
        stable = (translation <= self.max_settling_translation_m) & (
            rotation_trace >= 1.0 + 2.0 * np.cos(self.max_settling_rotation_rad)
        )
        eligible = (
            (upright_z >= self.upright_z_min)
            & ~touching_robot
            & stable
            & (support > 1e-6)
            & (external_load <= 0.02 * self._weights)
            & (penetration <= self.max_penetration_m)
        )
        continuing = eligible & self._previous_eligible
        self._settling = np.where(continuing, self._settling + elapsed, 0.0)
        # Integrate the solved load over the same continuously supported pose
        # window. Individual mesh contacts can exchange load between ticks.
        self._support_impulse = np.where(continuing, self._support_impulse + support * elapsed, 0.0)
        self._previous_eligible = eligible
        completed = (
            eligible
            & (self._settling >= self.settling_seconds)
            & (self._support_impulse >= self.minimum_weight_fraction * self._weights * self._settling)
        )
        num_upright = int(completed.sum())
        success = num_upright == count
        self._max_upright_mugs = max(self._max_upright_mugs, num_upright)
        self._ever_success |= success
        self._result = TaskEvalResult(
            reward=np.array([num_upright / count]),
            success=np.array([success]),
            metrics={
                "num_upright_mugs": np.array([num_upright]),
                "num_active_mugs": np.array([count]),
                "max_upright_mugs_so_far": np.array([self._max_upright_mugs]),
                "ever_success": np.array([self._ever_success]),
                "mug_upright_mask": completed[None, :],
                "mug_upright_z": upright_z[None, :],
                "min_mug_upright_z": np.array([upright_z.min()]),
                "mug_released": (~touching_robot)[None, :],
                "mug_stable": stable[None, :],
                "mug_base_support_n": support[None, :],
                "mug_external_support_n": external_load[None, :],
                "mug_support_impulse_ns": self._support_impulse[None, :].copy(),
                "mug_settling_translation_m": translation[None, :],
                "mug_contact_penetration_m": penetration[None, :],
                "mug_settling_seconds": self._settling[None, :].copy(),
                "upright_mugs": [[name for name, done in zip(self.mug_names, completed, strict=True) if done]],
                "mug_names": self.mug_names.copy(),
                "success_count": count,
                "upright_z_min": self.upright_z_min,
            },
        )

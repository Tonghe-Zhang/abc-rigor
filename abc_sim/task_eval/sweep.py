"""Sweep-away task evaluator."""

from __future__ import annotations

import re
from copy import deepcopy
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
_TOOL_BODIES = ("brush", "dustpan")
_TOOL_CREDIT = 0.1  # per tool, once, for a pinch on its handle
_DUSTPAN_CREDIT = 0.3  # per brushed scrap resting on the dustpan, divided by the active count
_BIN_CREDIT = 0.8  # per brushed scrap in the bin, divided by the active count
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
    """Score sweep success from active paper scraps ending inside the bin.

    Reset metadata defines the active set; without it, a scrap is active once seen in front of
    the robot (x >= 0, as the randomizer counts them) above ``active_z_min``. Unused scraps are
    parked behind the robot (x < 0) at table height, so height alone would count them.

    The scraps must be swept, not carried: by default (``fail_on_gripper_carry``)
    an active scrap that touches a gripper for ``carry_min_s`` while it touches none
    of its supports (the table, the dustpan, the bin) is carried. A carried scrap is
    disqualified for good (no dustpan or bin credit, no success) and costs
    ``carry_penalty``; with ``zero_episode_on_carry`` the whole episode instead scores
    0 (``ever_failed``). Brushing past a scrap that rests on a support does not count. Native physics hooks observe contacts after every
    solved tick; ``evaluate_model_data`` reads the cached result without
    advancing the history.

    By default (``staged_reward``) the reward follows the sweep: 0.1 per tool
    once a gripper pinches it (both fingers of one arm on its colliders), 0.3/N
    per scrap the brush swept onto the dustpan while it rests there, and 0.8/N
    per such scrap in the bin, so tools plus every scrap in the bin is 1.0. A
    scrap counts as brushed when the last thing that pushed it onto the dustpan
    was the brush, directly or through another scrap the brush pushed, or nothing
    (the moving dustpan scooped it); a
    gripper touching it afterwards cancels that until the brush sweeps it on
    again. Scraps that reach the bin any other way earn nothing and block
    success. Qpos-only scoring requires both ``staged_reward=False`` and
    ``fail_on_gripper_carry=False``, explicitly selecting geometric bin scoring.
    MJWarp replay does not support this native observer.
    """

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
        fail_on_gripper_carry: bool = True,
        staged_reward: bool = True,
        carry_min_s: float = 0.2,
        carry_penalty: float = 0.1,
        zero_episode_on_carry: bool = False,
    ) -> None:
        self.model = model
        self.spec = spec
        self.table_bounds = self._resolve_table_bounds(model, table_bounds)
        self.active_z_min = float(active_z_min)
        self.bin_radial_margin_m = float(bin_radial_margin_m)
        self.bin_height_margin_m = float(bin_height_margin_m)
        self.fail_on_gripper_carry = bool(fail_on_gripper_carry)
        self.staged_reward = bool(staged_reward)
        # A carry is gripper contact on an airborne scrap held for carry_min_s: a finger flicking a paper scrap for a
        # physics tick is not a carry (54% of RL sweep episodes tripped the per-tick rule and were zeroed). A carried
        # scrap can never earn dustpan or bin credit, blocks success and costs carry_penalty (reward floors at 0);
        # tool and other scrap credit stay. zero_episode_on_carry restores the old whole-episode zero.
        self.carry_min_s = float(carry_min_s)
        self.carry_penalty = float(carry_penalty)
        self.zero_episode_on_carry = bool(zero_episode_on_carry)
        if not np.isfinite(self.carry_min_s) or self.carry_min_s < 0.0 or not 0.0 <= self.carry_penalty <= 1.0:
            raise ValueError("carry_min_s must be >= 0 and carry_penalty in [0, 1]")

        self.trash_names, self._trash_qpos_addrs = self._resolve_trash_qpos_addrs(model)
        self._bin_qpos_adr = self._resolve_joint_qpos_adr(model, "bin_joint")
        self._bin_radius, self._bin_bottom_y, self._bin_top_y = self._resolve_bin_local_bounds(model)
        self._nworld = 1
        self._active_trash_mask = np.zeros((1, len(self.trash_names)), dtype=bool)
        self._fixed_active_trash_mask = False
        self._max_scraps_in_bin = np.zeros((1,), dtype=np.int32)
        self._ever_success = np.zeros((1,), dtype=bool)
        self._carried = np.zeros((1, len(self.trash_names)), dtype=bool)
        self._carry_started_at = np.full((1, len(self.trash_names)), np.nan)
        self._trash_geom_ids = [_body_geom_ids(model, name) for name in self.trash_names]
        self._gripper_geom_ids = gripper_geom_ids(model)
        self._support_geom_ids = (
            _body_geom_ids(model, "bin_container") | _body_geom_ids(model, "dustpan") | _named_geom_ids(model, "table_plane")
        )
        self._brush_geom_ids = _body_geom_ids(model, "brush")
        self._pan_geom_ids = _body_geom_ids(model, "dustpan") - _named_geom_ids(model, "dustpan_handle_grip")
        # A grasp is both fingers of one arm on any collider of the tool. The brush's named handle_grip box sits
        # away from where experts hold it (their fingers pinch its unnamed handle meshes): requiring that box
        # credited the brush in 3 of 22 expert sweeps, against 22 of 22 for any brush collider.
        self._handle_geom_ids = [
            {g for g in _body_geom_ids(model, body) if model.geom_contype[g] or model.geom_conaffinity[g]}
            | _named_geom_ids(model, name)
            for body, name in zip(_TOOL_BODIES, _TOOL_HANDLES)
        ]
        self._trash_owner = {geom: index for index, geoms in enumerate(self._trash_geom_ids) for geom in geoms}
        # Contact keys: 0..n-1 are scraps, n.. are tool handles.
        self._contact_owner = {
            **self._trash_owner,
            **{geom: len(self.trash_names) + index for index, geoms in enumerate(self._handle_geom_ids) for geom in geoms},
        }
        # One (left finger, right finger) pair per arm; a pinch needs both of one pair.
        self._finger_pairs = [
            (_body_geom_ids(model, f"{arm}_link_left_finger"), _body_geom_ids(model, f"{arm}_link_right_finger"))
            for arm in ("left", "right")
        ]
        self._reset_sweep_state()

    def _reset_sweep_state(self) -> None:
        shape = (self._nworld, len(self.trash_names))
        self._last_actor = np.full(shape, _NO_ACTOR, dtype=np.int8)
        self._on_pan = np.zeros(shape, dtype=bool)
        self._brushed = np.zeros(shape, dtype=bool)
        self._tools_grasped = np.zeros((self._nworld, len(_TOOL_HANDLES)), dtype=bool)
        self._data = None
        self._previous_time = None
        self._result = None

    def reset(self, *, nworld: int = 1) -> None:
        if nworld != 1 and (self.staged_reward or self.fail_on_gripper_carry):
            raise NotImplementedError("Sweep contact history requires single-world native physics.")
        self._nworld = int(nworld)
        self._active_trash_mask = np.zeros((self._nworld, len(self.trash_names)), dtype=bool)
        self._fixed_active_trash_mask = False
        self._max_scraps_in_bin = np.zeros((self._nworld,), dtype=np.int32)
        self._ever_success = np.zeros((self._nworld,), dtype=bool)
        self._carried = np.zeros((self._nworld, len(self.trash_names)), dtype=bool)
        self._carry_started_at = np.full((self._nworld, len(self.trash_names)), np.nan)
        self._reset_sweep_state()

    def after_reset(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Capture the initial state after native reset randomization and settling."""
        if model is not self.model:
            raise ValueError("Sweep observations must use the evaluator's model.")
        if self._nworld != 1:
            raise ValueError("Reset the sweep evaluator for one world before binding native physics.")
        self._data = data
        self._previous_time = float(data.time)
        self._observe_model_data(data)

    def after_physics_step(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Record one solved native tick and cache its score."""
        if model is not self.model or data is not self._data:
            raise RuntimeError("Reset sweep contact tracking before observing native physics.")
        if not np.isclose(
            float(data.time) - self._previous_time, model.opt.timestep, rtol=1e-7, atol=1e-12
        ):
            raise ValueError("Sweep contact history must observe every native physics step exactly once.")
        self._previous_time = float(data.time)
        self._observe_model_data(data)

    def evaluate_model_data(self, model: mujoco.MjModel, data: mujoco.MjData) -> TaskEvalResult:
        """Read the latest observation without changing contact history or scores."""
        if model is not self.model or data is not self._data or self._result is None:
            raise RuntimeError("Reset sweep contact tracking before reading its score.")
        return deepcopy(self._result)

    def _observe_model_data(self, data: mujoco.MjData) -> None:
        num_trash = len(self.trash_names)
        touching: list[set[int]] = [set() for _ in range(num_trash + len(_TOOL_HANDLES))]
        owner = self._contact_owner
        for contact in data.contact[: data.ncon]:
            for mine, other in ((int(contact.geom1), int(contact.geom2)), (int(contact.geom2), int(contact.geom1))):
                if mine in owner:
                    touching[owner[mine]].add(other)
        scraps = touching[:num_trash]
        carried = np.array(
            [bool(t & self._gripper_geom_ids) and not (t & self._support_geom_ids) for t in scraps], dtype=bool
        )
        now = float(data.time)
        started = self._carry_started_at[0]
        started[carried & np.isnan(started)] = now
        started[~carried] = np.nan
        self._carried[0] |= carried & (now - np.where(np.isnan(started), now, started) >= self.carry_min_s - 1e-9)
        self._track_sweep(scraps, touching[num_trash:])
        self._result = self._score(np.asarray(data.qpos, dtype=np.float32)[None, :])

    def _track_sweep(self, scraps: list[set[int]], handles: list[set[int]]) -> None:
        for index, touched in enumerate(handles):
            if any(touched & left and touched & right for left, right in self._finger_pairs):
                self._tools_grasped[0, index] = True
        gripper = np.array([bool(t & self._gripper_geom_ids) for t in scraps], dtype=bool)
        brush = np.array([bool(t & self._brush_geom_ids) for t in scraps], dtype=bool)
        on_pan = np.array([bool(t & self._pan_geom_ids) for t in scraps], dtype=bool)
        actor = self._last_actor[0]
        neighbors = [set() for _ in scraps]
        for index, touched in enumerate(scraps):
            for other in {self._trash_owner[g] for g in touched if g in self._trash_owner}:
                neighbors[index].add(other)
                neighbors[other].add(index)
        # Resolve each complete contact component before assigning dustpan arrival credit.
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
            if gripper[indices].any():
                pusher = _GRIPPER
            elif brush[indices].any():
                pusher = _BRUSH
            else:
                pusher = int(actor[indices].max())
            actor[indices] = pusher
        arrived = on_pan & ~self._on_pan[0]
        # Tool-moved arrivals count: brushed, or scooped by the moving dustpan with no other pusher (an expert sweep
        # lost a binned scrap that way). A gripper push never counts, and gripper contact later cancels the credit.
        self._brushed[0, arrived] = actor[arrived] != _GRIPPER
        self._brushed[0, actor == _GRIPPER] = False
        self._on_pan[0] = on_pan

    def evaluate_qpos_batch(self, qpos_batch: np.ndarray) -> TaskEvalResult:
        if self.staged_reward or self.fail_on_gripper_carry:
            raise NotImplementedError(
                "Sweep scoring requires every native physics step and contact history. "
                "Qpos-only geometric scoring requires staged_reward=False and fail_on_gripper_carry=False."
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
            or (
                active_trash_joints_by_world
                and all(isinstance(item, str) for item in active_trash_joints_by_world)
            )
        ):
            per_world = [active_trash_joints_by_world]
        else:
            per_world = list(active_trash_joints_by_world)

        if len(per_world) != self._nworld:
            raise ValueError(
                f"Expected active trash metadata for {self._nworld} world(s), got {len(per_world)}"
            )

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
            raise ValueError(
                f"Expected qpos batch shape (B, {self.model.nq}), got {qpos_batch.shape}"
            )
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
            self._active_trash_mask
            & (bin_radial_margin >= 0.0)
            & (bin_lower_margin >= 0.0)
            & (bin_upper_margin >= 0.0)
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
            self._active_trash_mask & inside_table_footprint_mask
        ).sum(axis=1).astype(np.int32)

        denom = np.maximum(active_count, 1).astype(np.float32)
        staged = self.staged_reward
        carried_mask = self._carried & self._active_trash_mask
        brushed = self._brushed & self._active_trash_mask
        if self.fail_on_gripper_carry and not self.zero_episode_on_carry:
            brushed &= ~carried_mask  # a carried scrap is disqualified for good
        if staged:
            brushed_in_bin = (in_bin_mask & brushed).sum(axis=1)
            brushed_on_pan = (self._on_pan & brushed & ~in_bin_mask).sum(axis=1)
            reward = _TOOL_CREDIT * self._tools_grasped.sum(axis=1) + np.where(
                active_count > 0, (_DUSTPAN_CREDIT * brushed_on_pan + _BIN_CREDIT * brushed_in_bin) / denom, 0.0
            )
            success = (active_count > 0) & (brushed_in_bin == active_count)
        else:
            uncarried_in_bin = (in_bin_mask & ~carried_mask).sum(axis=1) if self.fail_on_gripper_carry else num_scraps_in_bin
            reward = np.where(active_count > 0, uncarried_in_bin.astype(np.float32) / denom, 0.0)
            success = (active_count > 0) & (num_scraps_in_bin == active_count)
        carry = carried_mask.any(axis=1) if self.fail_on_gripper_carry else np.zeros_like(success)
        success &= ~carry
        failed = carry & self.zero_episode_on_carry
        if self.zero_episode_on_carry:
            reward = np.where(failed, 0.0, reward)
        elif self.fail_on_gripper_carry:
            reward = np.maximum(reward - self.carry_penalty * carried_mask.sum(axis=1), 0.0)
        reward = np.asarray(reward, dtype=np.float32)
        self._max_scraps_in_bin = np.maximum(self._max_scraps_in_bin, num_scraps_in_bin)
        self._ever_success |= success

        scraps_in_bin = [
            [name for name, in_bin in zip(self.trash_names, world_mask) if bool(in_bin)]
            for world_mask in in_bin_mask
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
            "ever_failed": failed.copy(),
            "staged_reward": staged,
            "tools_grasped": self._tools_grasped.copy(),
            "num_scraps_on_dustpan": (self._on_pan & self._active_trash_mask).sum(axis=1).astype(np.int32),
            "num_brushed_scraps_on_dustpan": (self._on_pan & brushed & ~in_bin_mask).sum(axis=1).astype(np.int32),
            "num_brushed_scraps_in_bin": (in_bin_mask & brushed).sum(axis=1).astype(np.int32),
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

"""Seeded compatible marker/cap products and exact physical-model replay."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import asdict

import mujoco
import numpy as np

from ..assets.marker_cap import build_marker_cap, design_from_metadata, sample_design
from ..core import PerturbRange, RandomizationState, SceneRandomizer, _resolve_scene_xml_paths


class MarkerCapRandomizer(SceneRandomizer):
    """Rebuild geometry, masses and contact materials before each episode."""

    perturbations = [PerturbRange(name, delta_x=(0, 0), delta_y=(0, 0)) for name in ("marker_joint", "cap_joint")]

    def prepare_reset(self, *, request=None, randomize=True, seed=None, keep_arm_state=False):
        if request:
            raise ValueError("Marker capping accepts a seed or exact replay, without additional options.")

    def _reload_scene(self, design):
        env = self._env_ref
        if env is None:
            raise RuntimeError("Marker-cap product randomization requires a bound environment.")
        root = ET.fromstring(self._base_scene_xml_string)
        asset, world = root.find("asset"), root.find("worldbody")
        for parent in (asset, world):
            for element in list(parent):
                if element.get("name", "").startswith(
                    ("marker_", "cap_wall_", "cap_blind_", "cap_shell_", "cap_rim_seam_", "cap_end_seam_")
                ):
                    parent.remove(element)
        assets, bodies = build_marker_cap(design)
        asset.extend(assets)
        world.extend(bodies)
        root.find("./keyframe/key[@name='home']").attrib.pop("qpos", None)
        xml = _resolve_scene_xml_paths(ET.tostring(root, encoding="unicode"), self._base_scene_xml_dir)
        robot = env._get_reset_robot_qpos()
        if xml != env._scene_xml_string:
            env.reload_from_xml(xml)
        env._set_robot_qpos(robot)

    @staticmethod
    def _pose(rng, y, z, axial_center):
        yaw = float(rng.uniform(-np.pi, np.pi))
        yaw_quat = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        quat = np.empty(4)
        mujoco.mju_mulQuat(quat, yaw_quat, np.array([np.sqrt(0.5), 0, np.sqrt(0.5), 0]))
        center = np.array([rng.uniform(0.48, 0.72), y, z])
        position = center - axial_center * np.array([np.cos(yaw), np.sin(yaw), 0])
        return {"pos": position.tolist(), "quat": quat.tolist()}

    def _footprints_in_bounds(self, states, design):
        bounds = np.array(self.table_bounds).reshape(2, 2)
        for joint, axial_center, half_length, radius in (
            (
                "marker_joint",
                design.insertion_depth - design.marker_length / 2,
                design.marker_length / 2,
                design.barrel_radius,
            ),
            (
                "cap_joint",
                design.cap_length / 2,
                design.cap_length / 2,
                design.cap_outer_radius / np.cos(np.pi / 24) + 0.002,
            ),
        ):
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, np.array(states[joint]["quat"]))
            axis = rotation.reshape(3, 3)[:, 2]
            center = np.array(states[joint]["pos"]) + axial_center * axis
            extent = half_length * np.abs(axis[:2]) + radius
            if np.any(center[:2] - extent < bounds[:, 0]) or np.any(center[:2] + extent > bounds[:, 1]):
                return False
        return True

    def randomize(self, model, data, seed=None, request=None):
        self.prepare_reset(request=request)
        rng = np.random.default_rng(seed)
        product_seed = int(rng.integers(0, 2**31))
        design = sample_design(product_seed)
        self._reload_scene(design)
        model, data = self._env_ref.model, self._env_ref.data
        table_height = float(model.geom("table_plane").pos[2])
        for _ in range(self.max_tries):
            side = int(rng.choice((-1, 1)))
            states = {
                "marker_joint": self._pose(
                    rng,
                    side * rng.uniform(0.14, 0.30),
                    table_height + design.barrel_radius + 0.00025,
                    design.insertion_depth - design.marker_length / 2,
                ),
                "cap_joint": self._pose(
                    rng,
                    -side * rng.uniform(0.14, 0.30),
                    table_height + design.cap_outer_radius / np.cos(np.pi / 24) + 0.00025,
                    design.cap_length / 2,
                ),
            }
            if not self._footprints_in_bounds(states, design):
                continue
            self._apply_states(model, data, states)
            mujoco.mj_forward(model, data)
            if self._contacts_ok(model, data):
                return RandomizationState(
                    seed=seed or 0,
                    object_states=states,
                    metadata={
                        "marker_cap_design": asdict(design),
                        "product_seed": product_seed,
                        "marker_cap_asset_version": 2,
                        "marker_start_side": "negative_y" if side < 0 else "positive_y",
                    },
                )
        self._raise_sampling_failure(seed)

    def _validate_scene(self, model, state):
        if state.metadata["marker_cap_asset_version"] != 2:
            raise ValueError("Marker-cap replay requires asset version 2 (tapered nose); older assets are unsupported.")
        design_from_metadata(state.metadata["marker_cap_design"])
        if state.scale_states or set(state.object_states) != {"marker_joint", "cap_joint"}:
            raise ValueError("Marker-cap replay requires exactly two free-body poses and no scales.")
        for pose in state.object_states.values():
            position, quaternion = np.asarray(pose["pos"]), np.asarray(pose["quat"])
            if position.shape != (3,) or not np.isfinite(position).all():
                raise ValueError("Marker-cap positions must be finite 3-vectors.")
            if (
                quaternion.shape != (4,)
                or not np.isfinite(quaternion).all()
                or not np.isclose(np.linalg.norm(quaternion), 1)
            ):
                raise ValueError("Marker-cap orientations must be unit wxyz quaternions.")

    def _restore_scene(self, model, data, state):
        self._reload_scene(design_from_metadata(state.metadata["marker_cap_design"]))
        model, data = self._env_ref.model, self._env_ref.data
        self._apply_states(model, data, state.object_states)
        mujoco.mj_forward(model, data)
        return state

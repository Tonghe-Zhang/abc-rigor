"""Physics-tick marker capping with directed entry and earned stage rewards."""

from __future__ import annotations

from copy import deepcopy

import mujoco
import numpy as np

from abc_sim.task_eval.base import TaskEvalResult
from abc_sim.task_eval.contacts import subtree_geom_ids


class MarkerCapEvaluator:
    """Track real pinch contacts, legal insertion, seating and released placement."""

    evaluation_interval_steps = 1
    reward_version = "marker-cap-broad-approach-max-v3"

    def __init__(self, *, model, spec, seat_dwell_s=0.3, placement_dwell_s=0.3):
        if not np.isfinite([seat_dwell_s, placement_dwell_s]).all() or min(seat_dwell_s, placement_dwell_s) <= 0:
            raise ValueError("Marker-cap dwell durations must be finite and positive.")
        self.model, self.spec = model, spec
        self.seat_dwell_s, self.placement_dwell_s = float(seat_dwell_s), float(placement_dwell_s)
        self._bodies = [model.body(name).id for name in ("marker_body", "marker_cap")]
        self._geoms = [subtree_geom_ids(model, body) for body in self._bodies]
        self._owner = {geom: owner for owner, geoms in enumerate(self._geoms) for geom in geoms}
        self._table = model.geom("table_plane").id
        self._sites = {
            name: model.site(name).id for name in ("marker_tip", "marker_shoulder", "cap_mouth", "cap_inner_end")
        }
        self._nose = float(model.site("marker_nose_base").size[0])
        self._nose_tip = float(model.site("marker_nose_end").size[0])
        self._nib = float(model.geom("marker_nib_collision").size[0])
        self._bore = float(model.site("cap_mouth").size[0])
        self._mouth_radius = float(model.site("cap_profile_mouth").size[0])
        self._chamfer_depth = float(model.site("cap_profile_bore").pos[2])
        self._depth = float(model.site("marker_tip").pos[2])
        self._cavity = float(model.site("cap_inner_end").pos[2])
        self._collar_length = float(model.site("marker_nose_end").pos[2])
        if not 0 < self._nib < self._nose_tip < self._nose < self._bore or self._cavity <= self._depth:
            raise ValueError("Marker-cap geometry requires a compatible bore and positive nib end clearance.")
        if (
            self._mouth_radius <= self._bore
            or not 0 < self._chamfer_depth < self._cavity
            or not np.isclose(model.site("cap_profile_bore").size[0], self._bore, rtol=0, atol=1e-12)
        ):
            raise ValueError("Marker-cap profile sites must describe the authored chamfer and straight bore.")
        wall_thickness = float(2 * model.geom("cap_blind_end").size[1])
        self.penetration_tolerance_m = min(wall_thickness / 4, (self._bore - self._nose) / 2)
        self._fingers = [
            [
                subtree_geom_ids(model, int(model.jnt_bodyid[model.joint(f"{arm}_{finger}_finger").id]))
                for finger in ("left", "right")
            ]
            for arm in ("left", "right")
        ]
        self._robot = set().union(*(subtree_geom_ids(model, model.body(f"{arm}_arm").id) for arm in ("left", "right")))
        self.reset()

    def reset(self, *, nworld=1):
        if nworld != 1:
            raise NotImplementedError("Marker capping requires native per-physics-step observation.")
        self._data = self._previous_time = self._previous_tip = self._result = None
        self._previous_shoulder = None
        self._previous_geometry_valid = False
        self._entry_valid = self._grasp_latched = self._seated_once = self._placed = False
        self._seat_time = self._placement_time = self._grasp_time = 0.0
        self._best_cap_credit = 0.0
        self._events = []

    def after_reset(self, model, data):
        if model is not self.model:
            raise ValueError("Marker-cap observer model mismatch.")
        self._data, self._previous_time = data, float(data.time)
        self._observe(data, 0.0)

    def after_physics_step(self, model, data):
        if model is not self.model or data is not self._data:
            raise RuntimeError("Reset marker-cap tracking before observing physics.")
        elapsed = float(data.time) - self._previous_time
        if not np.isclose(elapsed, model.opt.timestep, rtol=1e-7, atol=1e-12):
            raise ValueError("Marker capping must observe every physics tick exactly once.")
        self._previous_time = float(data.time)
        self._observe(data, elapsed)

    def evaluate_model_data(self, model, data):
        if model is not self.model or data is not self._data or self._result is None:
            raise RuntimeError("Reset marker-cap tracking before reading its score.")
        return deepcopy(self._result)

    def evaluate_qpos_batch(self, qpos_batch):
        raise NotImplementedError("Marker capping requires chronological mouth entry and solved contacts.")

    def _contacts(self, data):
        pinches = np.zeros((2, 2, 2), dtype=bool)
        pinch_normals = np.zeros((2, 2, 2, 3))
        robot_touch = np.zeros(2, dtype=bool)
        table_load = 0.0
        penetration = 0.0
        force = np.empty(6)
        for index in range(data.ncon):
            contact = data.contact[index]
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if g1 not in self._owner and g2 not in self._owner:
                continue
            mujoco.mj_contactForce(self.model, data, index, force)
            if not np.isfinite(force).all():
                raise ValueError("Marker-cap contact force must be finite.")
            if g1 in self._owner and g2 in self._owner and self._owner[g1] != self._owner[g2]:
                penetration = max(penetration, -float(contact.dist))
            for mine, other, sign in ((g1, g2, -1), (g2, g1, 1)):
                if mine not in self._owner:
                    continue
                owner = self._owner[mine]
                if contact.dist <= 0 or force[0] > 0.001:
                    robot_touch[owner] |= other in self._robot
                if other == self._table:
                    table_load += sign * float(np.dot(force[:3], contact.frame.reshape(3, 3) @ [0, 0, 1]))
                if force[0] > 0.02:
                    for arm in range(2):
                        for finger in range(2):
                            if other in self._fingers[arm][finger]:
                                pinches[owner, arm, finger] = True
                                pinch_normals[owner, arm, finger] += sign * force[0] * contact.frame[:3]
        opposing = np.einsum("oaj,oaj->oa", pinch_normals[:, :, 0], pinch_normals[:, :, 1])
        magnitudes = np.linalg.norm(pinch_normals, axis=3).prod(axis=2)
        held = pinches.all(axis=2) & (opposing < -0.25 * magnitudes)
        dual = (held[0, 0] and held[1, 1]) or (held[0, 1] and held[1, 0])
        return bool(dual), robot_touch, table_load, penetration

    def _inserted_envelope(self, shoulder, axis, *, radial_tolerance=0.00005):
        """Enclose the inserted frustum cross sections and rounded nib."""
        cosine = float(axis[2])
        if cosine <= 0:
            return False, float(np.linalg.norm(shoulder[:2]))
        radial_error = 0.0
        sine = np.sqrt(max(0.0, 1 - cosine**2))
        slope = (self._nose_tip - self._nose) / self._collar_length
        for start, end, radius, radius_slope, axial_scale in (
            (0.0, self._collar_length, self._nose, slope, sine),
            (self._collar_length, self._depth - self._nib, self._nib, 0.0, 1.0),
        ):
            axial_slope = cosine + radius_slope * axial_scale
            if axial_slope <= 0:
                return False, float(np.linalg.norm(shoulder[:2]))
            low = max(start, (-shoulder[2] - radius * axial_scale) / axial_slope)
            if low > end:
                continue
            coordinates = [low, end]
            knee = (self._chamfer_depth - shoulder[2] - radius * axial_scale) / axial_slope
            if low < knee < end:
                coordinates.append(knee)
            coordinates = np.asarray(coordinates)
            radii = radius + radius_slope * coordinates
            points = shoulder + coordinates[:, None] * axis
            upper = points[:, 2] + radii * axial_scale
            # The deepest point gives the smallest available cavity radius.
            # On each side of the knee, radial excess is convex in the axial
            # coordinate, so its endpoints bound every intermediate section.
            available = self._bore + (self._mouth_radius - self._bore) * np.clip(1 - upper / self._chamfer_depth, 0, 1)
            errors = np.linalg.norm(points[:, :2], axis=1)
            radial_error = max(radial_error, float(errors.max()))
            if np.any(errors + radii > available + radial_tolerance) or np.any(upper > self._cavity):
                return False, radial_error
        return True, radial_error

    def _observe(self, data, elapsed):
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            raise ValueError("Marker-cap poses and velocities must be finite.")
        rotation = data.xmat[self._bodies[1]].reshape(3, 3)
        mouth = data.site_xpos[self._sites["cap_mouth"]]
        tip = (data.site_xpos[self._sites["marker_tip"]] - mouth) @ rotation
        shoulder = (data.site_xpos[self._sites["marker_shoulder"]] - mouth) @ rotation
        axis = data.xmat[self._bodies[0]].reshape(3, 3)[:, 2] @ rotation
        cosine = float(axis[2])
        clearance = self._bore - self._nose
        radial_fit, collar_error = self._inserted_envelope(shoulder, axis)
        directed = cosine >= np.cos(np.deg2rad(20))
        dual, robot_touch, table_load, penetration = self._contacts(data)
        bounded_geometry = bool(
            directed
            and tip[2] <= self._cavity - 0.0002
            and shoulder[2] <= self.penetration_tolerance_m
            and penetration <= self.penetration_tolerance_m
        )
        geometry_valid = bounded_geometry and radial_fit
        retained_seated_entry = (
            not geometry_valid
            and self._seated_once
            and self._entry_valid
            and bounded_geometry
            and tip[2] > 0
            and self._inserted_envelope(shoulder, axis, radial_tolerance=self.penetration_tolerance_m)[0]
        )
        if (not geometry_valid and not retained_seated_entry) or tip[2] <= 0:
            self._entry_valid = False
        if elapsed and self._previous_tip is not None:
            previous = self._previous_tip
            displacement = float(
                max(np.linalg.norm(tip - previous), np.linalg.norm(shoulder - self._previous_shoulder))
            )
            if displacement > 2 * self._nib:
                self._entry_valid = False
            # Bound the observed crossing to a local mouth neighbourhood. This
            # rejects an unobserved jump from a distant pose to an assembled pose.
            if (
                geometry_valid
                and self._previous_geometry_valid
                and previous[2] <= 0 < tip[2]
                and displacement <= 2 * self._nib
            ):
                fraction = -previous[2] / (tip[2] - previous[2])
                crossing = previous + fraction * (tip - previous)
                if np.linalg.norm(crossing[:2]) + self._nib <= self._bore:
                    self._entry_valid = True
        self._previous_tip = tip.copy()
        self._previous_shoulder = shoulder.copy()
        self._previous_geometry_valid = geometry_valid
        self._grasp_time = self._grasp_time + elapsed if dual else 0.0
        if not self._grasp_latched and self._grasp_time >= 0.05:
            self._grasp_latched = True
            self._events.append({"event": "distinct_arm_grasp", "time_s": float(data.time)})
        # Cached object velocities share the solved stage of xpos and contacts.
        # qvel has already advanced when this observer follows mj_step.
        velocities = np.empty((2, 6))
        for owner, body in enumerate(self._bodies):
            mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_XBODY, body, velocities[owner], 0)
        if not np.isfinite(velocities).all():
            raise ValueError("Marker-cap solved-stage object velocities must be finite.")
        settled = bool(
            np.all(np.linalg.norm(velocities[:, 3:], axis=1) <= 0.025)
            and np.all(np.linalg.norm(velocities[:, :3], axis=1) <= 0.25)
        )
        cap_angular_velocity = velocities[1, :3]
        relative_translation = (
            velocities[0, 3:]
            - velocities[1, 3:]
            - np.cross(cap_angular_velocity, data.xpos[self._bodies[0]] - data.xpos[self._bodies[1]])
        )
        relatively_settled = bool(
            np.linalg.norm(relative_translation) <= 0.01
            and np.linalg.norm(velocities[0, :3] - cap_angular_velocity) <= 0.15
        )
        seated_geometry = bool(
            geometry_valid
            and self._entry_valid
            and abs(shoulder[2]) <= self.penetration_tolerance_m
            and cosine >= np.cos(np.deg2rad(5))
        )
        self._seat_time = self._seat_time + elapsed if seated_geometry and relatively_settled else 0.0
        if not self._seated_once and self._seat_time >= self.seat_dwell_s:
            self._seated_once = True
            self._events.append({"event": "confirmed_seat", "time_s": float(data.time)})
        currently_capped = bool(seated_geometry and self._seated_once)
        placement_eligible = currently_capped and settled and not robot_touch.any() and table_load > 0.01
        self._placement_time = self._placement_time + elapsed if placement_eligible else 0.0
        if not self._placed and self._placement_time >= self.placement_dwell_s:
            self._placed = True
            self._events.append({"event": "capped_table_placement", "time_s": float(data.time)})
        insertion_eligible = bool(geometry_valid and self._entry_valid and tip[2] > 0)
        insertion = float(np.clip(tip[2] / self._depth, 0, 1)) if insertion_eligible else 0.0
        angle = float(np.arccos(np.clip(cosine, -1, 1)))
        proximity = float(np.exp(-max(0.0, -tip[2]) / 0.030))
        alignment = float(np.exp(-((angle / np.deg2rad(30)) ** 2)))
        approach_eligible = bool(tip[2] <= 0 and cosine > 0.1 and penetration <= self.penetration_tolerance_m)
        if approach_eligible:
            approach_width = clearance + 0.020 * (1 - np.exp(tip[2] / 0.005))
            approach_alignment = float(np.exp(-((angle / np.deg2rad(45)) ** 2)))
            centering = float(np.exp(-((np.linalg.norm(tip[:2]) / approach_width) ** 2)))
            current_cap_credit = 0.8 * 0.195 * proximity * approach_alignment * centering
        elif insertion_eligible:
            centering = float(np.exp(-((collar_error / clearance) ** 2)))
            # Every legal mouth traversal exceeds the bounded approach stage.
            # The entire candidate requires current strict fit and entry history.
            current_cap_credit = 0.8 * (0.195 + insertion * (0.455 * alignment * centering + 0.25))
        else:
            current_cap_credit = 0.0
        if currently_capped:
            current_cap_credit = 0.8
        # Keep one jointly earned candidate, including approach observed at reset.
        # This history never grants present seating or placement eligibility.
        self._best_cap_credit = max(self._best_cap_credit, current_cap_credit)
        cap_credit = self._best_cap_credit
        grasp_credit, placement_credit = 0.1 * self._grasp_latched, 0.1 * self._placed
        components = {
            "grasp_credit": grasp_credit,
            "alignment_insertion_credit": cap_credit,
            "placement_credit": placement_credit,
        }
        self._result = TaskEvalResult(
            reward=np.array([sum(components.values())]),
            success=np.array([self._placed]),
            metrics={
                **components,
                "current_alignment_insertion_credit": current_cap_credit,
                "best_alignment_insertion_credit": self._best_cap_credit,
                "approach_eligible": approach_eligible,
                "insertion_eligible": insertion_eligible,
                "insertion_fraction": insertion,
                "dual_grasp_latched": self._grasp_latched,
                "entry_valid": self._entry_valid,
                "currently_capped": currently_capped,
                "seated_once": self._seated_once,
                "task_terminated": self._placed,
                "seat_dwell_s": self._seat_time,
                "placement_dwell_s": self._placement_time,
                "tip_depth_m": float(tip[2]),
                "shoulder_depth_m": float(shoulder[2]),
                "axis_cosine": cosine,
                "neck_radial_error_m": float(collar_error),
                "object_penetration_m": penetration,
                "penetration_tolerance_m": self.penetration_tolerance_m,
                "table_support_n": table_load,
                "reward_components": components,
                "reward_version": self.reward_version,
                "reward_events_version": 2,
                "reward_events": {event["event"]: event["time_s"] for event in self._events},
                "reward_event_log_version": 1,
                "reward_event_log": tuple(deepcopy(self._events)),
            },
        )

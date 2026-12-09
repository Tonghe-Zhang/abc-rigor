"""Retained sequential mug acquisitions with holding-wrist handle visibility."""

from __future__ import annotations

import mujoco
import numpy as np

from abc_sim.task_eval.contacts import subtree_geom_ids


class SequentialMugGrasps:
    """Bank each mug once, unlocking the successor when the credited mug hangs."""

    def __init__(self, count):
        self.earned = np.zeros(count, dtype=bool)
        self.lock = -1

    def update(self, eligible, hanging):
        if self.lock >= 0 and hanging[self.lock]:
            self.lock = -1
        if self.lock < 0:
            candidates = np.flatnonzero(eligible & ~self.earned)
            if len(candidates):
                self.lock = int(candidates[0])
                self.earned[self.lock] = True


class WristHandleView:
    """Check the measured aperture in the holding wrist's live camera frame.

    Nine rays must reach the handle plane through its opening, and at least
    three of four bordering material samples must be visible. The aperture
    normal must face the camera within 60 degrees. The central square of the
    vertical field of view is used, leaving a 10% image margin.
    """

    def __init__(self, model, body, aperture):
        self.model, self.body = model, body
        pixels = np.column_stack(np.nonzero(aperture.opening))[:, ::-1]
        center = np.rint(pixels.mean(axis=0)).astype(int)
        row = np.flatnonzero(aperture.opening[center[1]])
        column = np.flatnonzero(aperture.opening[:, center[0]])
        if not len(row) or not len(column):
            raise ValueError("Mug handle aperture must contain its projected center.")
        lo, hi = np.array([row.min(), column.min()]), np.array([row.max(), column.max()])
        yz = aperture.origin + center * aperture.resolution
        extents = (hi - lo) * aperture.resolution
        offsets = np.array([(a, b) for a in (-0.2, 0, 0.2) for b in (-0.2, 0, 0.2)])
        self.opening = yz + offsets * extents
        if not aperture._contains(self.opening):
            raise ValueError("Mug handle visibility samples must lie inside the measured aperture.")
        rim = np.array([[lo[0], center[1]], [hi[0], center[1]], [center[0], lo[1]], [center[0], hi[1]]])
        self.faces = aperture.x_faces
        self.geoms = subtree_geom_ids(model, body)
        self.groups = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
        self.rim = self._visible_rim(aperture.origin + rim * aperture.resolution)

    def _visible_rim(self, boundary):
        """Locate bordering material on the rendered geometry, on both faces."""
        data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, data)
        rotation = data.xmat[self.body].reshape(3, 3)
        geoms = [g for g in self.geoms if self.groups[self.model.geom_group[g]] and self.model.geom_rgba[g, 3] > 0]
        result = []
        for sign in (-1, 1):
            face_points = []
            for yz, outward in zip(boundary, ([-1, 0], [1, 0], [0, -1], [0, 1]), strict=True):
                # Collision decompositions can conservatively narrow a visible hole.
                # Search outward to the actual visual surface rather than placing
                # samples on a global collision bounding plane.
                for offset in np.arange(0.001, 0.031, 0.001):
                    local = np.r_[sign * 0.3, yz + np.asarray(outward) * offset]
                    start = local @ rotation.T + data.xpos[self.body]
                    direction = -sign * rotation[:, 0]
                    hits = []
                    for geom in geoms:
                        if self.model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
                            travel = mujoco.mj_rayMesh(self.model, data, geom, start, direction)
                        else:
                            travel = mujoco.mju_rayGeom(
                                data.geom_xpos[geom],
                                data.geom_xmat[geom],
                                self.model.geom_size[geom],
                                start,
                                direction,
                                self.model.geom_type[geom],
                            )
                        if travel >= 0:
                            hits.append(travel)
                    if hits:
                        point = local.copy()
                        point[0] -= sign * min(hits)
                        face_points.append(point)
                        break
                else:
                    raise ValueError("Mug handle must have visible material bordering each aperture side.")
            result.append(face_points)
        return np.asarray(result)

    def visible(self, data, camera):
        rotation = data.xmat[self.body].reshape(3, 3)
        camera_pos = data.cam_xpos[camera]
        local_camera = (camera_pos - data.xpos[self.body]) @ rotation
        side = int(local_camera[0] > self.faces.mean())
        face = self.faces[side]
        opening = np.column_stack((np.full(len(self.opening), face), self.opening))
        points = np.concatenate((opening, self.rim[side])) @ rotation.T + data.xpos[self.body]
        center = points[:9].mean(axis=0)
        view = camera_pos - center
        distance = np.linalg.norm(view)
        facing = abs(float(view @ rotation[:, 0])) / distance
        camera_points = (points - camera_pos) @ data.cam_xmat[camera].reshape(3, 3)
        depth = -camera_points[:, 2]
        half_fov = np.tan(np.deg2rad(self.model.cam_fovy[camera]) / 2) * 0.9
        framed = (
            distance >= 0.04
            and distance <= 0.6
            and np.all(depth > 0.01)
            and np.all(np.abs(camera_points[:, :2]) < depth[:, None] * half_fov)
        )
        if facing < 0.5 or not framed:
            return False
        hit = np.empty(1, dtype=np.int32)
        rim_visible = 0
        for index, point in enumerate(points):
            direction = point - camera_pos
            length = np.linalg.norm(direction)
            direction /= length
            travel = mujoco.mj_ray(self.model, data, camera_pos, direction, self.groups, True, -1, hit)
            if index < 9:
                if travel >= 0 and travel < length - 0.001:
                    return False
            else:
                rim_visible += hit[0] in self.geoms and abs(travel - length) < 0.006
        return rim_visible >= 3


class MugGraspObserver:
    """Qualify a lifted, unsupported, stable same-gripper pinch for 0.2 seconds."""

    hold_seconds = 0.2
    minimum_lift_m = 0.015
    minimum_normal_force_n = 0.02
    maximum_penetration_m = 0.002
    maximum_relative_linear_speed = 0.03
    maximum_relative_angular_speed = 0.5

    def __init__(self, model, bodies, apertures, weights, up):
        self.model, self.bodies = model, bodies
        self.weights, self.up = weights, up
        self.owners = {g: i for i, b in enumerate(bodies) for g in subtree_geom_ids(model, int(b))}
        self.fingers = [
            [subtree_geom_ids(model, model.body(f"{arm}_link_{finger}_finger").id) for finger in ("left", "right")]
            for arm in ("left", "right")
        ]
        self.wrists = [int(model.body_parentid[model.body(f"{arm}_link_left_finger").id]) for arm in ("left", "right")]
        self.cameras = [model.camera(arm).id for arm in ("left", "right")]
        self.views = [
            WristHandleView(model, int(body), aperture) for body, aperture in zip(bodies, apertures, strict=True)
        ]

    def reset(self, data):
        self.spawn_height = data.xpos[self.bodies] @ self.up
        self.dwell = np.zeros((len(self.bodies), 2))
        self.previous = np.zeros_like(self.dwell, dtype=bool)
        self.visible = np.zeros_like(self.previous)
        self.eligible = np.zeros(len(self.bodies), dtype=bool)
        self.holding_arm = np.full(len(self.bodies), -1)

    def observe(self, data, elapsed):
        n = len(self.bodies)
        loads = np.zeros((n, 2, 2))
        normals = np.zeros((n, 2, 2, 3))
        support = np.zeros((n, 2))
        forbidden = np.zeros((n, 2), dtype=bool)
        penetration = np.zeros(n)
        force = np.empty(6)
        for contact_index in range(data.ncon):
            contact = data.contact[contact_index]
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if g1 not in self.owners and g2 not in self.owners:
                continue
            mujoco.mj_contactForce(self.model, data, contact_index, force)
            if not np.isfinite(force).all():
                raise ValueError("Mug acquisition contact forces must be finite.")
            physical = contact.dist <= 0 or np.linalg.norm(force[:3]) > 1e-6
            for mine, other, sign in ((g1, g2, -1), (g2, g1, 1)):
                if mine not in self.owners or other in self.owners and self.owners[other] == self.owners[mine]:
                    continue
                index = self.owners[mine]
                penetration[index] = max(penetration[index], -float(contact.dist))
                frame = contact.frame.reshape(3, 3)
                for arm, fingers in enumerate(self.fingers):
                    finger = next((f for f, geoms in enumerate(fingers) if other in geoms), None)
                    if finger is None:
                        forbidden[index, arm] |= physical
                    elif force[0] >= self.minimum_normal_force_n:
                        loads[index, arm, finger] += force[0]
                        normals[index, arm, finger] += sign * force[0] * frame[0]
                        support[index, arm] += sign * np.dot(force[:3], frame @ self.up)
        lifted = data.xpos[self.bodies] @ self.up - self.spawn_height >= self.minimum_lift_m
        candidate = (loads >= self.minimum_normal_force_n).all(axis=-1) & ~forbidden
        candidate &= (support >= 0.5 * self.weights[:, None]) & lifted[:, None]
        candidate &= penetration[:, None] <= self.maximum_penetration_m
        self.visible[:] = False
        mug_velocity, wrist_velocity = np.empty(6), np.empty(6)
        for index, arm in zip(*np.nonzero(candidate), strict=True):
            first, second = normals[index, arm]
            opposed = first @ second <= -0.5 * np.linalg.norm(first) * np.linalg.norm(second)
            body, wrist = int(self.bodies[index]), self.wrists[arm]
            mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_BODY, body, mug_velocity, 0)
            mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_BODY, wrist, wrist_velocity, 0)
            at_mug = wrist_velocity[3:] + np.cross(wrist_velocity[:3], data.xipos[body] - data.xipos[wrist])
            stable = (
                np.linalg.norm(mug_velocity[:3] - wrist_velocity[:3]) <= self.maximum_relative_angular_speed
                and np.linalg.norm(mug_velocity[3:] - at_mug) <= self.maximum_relative_linear_speed
            )
            self.visible[index, arm] = self.views[index].visible(data, self.cameras[arm])
            candidate[index, arm] &= opposed and stable and self.visible[index, arm]
        self.dwell = np.where(candidate & self.previous, self.dwell + elapsed, 0)
        self.previous = candidate
        qualified = candidate & (self.dwell >= self.hold_seconds)
        self.eligible = qualified.any(axis=1)
        self.holding_arm = np.where(self.eligible, qualified.argmax(axis=1), -1)

"""Single-gripper functional tong acquisition and its retained milestone."""

from __future__ import annotations

import mujoco
import numpy as np

from abc_sim.task_eval.contacts import subtree_geom_ids


class FunctionalTongAcquisition:
    """Require opposed handle contacts, demonstrated coupling, then lifted hold.

    Ordinary closing motion supplies the coupling evidence: a continuous
    same-gripper handle pinch must change both pad span and tong head gap by
    at least 0.5 mm in the same direction. No reversal or open-close sequence
    is required. The evidence can precede the unsupported lift during that
    continuous pinch. A 0.15-second lifted hold earns one retained milestone.
    """

    hold_seconds = 0.15
    minimum_lift_m = 0.015
    minimum_force_n = 0.02
    minimum_response_m = 0.0005
    maximum_penetration_m = 0.002

    def __init__(self, model):
        self.model = model
        self.root = model.body("tongs").id
        self.tool = subtree_geom_ids(model, self.root)
        self.arms = [model.body(f"tongs_arm{side}").id for side in ("L", "R")]
        self.heads = [model.body(f"tongs_fh{side}_h").id for side in ("L", "R")]
        self.webs = [model.geom(f"tongs_arm{side}_g").id for side in ("L", "R")]
        self.hinges = [model.joint(f"tongs_hinge{side}").id for side in ("L", "R")]
        self.pad_bodies = [
            [model.body(f"{arm}_tip_{finger}").id for finger in ("left", "right")] for arm in ("left", "right")
        ]
        self.pads = [[subtree_geom_ids(model, body) for body in pair] for pair in self.pad_bodies]
        gravity = np.asarray(model.opt.gravity)
        self.up = -gravity / np.linalg.norm(gravity)
        self.weight = model.body_subtreemass[self.root] * np.linalg.norm(gravity)
        if not np.isfinite(self.weight) or self.weight <= 0:
            raise ValueError("Tong acquisition requires gravity and positive tool weight.")
        self.earned = False
        self.eligible = False
        self.holding_arm = -1
        self.dwell = np.zeros(2)
        self.coupled = np.zeros(2, dtype=bool)
        self.previous_pair = np.zeros(2, dtype=bool)
        self.previous_hold = np.zeros(2, dtype=bool)
        self.start_span = np.zeros(2)
        self.start_gap = np.zeros(2)

    def reset(self, data):
        self.earned = self.eligible = False
        self.holding_arm = -1
        self.dwell[:] = 0
        self.coupled[:] = self.previous_pair[:] = self.previous_hold[:] = False
        self.spawn_height = float(data.xpos[self.root] @ self.up)
        self.time = float(data.time)

    def _handle(self, data, geom, point, inward):
        body = int(self.model.geom_bodyid[geom])
        if body not in self.arms:
            return -1
        half = self.arms.index(body)
        web = self.webs[half]
        rotation = data.xmat[body].reshape(3, 3)
        local = (point - data.xpos[body]) @ rotation - self.model.geom_pos[web]
        size = self.model.geom_size[web]
        sign = 1 if half == 0 else -1
        usable = (
            abs(local[0]) <= 0.8 * size[0]
            and abs(local[2]) <= size[2] + 0.0005
            and abs(local[1] - sign * size[1]) <= 0.002
            and sign * (inward @ rotation[:, 1]) < -0.5
        )
        return half if usable else -1

    def observe(self, data):
        elapsed = float(data.time) - self.time
        if not np.isclose(elapsed, self.model.opt.timestep, rtol=1e-7, atol=1e-12):
            raise ValueError("Tong acquisition must observe every physics tick exactly once.")
        self.time = float(data.time)
        # [gripper, finger, handle half] carries independently solved contact evidence.
        load = np.zeros((2, 2, 2))
        normals = np.zeros((2, 2, 2, 3))
        points = np.zeros_like(normals)
        support = np.zeros(2)
        forbidden = np.zeros(2, dtype=bool)
        force = np.empty(6)
        for contact_index in range(data.ncon):
            contact = data.contact[contact_index]
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if (g1 in self.tool) == (g2 in self.tool):
                continue
            mine, other, sign = (g1, g2, -1) if g1 in self.tool else (g2, g1, 1)
            mujoco.mj_contactForce(self.model, data, contact_index, force)
            if not np.isfinite(force).all():
                raise ValueError("Tong acquisition contact forces must be finite.")
            if contact.dist > 0 and np.linalg.norm(force[:3]) <= 1e-6:
                continue
            frame = contact.frame.reshape(3, 3)
            inward = sign * frame[0]
            half = self._handle(data, mine, contact.pos, inward)
            for arm, fingers in enumerate(self.pads):
                finger = next((f for f, geoms in enumerate(fingers) if other in geoms), None)
                if finger is None or half < 0 or -contact.dist > self.maximum_penetration_m:
                    forbidden[arm] = True
                elif force[0] >= self.minimum_force_n:
                    load[arm, finger, half] += force[0]
                    normals[arm, finger, half] += force[0] * inward
                    points[arm, finger, half] += force[0] * contact.pos
                    support[arm] += sign * np.dot(force[:3], frame @ self.up)
        gap_vector = data.xpos[self.heads[0]] - data.xpos[self.heads[1]]
        gap = np.linalg.norm(gap_vector)
        gap_axis = gap_vector / gap
        pairs = np.zeros(2, dtype=bool)
        for arm in range(2):
            # Each finger must bear on a different half, without pinching both.
            present = load[arm] >= self.minimum_force_n
            if not (present.sum(axis=0) == 1).all() or not (present.sum(axis=1) == 1).all():
                continue
            halves = present.argmax(axis=1)
            directions = []
            closing = True
            for finger, half in enumerate(halves):
                direction = normals[arm, finger, half] / np.linalg.norm(normals[arm, finger, half])
                point = points[arm, finger, half] / load[arm, finger, half]
                joint = self.hinges[half]
                axis, anchor = data.xaxis[joint], data.xanchor[joint]
                torque = np.dot(np.cross(point - anchor, direction), axis)
                head_motion = np.cross(axis, data.xpos[self.heads[half]] - anchor)
                gap_derivative = (1 if half == 0 else -1) * np.dot(gap_axis, head_motion)
                closing &= torque * gap_derivative < -1e-5
                directions.append(direction)
            pairs[arm] = closing and np.dot(*directions) <= -0.5
            span = np.linalg.norm(data.xpos[self.pad_bodies[arm][0]] - data.xpos[self.pad_bodies[arm][1]])
            if pairs[arm] and not self.previous_pair[arm]:
                self.start_span[arm], self.start_gap[arm] = span, gap
            if pairs[arm] and self.previous_pair[arm]:
                ds, dg = span - self.start_span[arm], gap - self.start_gap[arm]
                self.coupled[arm] |= (
                    abs(ds) >= self.minimum_response_m
                    and abs(dg) >= self.minimum_response_m
                    and ds * dg > 0
                    and 0.25 <= abs(dg / ds) <= 8
                )
        self.coupled &= pairs
        self.previous_pair = pairs
        lifted = float(data.xpos[self.root] @ self.up) - self.spawn_height >= self.minimum_lift_m
        hold = pairs & self.coupled & ~forbidden & (support >= 0.5 * self.weight) & lifted
        self.dwell = np.where(hold & self.previous_hold, self.dwell + elapsed, 0)
        self.previous_hold = hold
        qualified = hold & (self.dwell >= self.hold_seconds)
        self.eligible = bool(qualified.any())
        self.holding_arm = int(qualified.argmax()) if self.eligible else -1
        self.earned |= self.eligible

    def metrics(self):
        return {
            "functional_acquisition_earned": bool(self.earned),
            "functional_acquisition_eligible": bool(self.eligible),
            "functional_acquisition_holding_arm": self.holding_arm,
            "functional_acquisition_dwell_seconds": self.dwell.tolist(),
            "functional_acquisition_actuation_verified": self.coupled.tolist(),
        }

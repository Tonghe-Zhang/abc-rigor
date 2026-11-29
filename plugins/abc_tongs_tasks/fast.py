"""``fast=True``: rigid tongs heads (the speed / fidelity trade).

The calibrated r3c4 tongs carry two silicone tet-flex heads (441 vertices = ~1300 DoF each).  They dominate the step
cost (~34 ms per 2 ms physics step on one CPU core vs 0.1-0.3 ms for stock abc-rigor tasks).  ``rigidify_heads``
replaces each flex head, in place on the MjSpec, by ONE rigid geom on the same ``tongs_fh{L,R}_h`` body:

* shape: the head's own tet mesh (boundary surface for the look; MuJoCo collides its convex hull), so the oval paddle,
  rake, bend and pad gap are those of the calibrated variant;
* mass: the free-vertex mass the flex carried (the pinned-vertex mass already sits in the arm web), so the tongs mass
  and hinge moments are unchanged;
* contact: the flex's friction / condim / solref / solimp / margin, so pad <-> head and head <-> object friction stay
  the fitted values.  What is lost: silicone give (the head no longer indents around an object) and the concave
  pad surface (hull) -- grasps hold by friction on a rigid paddle instead.

Measured (2026-11-29, calibrated cd198 open-loop replay, flex breads + flex bag, only the heads swapped):
tongs in-hand pose unchanged (phi p50 57.0 vs 57.1 deg, roll <= 0.6 deg); bread 3 grasped / lifted 399 mm / bagged in
both; bread 4 grasped and lifted (272-277 vs 289 mm) but held 15-25 mm lower between the paddles, so it catches the
bag rim and is not bagged (rigid 0/2 runs, flex 3/3).  Softer head contact (solref 0.01-0.04) does not restore the
hold height and loses grasps at >= 0.02, so the fitted flex contact values are kept.

Body / geom names keep the ``tongs_fh`` prefix, so reward ownership (bread_reward: heads = bodies named tongs_fh* in
the tongs_armL/R subtrees) and the head-crossing stop guard work unchanged.
"""
from __future__ import annotations

import mujoco
import numpy as np


def _boundary_faces(elem: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Outward-oriented boundary triangles of a tet mesh (faces used by exactly one tet)."""
    cnt: dict = {}
    for t in elem:
        for a, b, c, o in ((t[0], t[1], t[2], t[3]), (t[0], t[1], t[3], t[2]),
                           (t[0], t[2], t[3], t[1]), (t[1], t[2], t[3], t[0])):
            k = tuple(sorted((a, b, c)))
            cnt[k] = None if k in cnt else (a, b, c, o)
    out = []
    for f in cnt.values():
        if f is None:
            continue
        a, b, c, o = f
        n = np.cross(pts[b] - pts[a], pts[c] - pts[a])
        out.append((a, c, b) if np.dot(n, pts[o] - pts[a]) > 0 else (a, b, c))
    return np.asarray(out, int)


def rigidify_heads(spec: mujoco.MjSpec, prefix: str = "tongs_fh") -> dict:
    """Replace every flex whose name starts with ``prefix`` by a rigid mesh geom on its parent body.  Returns stats."""
    stats = {}
    for f in [f for f in spec.flexes if f.name.startswith(prefix)]:
        vb = list(f.vertbody)
        vert = np.asarray(f.vert, float).reshape(-1, 3)
        host = spec.body(vb[0])          # pinned vertices live on the head body itself
        hname = host.name
        pts = np.zeros_like(vert)
        mass = 0.0
        drop = []
        for i, bn in enumerate(vb):
            if bn == hname:
                pts[i] = vert[i]
            else:
                b = spec.body(bn)
                if b.parent.name != hname or len(b.bodies):
                    raise ValueError(f"fast heads: unexpected flex body layout {bn} (parent {b.parent.name})")
                pts[i] = np.asarray(b.pos, float) + vert[i]
                mass += float(b.mass)
                drop.append(b)
        elem = np.asarray(f.elem, int).reshape(-1, f.dim + 1)
        faces = _boundary_faces(elem, pts)
        used = np.unique(faces)
        remap = -np.ones(len(pts), int)
        remap[used] = np.arange(len(used))
        mesh = spec.add_mesh()
        mesh.name = f.name + "_rigid"
        mesh.uservert = pts[used].ravel().tolist()
        mesh.userface = remap[faces].ravel().tolist()
        g = host.add_geom()
        g.name = f.name + "_rigid"
        g.type = mujoco.mjtGeom.mjGEOM_MESH
        g.meshname = mesh.name
        g.mass = mass
        g.friction = list(f.friction)
        g.condim = int(f.condim)
        g.solref = list(f.solref)
        g.solimp = list(f.solimp)
        g.margin = float(f.margin)
        g.gap = float(f.gap)
        g.contype, g.conaffinity = int(f.contype), int(f.conaffinity)
        g.priority = int(f.priority)
        g.group = int(f.group)
        g.rgba = list(f.rgba)
        mat = [x for x in f.material if x]
        if mat:
            g.material = mat[0]
        stats[f.name] = dict(nvert=len(vb), nbody=len(drop), mass=round(mass, 6), nface=len(faces))
        spec.delete(f)                   # flex first: it references the vertex bodies
        for b in drop:
            spec.delete(b)
    return stats

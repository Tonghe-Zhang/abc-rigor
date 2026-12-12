"""Source-backed convex contact patches for the native crank fingers."""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
from functools import cache
from pathlib import Path

import mujoco
import numpy as np

REVISION = "thick-candidate-v3-revision-2"
GEOMETRY_PATH = Path(__file__).parent / "models" / "crank_contact_v3.json"
MARKER = "abc_crank_contact_revision"
CONTACT_FIELDS = (
    "contype",
    "conaffinity",
    "condim",
    "friction",
    "solref",
    "solimp",
    "solmix",
    "priority",
    "margin",
    "gap",
    "adhesion",
    "surfacevel",
    "group",
    "rgba",
)
PAIR_FIELDS = (
    "condim",
    "friction",
    "solref",
    "solreffriction",
    "solimp",
    "margin",
    "gap",
    "adhesion",
)
FINGERS = tuple(
    (arm, side, f"{arm}_link_{side}_finger")
    for arm in ("left", "right")
    for side in ("left", "right")
)
LINKAGES = tuple(
    (name, f"{arm}_{suffix}_rot", f"{arm}_{suffix}_down")
    for arm, side, name in FINGERS
    for suffix in ("lf" if side == "left" else "rf",)
)
CRANK_BODY_NAMES = tuple(name for linkage in LINKAGES for name in linkage)
CRANK_GEOM_PREFIXES = tuple(f"{name}__crank_" for _, _, name in FINGERS)


def _native_crank_hierarchy(
    parents: dict[str, str], *, marked: bool, has_contacts: bool
) -> bool:
    """Identify crank linkage evidence and require its complete body topology."""
    if not (
        marked
        or has_contacts
        or any(name in parents for _, rot, down in LINKAGES for name in (rot, down))
    ):
        return False
    for finger, rot, down in LINKAGES:
        if (
            finger not in parents
            or parents.get(rot) != finger
            or parents.get(down) != rot
        ):
            raise ValueError("Incomplete or invalid native crank body hierarchy")
    return True


@cache
def contact_geometry() -> dict:
    """Read the frozen mesh-local geometry; all coordinates are metres."""
    data = json.loads(GEOMETRY_PATH.read_text())
    if data["revision"] != REVISION or data["units"] != "meters":
        raise ValueError("Unexpected crank contact geometry revision or units")
    return data


@cache
def geometry_identity() -> str:
    """Bind compiled-model caches to the exact packaged geometry bytes."""
    return f"{REVISION}:{hashlib.sha256(GEOMETRY_PATH.read_bytes()).hexdigest()}"


def _name(body: str, index: int) -> str:
    return f"{body}__crank_v3_{index:03}"


def _copy_fields(source, target, fields) -> None:
    for field in fields:
        setattr(target, field, copy.copy(getattr(source, field)))


def _replace_pairs(spec: mujoco.MjSpec, replacements: dict[str, list[str]]) -> None:
    """Retire explicit old-geom pairs and preserve their settings on new pairs."""
    emitted = {}
    for pair in list(spec.pairs):
        if pair.geomname1 not in replacements and pair.geomname2 not in replacements:
            continue
        first = replacements.get(pair.geomname1, [pair.geomname1])
        second = replacements.get(pair.geomname2, [pair.geomname2])
        for index, (geom1, geom2) in enumerate(itertools.product(first, second)):
            key = tuple(sorted((geom1, geom2)))
            settings = tuple(
                tuple(np.asarray(getattr(pair, field)).ravel()) for field in PAIR_FIELDS
            )
            if key in emitted:
                if emitted[key] != settings:
                    raise ValueError(
                        "Conflicting explicit pairs for new crank contacts"
                    )
                continue
            emitted[key] = settings
            new = spec.add_pair()
            new.name = f"{pair.name}__crank_v3_{index}" if pair.name else ""
            new.geomname1, new.geomname2 = geom1, geom2
            _copy_fields(pair, new, PAIR_FIELDS)
        spec.delete(pair)


def apply_crank_contact_geometry(spec: mujoco.MjSpec) -> None:
    """Replace native crank pad contacts before compilation.

    The first authored pad box supplies the effective contact settings. Disabled
    primitives keep their density and mass contribution; added meshes have zero
    density. Retired tip spheres had distinct solver settings, so this is a new
    contact discretization, not a claim of identical compliance.
    """
    parents = {
        name: body.parent.name
        for name in CRANK_BODY_NAMES
        if (body := spec.body(name)) is not None
    }
    if not _native_crank_hierarchy(
        parents,
        marked=spec.text(MARKER) is not None,
        has_contacts=any(
            geom.name.startswith(CRANK_GEOM_PREFIXES) for geom in spec.geoms
        ),
    ):
        return
    geometry = contact_geometry()
    existing = [spec.geom(_name(name, 0)) is not None for _, _, name in FINGERS]
    if any(existing):
        if not all(existing):
            raise ValueError("Partially replaced crank geometry")
        marker = spec.text(MARKER)
        if marker is None or marker.data != geometry_identity():
            raise ValueError("Crank source cache carries a different geometry revision")
        for _, side, name in FINGERS:
            expected = len(geometry["sides"][side]["contact_pieces"])
            if (
                sum(g.name.startswith(f"{name}__crank_v3_") for g in spec.geoms)
                != expected
            ):
                raise ValueError(f"Incomplete crank contact patches for {name}")
        return
    for side, data in geometry["sides"].items():
        for index, piece in enumerate(data["contact_pieces"]):
            mesh = spec.add_mesh()
            mesh.name = f"abc_crank_v3_{side}_{index:03}"
            mesh.uservert = np.asarray(piece["vertices"]).ravel().tolist()
            mesh.userface = np.asarray(piece["faces"]).ravel().tolist()
    replacements = {}
    for arm, side, name in FINGERS:
        body = spec.body(name)
        suffix = "lf" if side == "left" else "rf"
        rot, down = spec.body(f"{arm}_{suffix}_rot"), spec.body(f"{arm}_{suffix}_down")
        if rot is None or down is None:
            raise ValueError(f"Missing native crank body hierarchy for {name}")
        boxes = [g for g in down.geoms if g.type == mujoco.mjtGeom.mjGEOM_BOX]
        spheres = [g for g in down.geoms if g.type == mujoco.mjtGeom.mjGEOM_SPHERE]
        rot_caps = [g for g in rot.geoms if g.type == mujoco.mjtGeom.mjGEOM_CAPSULE]
        down_caps = [g for g in down.geoms if g.type == mujoco.mjtGeom.mjGEOM_CAPSULE]
        if (len(boxes), len(spheres), len(rot_caps), len(down_caps)) != (2, 6, 2, 3):
            raise ValueError(f"Unexpected native crank primitive inventory for {name}")
        data = geometry["sides"][side]
        visual_name = "model2__14" if side == "left" else "model2__17"
        visual = [
            g
            for g in body.geoms
            if g.meshname == visual_name and not (g.contype or g.conaffinity)
        ]
        if len(visual) != 1:
            raise ValueError(f"Missing unique source visual mesh for {name}")
        if not np.allclose(
            visual[0].pos, data["visual_geom_pos_in_finger_body"], atol=1e-12
        ):
            raise ValueError(f"Unexpected source visual position for {name}")
        q = np.asarray(visual[0].quat) / np.linalg.norm(visual[0].quat)
        if not np.allclose(q, data["visual_geom_quat_wxyz"], atol=1e-12):
            raise ValueError(f"Unexpected source visual orientation for {name}")
        donor = boxes[0]
        new_names = []
        for index, piece in enumerate(data["contact_pieces"]):
            geom = body.add_geom()
            geom.name = _name(name, index)
            geom.type = mujoco.mjtGeom.mjGEOM_MESH
            geom.meshname = f"abc_crank_v3_{side}_{index:03}"
            geom.pos = data["visual_geom_pos_in_finger_body"]
            geom.quat = data["visual_geom_quat_wxyz"]
            _copy_fields(donor, geom, CONTACT_FIELDS)
            geom.density = 0
            new_names.append(geom.name)
        shells = [
            g
            for g in body.geoms
            if g.meshname == visual_name and (g.contype or g.conaffinity)
        ]
        retired = [*boxes, *spheres, rot_caps[1], *shells]
        for index, geom in enumerate(retired):
            if geom.name:
                replacements[geom.name] = new_names
            else:
                geom.name = f"{name}__crank_retired_{index:02}"
            geom.contype = geom.conaffinity = 0
    _replace_pairs(spec, replacements)
    spec.add_text(name=MARKER, data=geometry_identity())


def validate_crank_contact_model(model: mujoco.MjModel) -> None:
    """Reject obsolete compiled native crank models before they enter an env."""
    marker = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXT, MARKER)
    parents = {
        name: model.body(int(model.body_parentid[body])).name
        for name in CRANK_BODY_NAMES
        if (body := mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)) >= 0
    }
    if not _native_crank_hierarchy(
        parents,
        marked=marker >= 0,
        has_contacts=any(
            model.geom(gid).name.startswith(CRANK_GEOM_PREFIXES)
            for gid in range(model.ngeom)
        ),
    ):
        return
    body_ids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        for _, _, name in FINGERS
    ]
    if marker < 0:
        raise ValueError(
            "Obsolete compiled crank model: rebuild from source with " + REVISION
        )
    start, size = model.text_adr[marker], model.text_size[marker]
    identity = bytes(model.text_data[start : start + size]).rstrip(b"\0").decode()
    if identity != geometry_identity():
        raise ValueError("Obsolete compiled crank model: geometry identity mismatch")
    for (arm, side, name), body_id in zip(FINGERS, body_ids, strict=True):
        if body_id < 0:
            raise ValueError("Compiled crank model is missing a finger body")
        expected = len(contact_geometry()["sides"][side]["contact_pieces"])
        for index in range(expected):
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, _name(name, index))
            if gid < 0 or model.geom_bodyid[gid] != body_id:
                raise ValueError(
                    "Obsolete compiled crank model: rebuild from source with "
                    + REVISION
                )
        suffix = "lf" if side == "left" else "rf"
        ids = {
            body_id,
            model.body(f"{arm}_{suffix}_rot").id,
            model.body(f"{arm}_{suffix}_down").id,
        }
        colliders = [
            gid
            for gid in range(model.ngeom)
            if model.geom_bodyid[gid] in ids
            and (model.geom_contype[gid] or model.geom_conaffinity[gid])
        ]
        if len(colliders) != expected + 4:
            raise ValueError(f"Unexpected active crank contact inventory for {name}")
        disabled = {
            gid
            for gid in range(model.ngeom)
            if model.geom_bodyid[gid] in ids
            and not (model.geom_contype[gid] or model.geom_conaffinity[gid])
        }
        for gid in np.concatenate([model.pair_geom1, model.pair_geom2]):
            if int(gid) in disabled:
                raise ValueError(
                    "Explicit contact pair reactivates a retired crank primitive"
                )


def compile_crank_scene(spec: mujoco.MjSpec) -> mujoco.MjModel:
    """Compile source geometry and validate the resulting native crank model."""
    apply_crank_contact_geometry(spec)
    model = spec.compile()
    validate_crank_contact_model(model)
    return model

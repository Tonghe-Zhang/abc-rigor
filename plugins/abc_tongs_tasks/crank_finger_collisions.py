"""Source-pinned convex collision solids for the plugin crank fingers."""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
from functools import cache
from pathlib import Path

import mujoco
import numpy as np

PAD_NAMES = tuple(
    f"{arm}_tip_{side}_pad" for arm in ("left", "right") for side in ("left", "right")
)
GEOMETRY_PATH = Path(__file__).with_name("assets") / "crank_4310.json"
MARKER = "abc_plugin_crank_collision_revision"
CONTACT_FIELDS = (
    "contype",
    "conaffinity",
    "condim",
    "priority",
    "solmix",
    "solref",
    "solimp",
    "margin",
    "gap",
    "friction",
    "adhesion",
    "surfacevel",
    "group",
    "rgba",
    "material",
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


@cache
def _geometry_bytes() -> bytes:
    return GEOMETRY_PATH.read_bytes()


@cache
def collision_geometry() -> dict:
    """Read raw-STL-frame collision solids from the packaged source revision."""
    data = json.loads(_geometry_bytes())
    if data["version"] != "plugin-crank-v2":
        raise ValueError("Unexpected plugin crank geometry revision")
    for side in ("left", "right"):
        pieces = data["sides"][side]["pieces"]
        names = [piece["name"] for piece in pieces]
        if not pieces or len(names) != len(set(names)):
            raise ValueError("Plugin crank collision pieces require unique names")
        for piece in pieces:
            vertices = np.asarray(piece["vertices"])
            if (
                vertices.ndim != 2
                or vertices.shape[1] != 3
                or len(vertices) < 4
                or not np.isfinite(vertices).all()
                or np.linalg.matrix_rank(vertices - vertices.mean(axis=0)) != 3
            ):
                raise ValueError("Plugin crank collision piece is not a finite solid")
    return data


@cache
def geometry_identity() -> str:
    """Bind compiled models to the exact packaged collision geometry."""
    return "plugin-crank-v2:" + hashlib.sha256(_geometry_bytes()).hexdigest()


def piece_names(pad_name: str) -> list[str]:
    """Return the canonical pad and every additional convex part."""
    if pad_name not in PAD_NAMES:
        raise ValueError(f"Unrecognized plugin crank pad {pad_name!r}")
    side = "left" if "_tip_left_" in pad_name else "right"
    pieces = collision_geometry()["sides"][side]["pieces"]
    return [pad_name, *[pad_name + "__crank_" + piece["name"] for piece in pieces[1:]]]


def is_crank_piece_mesh(pad_name: str, mesh_name: str) -> bool:
    return mesh_name == pad_name + "_crank_mesh"


def _replace_pairs(spec: mujoco.MjSpec, replacements: dict[str, list[str]]) -> None:
    emitted = {}
    for pair in list(spec.pairs):
        if pair.geomname1 not in replacements and pair.geomname2 not in replacements:
            continue
        names1 = replacements.get(pair.geomname1, [pair.geomname1])
        names2 = replacements.get(pair.geomname2, [pair.geomname2])
        for index, (first, second) in enumerate(itertools.product(names1, names2)):
            key = tuple(sorted((first, second)))
            settings = tuple(
                tuple(np.asarray(getattr(pair, field)).ravel()) for field in PAIR_FIELDS
            )
            if key in emitted:
                if emitted[key] != settings:
                    raise ValueError("Conflicting explicit plugin crank contact pairs")
                continue
            emitted[key] = settings
            new = spec.add_pair()
            new.name = f"{pair.name}__plugin_crank_{index}" if pair.name else ""
            new.geomname1, new.geomname2 = first, second
            for field in PAIR_FIELDS:
                setattr(new, field, copy.copy(getattr(pair, field)))
        spec.delete(pair)


def install_crank_finger_collisions(spec: mujoco.MjSpec) -> None:
    """Replace matching whole-tip hulls while preserving authored dynamics.

    Every new solid uses the original pad's effective contact material and mesh
    pose. Explicit body inertia, visible meshes, joints and actuators remain
    authored. The new contact discretization changes contact multiplicity.
    """
    data = collision_geometry()
    validated = []
    if spec.text(MARKER) is not None:
        raise ValueError("Plugin crank collision geometry is already installed")
    for name in PAD_NAMES:
        side = "left" if "_tip_left_" in name else "right"
        pad = spec.geom(name)
        body = spec.body(name.removesuffix("_pad"))
        if (
            pad is None
            or pad.type != mujoco.mjtGeom.mjGEOM_MESH
            or pad.meshname != f"crank_tip_{side}"
            or body is None
            or pad not in list(body.geoms)
            or not body.explicitinertial
        ):
            raise ValueError(f"Expected the authored plugin crank pad at {name!r}")
        source = spec.mesh(pad.meshname)
        path = Path(source.file)
        if not path.is_absolute():
            path = Path(spec.meshdir) / path
        if (
            hashlib.sha256(path.read_bytes()).hexdigest()
            != data["source_sha256"][f"tip_{side}"]
        ):
            raise ValueError(f"Unrecognized plugin crank source mesh at {name!r}")
        if (
            not np.array_equal(source.scale, [1, 1, 1])
            or np.any(source.refpos)
            or not np.array_equal(source.refquat, [1, 0, 0, 0])
        ):
            raise ValueError(f"Unsupported plugin crank source transform at {name!r}")
        names = piece_names(name)
        for new_name in names:
            if new_name != name and spec.geom(new_name) is not None:
                raise ValueError(
                    f"Plugin crank collision name already exists: {new_name}"
                )
            if spec.mesh(new_name + "_crank_mesh") is not None:
                raise ValueError(
                    f"Plugin crank collision mesh already exists: {new_name}"
                )
        validated.append((name, side, body, pad, names))

    replacements = {}
    for name, side, body, pad, names in validated:
        original = {field: copy.copy(getattr(pad, field)) for field in CONTACT_FIELDS}
        pos, quat = pad.pos.copy(), pad.quat.copy()
        for index, (piece, new_name) in enumerate(
            zip(data["sides"][side]["pieces"], names, strict=True)
        ):
            mesh_name = new_name + "_crank_mesh"
            spec.add_mesh(
                name=mesh_name,
                uservert=np.asarray(piece["vertices"], dtype=float).ravel().tolist(),
                userface=np.asarray(piece["faces"], dtype=int).ravel().tolist(),
            )
            geom = (
                pad
                if index == 0
                else body.add_geom(
                    name=new_name,
                    type=mujoco.mjtGeom.mjGEOM_MESH,
                    **original,
                )
            )
            geom.meshname = mesh_name
            geom.pos, geom.quat = pos, quat
            geom.mass = geom.density = 0
        replacements[name] = names
    _replace_pairs(spec, replacements)
    spec.add_text(name=MARKER, data=geometry_identity())


def validate_crank_finger_model(model: mujoco.MjModel) -> None:
    """Reject unqualified cached models and incomplete collision families."""
    marker = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXT, MARKER)
    if marker < 0:
        raise ValueError("Plugin crank model lacks its collision geometry revision")
    start, size = model.text_adr[marker], model.text_size[marker]
    identity = bytes(model.text_data[start : start + size]).rstrip(b"\0").decode()
    if identity != geometry_identity():
        raise ValueError("Plugin crank model has a stale collision geometry revision")
    for pad in PAD_NAMES:
        geom = model.geom(pad)
        mesh_id = int(model.geom_dataid[geom.id])
        if (
            model.geom_type[geom.id] != mujoco.mjtGeom.mjGEOM_MESH
            or mesh_id < 0
            or not is_crank_piece_mesh(pad, model.mesh(mesh_id).name)
        ):
            raise ValueError(
                f"Plugin crank pad has an unqualified collision mesh: {pad}"
            )
        expected = set(piece_names(pad))
        actual = {
            model.geom(i).name
            for i in range(model.ngeom)
            if model.geom_bodyid[i] == model.geom_bodyid[geom.id]
            and (model.geom_contype[i] or model.geom_conaffinity[i])
        }
        if actual != expected:
            raise ValueError(f"Incomplete plugin crank collision family: {pad}")
        for name in expected:
            piece = model.geom(name)
            mesh_id = int(model.geom_dataid[piece.id])
            if (
                model.geom_type[piece.id] != mujoco.mjtGeom.mjGEOM_MESH
                or mesh_id < 0
                or model.mesh(mesh_id).name != name + "_crank_mesh"
            ):
                raise ValueError(f"Unqualified plugin crank piece mesh: {name}")

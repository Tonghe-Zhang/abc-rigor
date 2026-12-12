"""Source-pinned convex finger parts for asset-pack grippers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from .crank_finger_collisions import PAD_NAMES, is_crank_piece_mesh, piece_names

_DATA = Path(__file__).with_name("assets") / "linear_4310.json"


def _rotation(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, np.asarray(quat, dtype=float))
    return matrix.reshape(3, 3)


def pad_piece_names(spec_or_model, pad_names):
    """Resolve complete pad families while retaining the four public pad names."""
    if tuple(pad_names) != PAD_NAMES:
        raise ValueError("finger contacts require the four canonical pad names")
    geoms = (
        list(spec_or_model.geoms)
        if isinstance(spec_or_model, mujoco.MjSpec)
        else [spec_or_model.geom(i) for i in range(spec_or_model.ngeom)]
    )
    names = {g.name for g in geoms}
    data = json.loads(_DATA.read_text())
    result = []
    for pad in pad_names:
        if pad not in names:
            raise ValueError(f"missing canonical fingertip pad {pad!r}")
        geom = spec_or_model.geom(pad)
        if isinstance(spec_or_model, mujoco.MjSpec):
            mesh_name = geom.meshname
        else:
            mesh_id = int(spec_or_model.geom_dataid[geom.id])
            mesh_name = spec_or_model.mesh(mesh_id).name if mesh_id >= 0 else ""
        extras = sorted(name for name in names if name.startswith(pad + "__"))
        if is_crank_piece_mesh(pad, mesh_name) or any(
            name.startswith(pad + "__crank_") for name in extras
        ):
            expected = sorted(piece_names(pad)[1:])
            if extras != expected or not is_crank_piece_mesh(pad, mesh_name):
                raise ValueError(f"incomplete plugin crank collision pieces for {pad!r}")
            result.extend([pad, *extras])
            continue
        if mesh_name.startswith("crank_tip_"):
            raise ValueError(f"unqualified whole-tip crank collision mesh at {pad!r}")
        if extras or mesh_name == pad + "_mesh":
            side = "left" if "_tip_left_" in pad else "right"
            expected = sorted(pad + "__" + part for part in data["fingers"][f"tip_{side}"] if part != "pad")
            if extras != expected:
                raise ValueError(f"incomplete collision pieces for {pad!r}")
        result.extend([pad, *extras])
    return result


def install_linear_finger_collisions(spec):
    """Replace only matching linear-pad hulls; preserve visuals, inertia and contacts.

    The 14 convex parts come from the pinned standard linear_4310 component.
    Source mesh bytes must match before its parts can be reused. Vertices are
    transformed through the source visual frame into the asset's fingertip body.
    """
    data = json.loads(_DATA.read_text())
    validated = []
    for pad_name in PAD_NAMES:
        pad = spec.geom(pad_name)
        side = "left" if "_tip_left_" in pad_name else "right"
        source_name = f"tip_{side}"
        if pad is None or pad.type != mujoco.mjtGeom.mjGEOM_MESH or pad.meshname != source_name:
            raise ValueError(f"expected the asset linear finger mesh at {pad_name!r}")
        body = spec.body(pad_name.removesuffix("_pad"))
        if body is None or pad not in list(body.geoms) or not body.explicitinertial:
            raise ValueError(f"{pad_name!r} requires its original body and explicit inertia")
        mesh = spec.mesh(pad.meshname)
        path = Path(mesh.file)
        if not path.is_absolute():
            path = Path(spec.meshdir) / path
        if hashlib.sha256(path.read_bytes()).hexdigest() != data["source_sha256"][source_name]:
            raise ValueError(f"unrecognized linear finger mesh at {pad_name!r}")
        if not np.array_equal(mesh.scale, [1, 1, 1]) or np.any(mesh.refpos) or not np.array_equal(
            mesh.refquat, [1, 0, 0, 0]
        ):
            raise ValueError(f"unsupported source mesh transform at {pad_name!r}")
        if any(g.name.startswith(pad_name + "__") for g in body.geoms):
            raise ValueError(f"collision pieces already installed for {pad_name!r}")
        validated.append((pad_name, source_name, body, pad))

    for pad_name, source_name, body, pad in validated:
        original = {
            key: getattr(pad, key).copy() if isinstance(getattr(pad, key), np.ndarray) else getattr(pad, key)
            for key in (
                "contype", "conaffinity", "condim", "priority", "solmix", "solref", "solimp",
                "margin", "gap", "friction", "group", "rgba", "material",
            )
        }
        source = data["source_visual_transforms"][source_name]
        target_rotation, target_pos = _rotation(pad.quat), pad.pos.copy()
        for part, vertices in data["fingers"][source_name].items():
            source_local = (np.asarray(vertices) - source["pos"]) @ _rotation(source["quat"])
            body_local = source_local @ target_rotation.T + target_pos
            name = pad_name if part == "pad" else pad_name + "__" + part
            mesh_name = name + "_mesh"
            if spec.mesh(mesh_name) is not None:
                raise ValueError(f"collision mesh name already exists: {mesh_name}")
            spec.add_mesh(name=mesh_name, uservert=body_local.ravel().tolist())
            if part == "pad":
                geom = pad
                geom.meshname = mesh_name
            else:
                geom = body.add_geom(
                    name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh_name, **original
                )
            geom.pos = [0, 0, 0]
            geom.quat = [1, 0, 0, 0]
            geom.mass = geom.density = 0

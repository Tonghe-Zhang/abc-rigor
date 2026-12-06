"""Stamped steel tongs: scalloped cupped heads, grip inserts and brushed metal."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np


def _materials(spec: mujoco.MjSpec) -> None:
    texture = spec.add_texture()
    texture.name = "tongs_brushed_steel"
    texture.type = mujoco.mjtTexture.mjTEXTURE_2D
    texture.file = str(Path(__file__).with_name("assets") / "brushed_steel.png")
    steel = spec.add_material()
    steel.name = "tongs_stainless"
    steel.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = texture.name
    steel.rgba = [1, 1, 1, 1]
    steel.specular, steel.shininess = 0.72, 0.32
    steel.metallic, steel.roughness = 0.9, 0.31
    rubber = spec.add_material()
    rubber.name = "tongs_black_grip"
    rubber.rgba = [0.025, 0.028, 0.032, 1]
    rubber.specular, rubber.shininess = 0.12, 0.12
    rubber.metallic, rubber.roughness = 0.0, 0.82


def _mesh(spec, name, vertices, faces, uv=None):
    mesh = spec.add_mesh()
    mesh.name = name
    mesh.uservert = np.asarray(vertices).ravel().tolist()
    mesh.userface = np.asarray(faces).ravel().tolist()
    if uv is not None:
        mesh.usertexcoord = np.asarray(uv).ravel().tolist()
        mesh.userfacetexcoord = np.asarray(faces).ravel().tolist()
    return mesh


def _surface_grid(x, width, side, inner, thickness, cup):
    """Closed sheet with inward cup and a rounded, scalloped X/Z outline."""
    across = np.linspace(-1, 1, 9)
    points = []
    uv = []
    for skin in (-0.5, 0.5):
        for i, axial in enumerate(x):
            for transverse in across:
                y = inner[i] + side * (cup[i] * (1 - transverse**2) + (skin + 0.5) * thickness)
                points.append((axial, y, width[i] * transverse))
                uv.append((axial / x[-1], (transverse + 1) / 2))
    grid = np.arange(len(points)).reshape(2, len(x), len(across))
    faces = []

    def quad(a, b, c, d):
        faces.extend(((a, b, c), (a, c, d)))

    for i in range(len(x) - 1):
        for j in range(len(across) - 1):
            quad(grid[0, i, j], grid[0, i + 1, j], grid[0, i + 1, j + 1], grid[0, i, j + 1])
            quad(grid[1, i, j], grid[1, i, j + 1], grid[1, i + 1, j + 1], grid[1, i + 1, j])
        quad(grid[0, i, 0], grid[1, i, 0], grid[1, i + 1, 0], grid[0, i + 1, 0])
        quad(grid[0, i, -1], grid[0, i + 1, -1], grid[1, i + 1, -1], grid[1, i, -1])
    for j in range(len(across) - 1):
        quad(grid[0, 0, j], grid[0, 0, j + 1], grid[1, 0, j + 1], grid[1, 0, j])
        quad(grid[0, -1, j], grid[1, -1, j], grid[1, -1, j + 1], grid[0, -1, j + 1])
    faces = np.asarray(faces)
    if side < 0:
        faces = faces[:, ::-1]
    return np.asarray(points), faces, np.asarray(uv)


def _head(spec, side: str, scale: float) -> None:
    sign = 1 if side == "L" else -1
    head = spec.body(f"tongs_fh{side}_h")
    old = spec.geom(f"tongs_fh{side}_flex_rigid")
    old_mesh = spec.mesh(old.meshname)
    old_vertices = np.asarray(old_mesh.uservert).reshape(-1, 3)
    length = float(np.ptp(old_vertices[:, 0]))
    inner = float(np.min(sign * old_vertices[:, 1])) * sign
    s = np.linspace(0, 1, 121)
    # Scalloped edges, a narrow neck and a broad rounded tip.
    envelope = np.interp(s, [0, 0.10, 0.25, 0.65, 0.84, 1], [0.009, 0.010, 0.017, 0.019, 0.018, 0.018])
    tip = s >= 0.84
    envelope[tip] = 0.0008 + 0.0172 * np.sqrt(1 - ((s[tip] - 0.84) / (1 - 0.84)) ** 2)
    scallops = 0.0024 * np.sin(6 * np.pi * s) ** 2 * np.sin(np.pi * s) ** 0.5
    widths = (envelope - scallops) * scale
    thickness = 0.0009 * scale
    host_position = np.asarray(head.pos).copy()
    frame = head.frame
    while frame is not None:
        host_position += frame.pos
        frame = frame.frame
    web = spec.geom(f"tongs_arm{side}_g")
    neck_x = float(web.pos[0] + web.size[0] - host_position[0])
    neck_y = float(web.pos[1] + sign * (web.size[1] - thickness / 2) - host_position[1])
    transition = np.minimum(s / 0.20, 1.0)
    transition = transition**2 * (3 - 2 * transition)
    inner_profile = neck_y + (inner - neck_y) * transition
    cup = 0.003 * scale * transition
    x = neck_x + (length - neck_x) * s
    points, faces, uv = _surface_grid(x, widths, sign, inner_profile, thickness, cup)
    mesh = _mesh(spec, f"tongs_steel_head{side}", points, faces, uv)
    visual = head.add_geom()
    visual.name = f"tongs_fh{side}_steel_visual"
    visual.type = mujoco.mjtGeom.mjGEOM_MESH
    visual.meshname, visual.material = mesh.name, "tongs_stainless"
    visual.mass, visual.contype, visual.conaffinity, visual.group = 0, 0, 0, 1

    # Convex tiles follow the thin cupped sheet. A single convex hull would
    # fill the cup and bridge every scallop, changing the grasping surface.
    tiles = []
    surface = points.reshape(2, len(s), 9, 3)
    for i in range(0, len(s) - 1, 10):
        for j in range(0, 8, 2):
            vertices = surface[:, i : i + 11, j : j + 3].reshape(-1, 3)
            tile = spec.add_mesh()
            tile.name = f"tongs_steel_collision{side}_{i}_{j}"
            tile.uservert = vertices.ravel().tolist()
            geom = head.add_geom()
            geom.name = f"tongs_fh{side}_steel_collision_{i}_{j}"
            geom.type, geom.meshname = mujoco.mjtGeom.mjGEOM_MESH, tile.name
            for attribute in (
                "friction",
                "condim",
                "solref",
                "solimp",
                "margin",
                "gap",
                "contype",
                "conaffinity",
                "priority",
            ):
                setattr(geom, attribute, getattr(old, attribute))
            geom.group, geom.rgba = 3, [0, 0, 0, 0]
            tiles.append(geom)
    for geom in tiles:
        geom.mass = float(old.mass) / len(tiles)
    spec.delete(old)


def _handle(spec, side: str) -> None:
    sign = 1 if side == "L" else -1
    body = spec.body(f"tongs_arm{side}")
    web = spec.geom(f"tongs_arm{side}_g")
    half_x, half_y, half_z = web.size
    center = np.asarray(web.pos)
    xradius, zradius = 0.81 * half_x, 0.69 * half_z
    # Sixteen shared visual/contact edges bound the steel rim to sixteen convex pieces.
    angle = np.array([0, 4, 8, 14, 20, 26, 32, 36, 40, 44, 48, 54, 60, 66, 72, 76]) * np.pi / 40
    # A rounded rectangular insert lies flush with the calibrated grip plane.
    outline_x = center[0] + xradius * np.sign(np.cos(angle)) * np.abs(np.cos(angle)) ** 0.35
    outline_z = center[2] + zradius * np.sin(angle)
    outer = center[1] + sign * (half_y + 0.00003)
    vertices = [(center[0], outer, center[2])] + list(zip(outline_x, np.full(len(angle), outer), outline_z))
    vertices += [(x, y - sign * 0.0004, z) for x, y, z in vertices]
    count = len(angle) + 1
    faces = []
    for i in range(1, count):
        following = 1 if i + 1 == count else i + 1
        faces.extend(
            (
                (0, following, i),
                (count, count + i, count + following),
                (i, following, count + following),
                (i, count + following, count + i),
            )
        )
    if sign < 0:
        faces = [face[::-1] for face in faces]
    mesh = _mesh(spec, f"tongs_grip_insert{side}", vertices, faces)
    geom = body.add_geom()
    geom.name, geom.meshname, geom.material = mesh.name, mesh.name, "tongs_black_grip"
    geom.type = mujoco.mjtGeom.mjGEOM_MESH
    contact = (
        "friction",
        "condim",
        "solref",
        "solimp",
        "margin",
        "gap",
        "contype",
        "conaffinity",
        "priority",
    )
    for attribute in contact:
        setattr(geom, attribute, getattr(web, attribute))
    geom.mass, geom.group = 0, 1

    # The backing stops at the insert's inner face. Each rim wedge fills the
    # exposed steel outside one insert edge, without steel beneath its contact face.
    inner_depth = half_y + 0.00003 - 0.0004
    backing = body.add_geom()
    backing.name = f"tongs_arm{side}_steel_backing"
    backing.type = mujoco.mjtGeom.mjGEOM_BOX
    backing.size = [half_x, (half_y + inner_depth) / 2, half_z]
    backing.pos = center + [0, sign * (inner_depth - half_y) / 2, 0]
    for attribute in contact:
        setattr(backing, attribute, getattr(web, attribute))
    backing.mass, backing.group, backing.rgba = 0, 3, [0, 0, 0, 0]

    outline = np.column_stack((outline_x - center[0], outline_z - center[2]))
    perimeter = outline / np.max(np.abs(outline) / [half_x, half_z], axis=1)[:, None]
    angles = np.mod(np.arctan2(outline[:, 1], outline[:, 0]), 2 * np.pi)
    corners = np.array([[half_x, half_z], [-half_x, half_z], [-half_x, -half_z], [half_x, -half_z]])
    corner_angles = np.mod(np.arctan2(corners[:, 1], corners[:, 0]), 2 * np.pi)
    for i in range(len(outline)):
        following = (i + 1) % len(outline)
        end = angles[following] if following else 2 * np.pi
        between = corners[(corner_angles > angles[i]) & (corner_angles < end)]
        polygon = np.vstack((outline[i], perimeter[i], between, perimeter[following], outline[following]))
        rim_mesh = spec.add_mesh(name=f"tongs_arm{side}_steel_rim_mesh_{i}")
        rim_mesh.uservert = [
            coordinate
            for depth in (inner_depth, half_y)
            for x, z in polygon
            for coordinate in (center[0] + x, center[1] + sign * depth, center[2] + z)
        ]
        rim = body.add_geom()
        rim.name, rim.meshname = f"tongs_arm{side}_steel_rim_{i}", rim_mesh.name
        rim.type = mujoco.mjtGeom.mjGEOM_MESH
        for attribute in contact:
            setattr(rim, attribute, getattr(web, attribute))
        rim.mass, rim.group, rim.rgba = 0, 3, [0, 0, 0, 0]

    # Keep the calibrated steel mass, COM and inertia on the original geometry.
    web.contype, web.conaffinity = 0, 0


def finish_steel_tongs(spec: mujoco.MjSpec, params: dict, rigid: bool) -> None:
    """Apply the photographed steel finish to narrow steel variants in place."""
    if params["variant"]["family"] != "narrow":
        return
    _materials(spec)
    for geom in list(spec.geoms):
        name = geom.name
        if name.startswith(("tongs_arm", "tongs_hinge")):
            geom.material, geom.rgba = "tongs_stainless", [1, 1, 1, 1]
        elif name.startswith("tongs_ring"):
            geom.material, geom.rgba = "tongs_black_grip", [0.025, 0.028, 0.032, 1]
    for side in ("L", "R"):
        _handle(spec, side)
        if rigid:
            _head(spec, side, params["variant"]["scale"])
    hinge = spec.geom("tongs_hinge")
    for sign in (-1, 1):
        rivet = spec.body("tongs").add_geom()
        rivet.name = f"tongs_pivot_rivet_{sign}"
        rivet.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        rivet.size = [0.003, 0.0005, 0]
        rivet.pos = [0.004, 0, sign * (hinge.size[2] + 0.0005)]
        rivet.material = "tongs_stainless"
        rivet.mass, rivet.contype, rivet.conaffinity, rivet.group = 0, 0, 0, 1

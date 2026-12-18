"""Geometry, dynamics and export checks for the photographed steel tongs."""

import sys
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugins"))
from abc_tongs_tasks.steel import finish_steel_tongs


@pytest.fixture
def tongs():
    spec = mujoco.MjSpec()
    root = spec.worldbody.add_body(name="tongs", pos=[0, 0, 0.3])
    root.add_freejoint()
    root.add_geom(name="tongs_hinge", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.012, 0.012, 0.009], mass=0.02)
    for side, sign in (("L", 1), ("R", -1)):
        arm = root.add_body(name=f"tongs_arm{side}", pos=[0, sign * 0.04, 0])
        joint = arm.add_joint(type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, sign])
        joint.stiffness = [0.7, 0, 0]
        joint.damping = [0.01, 0, 0]
        arm.add_geom(
            name=f"tongs_arm{side}_g",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.08, 0, 0],
            size=[0.065, 0.0015, 0.009],
            mass=0.02,
        )
        head = arm.add_body(name=f"tongs_fh{side}_h", pos=[0.15, 0, 0])
        mesh = spec.add_mesh(name=f"head_{side}")
        vertices = [[x, y, z] for x in (0, 0.09) for y in (-0.007, 0.007) for z in (-0.004, 0.004)]
        mesh.uservert = np.asarray(vertices).ravel().tolist()
        head.add_geom(
            name=f"tongs_fh{side}_flex_rigid",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=mesh.name,
            mass=0.01,
            friction=[0.8, 0.01, 0.001],
        )
    return spec


def _finish(spec):
    finish_steel_tongs(spec, {"variant": {"family": "narrow", "scale": 1.0}}, rigid=True)


def test_watertight_outward_meshes_and_distinct_scallops(tongs):
    _finish(tongs)
    for mesh in tongs.meshes:
        if not mesh.name.startswith(("tongs_steel_head", "tongs_grip_insert")):
            continue
        v = np.asarray(mesh.uservert).reshape(-1, 3)
        f = np.asarray(mesh.userface).reshape(-1, 3)
        edges = Counter(tuple(sorted(edge)) for face in f for edge in zip(face, np.roll(face, -1)))
        assert set(edges.values()) == {2}
        volume = np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum() / 6
        assert volume > 0
        if mesh.name.startswith("tongs_steel_head"):
            grid = v.reshape(2, 121, 9, 3)
            width = grid[0, :, -1, 2]
            peaks = np.where((width[1:-1] > width[:-2]) & (width[1:-1] > width[2:]))[0]
            assert len(peaks) >= 5
            assert np.ptp(v[:, 2]) > 0.03
            np.testing.assert_allclose(np.abs(grid[1, :, :, 1] - grid[0, :, :, 1]), 0.0009, atol=1e-9)


def test_mass_hinge_and_grip_geometry_are_preserved(tongs):
    before = tongs.compile()
    _finish(tongs)
    after = tongs.compile()
    assert after.nq == before.nq
    assert after.nv == before.nv
    assert after.nflex == 0
    np.testing.assert_allclose(after.body_mass.sum(), before.body_mass.sum(), rtol=1e-12)
    np.testing.assert_array_equal(after.jnt_stiffness, before.jnt_stiffness)
    np.testing.assert_array_equal(after.dof_damping, before.dof_damping)
    for side in ("L", "R"):
        name = f"tongs_arm{side}_g"
        for attr in ("size", "pos", "friction"):
            np.testing.assert_array_equal(getattr(before.geom(name), attr), getattr(after.geom(name), attr))
        assert after.geom(name).contype == after.geom(name).conaffinity == 0
        for attr in ("mass", "ipos", "inertia", "iquat"):
            np.testing.assert_array_equal(
                getattr(before.body(f"tongs_arm{side}"), attr),
                getattr(after.body(f"tongs_arm{side}"), attr),
            )
        visual = after.geom(f"tongs_fh{side}_steel_visual")
        assert visual.contype == visual.conaffinity == 0
        colliders = [g for g in tongs.geoms if g.name.startswith(f"tongs_fh{side}_steel_collision")]
        assert len(colliders) == 48
        assert all(g.contype and g.conaffinity for g in colliders)
        assert all(g.group == 3 for g in colliders)
    d = mujoco.MjData(after)
    for _ in range(100):
        mujoco.mj_step(after, d)
    assert np.isfinite(d.qpos).all()
    assert not d.warning.number.any()


def test_rigid_inserts_match_visual_outline_and_bound_collision_cost(tongs):
    finish_steel_tongs(tongs, {"variant": {"family": "narrow", "scale": 1.0}}, rigid=False)
    for side in ("L", "R"):
        insert = tongs.geom(f"tongs_grip_insert{side}")
        assert insert.contype == insert.conaffinity == 1
        assert insert.mass == 0
        assert insert.material == "tongs_black_grip"
        vertices = np.asarray(tongs.mesh(insert.meshname).uservert).reshape(-1, 3)
        assert len(vertices) == 2 * 17
        np.testing.assert_allclose(np.ptp(vertices[:, 1]), 0.0004, atol=1e-15)
        web = tongs.geom(f"tongs_arm{side}_g")
        for attr in ("friction", "condim", "solref", "solimp", "margin", "gap", "priority"):
            np.testing.assert_array_equal(getattr(insert, attr), getattr(web, attr))
        arm_colliders = [geom for geom in tongs.body(f"tongs_arm{side}").geoms if geom.contype or geom.conaffinity]
        assert len(arm_colliders) == 18
        assert all(geom.mass == 0 for geom in arm_colliders)

        # Bound the change from the original 80-edge visual outline on this web.
        angle = np.linspace(0, 2 * np.pi, 81)[:-1]
        original = np.column_stack(
            (
                web.pos[0] + 0.81 * web.size[0] * np.sign(np.cos(angle)) * np.abs(np.cos(angle)) ** 0.35,
                web.pos[2] + 0.69 * web.size[2] * np.sin(angle),
            )
        )
        outline = vertices[1:17][:, [0, 2]]
        start, end = outline, np.roll(outline, -1, axis=0)
        edge = end - start
        offset = original[:, None, :] - start
        fraction = np.clip(np.sum(offset * edge, axis=2) / np.sum(edge * edge, axis=1), 0, 1)
        distance = np.linalg.norm(offset - fraction[:, :, None] * edge, axis=2)
        assert distance.min(axis=1).max() <= 0.000390


@pytest.mark.parametrize("side,sign", [("L", 1), ("R", -1)])
@pytest.mark.parametrize("surface", ["rubber", "bare_steel"])
def test_probe_contacts_visible_surface_without_steel_under_pad(tongs, side, sign, surface):
    finish_steel_tongs(tongs, {"variant": {"family": "narrow", "scale": 1.0}}, rigid=False)
    probe = tongs.worldbody.add_body(name="contact_probe")
    probe.add_freejoint(name="contact_probe_free")
    radius, penetration = 0.001, 0.0001
    probe.add_geom(name="contact_probe", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[radius, 0, 0], mass=0.001)
    model = tongs.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    web = model.geom(f"tongs_arm{side}_g")
    position = np.array(
        [
            0 if surface == "rubber" else 0.95 * web.size[0],
            sign * (web.size[1] + (0.00003 if surface == "rubber" else 0) + radius - penetration),
            0,
        ]
    )
    address = model.jnt_qposadr[model.joint("contact_probe_free").id]
    data.qpos[address : address + 3] = data.geom_xpos[web.id] + data.geom_xmat[web.id].reshape(3, 3) @ position
    mujoco.mj_forward(model, data)
    probe_id = model.geom("contact_probe").id
    touched = {
        model.geom(int(contact.geom[1] if contact.geom[0] == probe_id else contact.geom[0])).name
        for contact in data.contact
        if probe_id in contact.geom and contact.dist < 0
    }
    assert touched
    if surface == "rubber":
        assert touched == {f"tongs_grip_insert{side}"}
    else:
        assert all(name.startswith(f"tongs_arm{side}_steel_rim_") for name in touched)
    assert not data.warning.number.any()


def test_texture_and_geometry_survive_scene_export(tongs, tmp_path):
    _finish(tongs)
    before = tongs.compile()
    destination = tmp_path / "tongs.xml"
    tongs.to_file(str(destination))
    after = mujoco.MjModel.from_xml_path(str(destination))
    np.testing.assert_array_equal(after.tex_data, before.tex_data)
    assert after.ngeom == before.ngeom
    assert after.nmesh == before.nmesh
    assert after.ntex == 1
    assert after.mat_metallic.max() == pytest.approx(0.9)


def test_silicone_family_is_unchanged(tongs):
    before = tongs.to_xml()
    finish_steel_tongs(tongs, {"variant": {"family": "oval"}}, rigid=True)
    assert tongs.to_xml() == before


def test_calibrated_mode_retains_head_physics(tongs):
    before = tongs.compile()
    finish_steel_tongs(tongs, {"variant": {"family": "narrow", "scale": 1.0}}, rigid=False)
    after = tongs.compile()
    np.testing.assert_array_equal(after.body_mass, before.body_mass)
    np.testing.assert_array_equal(after.body_inertia, before.body_inertia)
    np.testing.assert_array_equal(after.body_ipos, before.body_ipos)
    np.testing.assert_array_equal(after.body_iquat, before.body_iquat)
    for side in ("L", "R"):
        assert after.geom(f"tongs_fh{side}_flex_rigid").contype == 1

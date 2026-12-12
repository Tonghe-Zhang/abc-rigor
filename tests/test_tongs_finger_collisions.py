"""Real mesh/contact regressions for asset-pack linear fingertip composition."""

import gzip
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugins"))
from abc_tongs_tasks import _install_station_hook, _install_torsion_hook, _pad_tongs_pairs
from abc_tongs_tasks.finger_collisions import (
    PAD_NAMES,
    _DATA,
    install_linear_finger_collisions,
    pad_piece_names,
)


@pytest.fixture
def spec(tmp_path):
    data = json.loads(_DATA.read_text())
    s = mujoco.MjSpec()
    for side in ("left", "right"):
        name = f"tip_{side}"
        source = Path(__file__).parent / "fixtures" / "tongs_linear_4310" / f"{name}.stl.gz"
        target = tmp_path / f"{name}.stl"
        target.write_bytes(gzip.decompress(source.read_bytes()))
        s.add_mesh(name=name, file=str(target))
    for index, name in enumerate(PAD_NAMES):
        side = "left" if "_tip_left_" in name else "right"
        source = data["source_visual_transforms"][f"tip_{side}"]
        body = s.worldbody.add_body(
            name=name.removesuffix("_pad"), pos=[index * 0.3, 0, 0],
            mass=0.0710042, inertia=[6.24193e-5, 6.01079e-5, 2.83591e-5],
            ipos=[-0.0224716, 0.0143408, -0.0426253], explicitinertial=True,
        )
        body.add_freejoint()
        geometry = dict(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"tip_{side}", **source)
        body.add_geom(name=name + "_visual", contype=0, conaffinity=0, group=2, density=0, **geometry)
        body.add_geom(
            name=name, group=3, condim=6, friction=[1.5, 0.1, 0.01],
            solref=[0.004, 1], solimp=[0.95, 0.99, 0.001, 0.5, 2],
            margin=0, gap=0, **geometry,
        )
    return s


def test_preserves_visuals_body_dynamics_and_all_contact_materials(spec):
    before = spec.compile()
    install_linear_finger_collisions(spec)
    after = spec.compile()
    assert len(pad_piece_names(after, PAD_NAMES)) == 56
    assert (after.nq, after.nv) == (before.nq, before.nv)
    for field in ("body_mass", "body_inertia", "body_ipos", "body_iquat", "jnt_stiffness", "dof_damping"):
        np.testing.assert_array_equal(getattr(after, field), getattr(before, field))
    for pad in PAD_NAMES:
        for field in ("pos", "quat", "size", "rgba", "group", "contype", "conaffinity"):
            np.testing.assert_array_equal(
                getattr(after.geom(pad + "_visual"), field), getattr(before.geom(pad + "_visual"), field)
            )
        pieces = [name for name in pad_piece_names(after, PAD_NAMES) if name == pad or name.startswith(pad + "__")]
        for name in pieces:
            assert after.geom(name).bodyid == before.geom(pad).bodyid
            for field in ("friction", "condim", "contype", "conaffinity", "solref", "solimp", "margin", "gap"):
                np.testing.assert_array_equal(getattr(after.geom(name), field), getattr(before.geom(pad), field))


def test_saved_episode_void_contacts_are_removed_without_removing_distal_pad(spec):
    probes = json.loads((Path(__file__).parent / "fixtures/tongs_linear_4310/episode0016-probes.json").read_text())
    probe = spec.worldbody.add_body(name="probe")
    probe.add_freejoint(name="probe_joint")
    probe.add_geom(name="probe", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.0002, 0, 0], mass=0.001)
    baseline = spec.compile()
    install_linear_finger_collisions(spec)
    candidate = spec.compile()
    for model, fixed in ((baseline, False), (candidate, True)):
        d = mujoco.MjData(model)
        for row in probes:
            pad = row["pad"]
            d.joint("probe_joint").qpos[:3] = model.body(pad.removesuffix("_pad")).pos + row["body_point"]
            mujoco.mj_forward(model, d)
            family = [
                n for n in pad_piece_names(model, PAD_NAMES) if n == pad or n.startswith(pad + "__")
            ]
            distances = [
                mujoco.mj_geomDistance(model, d, model.geom(name).id, model.geom("probe").id, 1.0, None)
                for name in family
            ]
            if fixed:
                assert min(distances) > 0.0005
            else:
                assert min(distances) < 0
        if fixed:
            # A probe embedded in the actual distal solid must still contact it.
            for pad in PAD_NAMES:
                gid = model.geom(pad).id
                d.joint("probe_joint").qpos[:3] = d.geom_xpos[gid]
                mujoco.mj_forward(model, d)
                assert mujoco.mj_geomDistance(model, d, gid, model.geom("probe").id, 1.0, None) < 0


def test_all_piece_pairs_and_calibration_are_required(spec, monkeypatch):
    install_linear_finger_collisions(spec)
    for side in ("L", "R"):
        b = spec.worldbody.add_body(name=f"tongs_arm{side}")
        b.add_geom(name=f"tongs_arm{side}_g", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.01] * 3)
    calls = []

    def original(scene, pads, torsion):
        calls.append((list(pads), torsion))
        for pad in pads:
            for side in ("L", "R"):
                scene.add_pair(
                    geomname1=pad, geomname2=f"tongs_arm{side}_g",
                    friction=[1.3, 1.3, torsion, 0.001, 0.001], condim=6,
                )
        return len(pads) * 2

    monkeypatch.setitem(sys.modules, "bread_env", SimpleNamespace(add_gripper_tongs_pairs=original))
    _install_torsion_hook(0.05)
    import bread_env

    assert bread_env.add_gripper_tongs_pairs(spec, PAD_NAMES) == 112
    assert len(calls[0][0]) == 56
    model = spec.compile()
    env = SimpleNamespace(model=model, pad_geoms=PAD_NAMES)
    pairs = _pad_tongs_pairs(env)
    assert len(pairs) == 112
    np.testing.assert_allclose(model.pair_friction[pairs], np.tile([1.3, 1.3, 0.05, 0.001, 0.001], (112, 1)))
    spec.delete(list(spec.pairs)[-1])
    with pytest.raises(RuntimeError, match="every pad piece"):
        _pad_tongs_pairs(SimpleNamespace(model=spec.compile(), pad_geoms=PAD_NAMES))


def test_unknown_source_fails_before_geometry_changes(spec):
    mesh = spec.mesh("tip_right")
    Path(mesh.file).write_bytes(b"unrecognized asset")
    before = [g.name for g in spec.geoms]
    with pytest.raises(ValueError, match="unrecognized"):
        install_linear_finger_collisions(spec)
    assert [g.name for g in spec.geoms] == before


def test_partial_family_is_rejected(spec):
    install_linear_finger_collisions(spec)
    spec.delete(spec.geom(PAD_NAMES[0] + "__support_left_tip"))
    with pytest.raises(ValueError, match="incomplete collision pieces"):
        pad_piece_names(spec, PAD_NAMES)


def test_entire_missing_piece_family_is_rejected(spec):
    install_linear_finger_collisions(spec)
    for geom in list(spec.geoms):
        if geom.name.startswith(PAD_NAMES[0] + "__"):
            spec.delete(geom)
    for source in (spec, spec.compile()):
        with pytest.raises(ValueError, match="incomplete collision pieces"):
            pad_piece_names(source, PAD_NAMES)


def test_real_station_hook_keeps_public_pad_names(spec, monkeypatch):
    import abc_tongs_tasks

    monkeypatch.setitem(sys.modules, "robot_v4", SimpleNamespace(attach_robot=lambda *args: list(PAD_NAMES)))
    calls = []
    monkeypatch.setattr(abc_tongs_tasks.abc_hw, "compose", lambda *args, **kwargs: calls.append(kwargs))
    _install_station_hook(None, "linear")
    import robot_v4

    assert robot_v4.attach_robot(spec) == list(PAD_NAMES)
    assert len(pad_piece_names(spec.compile(), PAD_NAMES)) == 56
    assert calls == [{"physical_gripper": "linear"}]

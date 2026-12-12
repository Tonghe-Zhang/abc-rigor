"""Native contact and construction contracts for the authored plugin crank CAD."""

import gzip
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugins"))
from abc_tongs_tasks import (
    _install_station_hook,
    _install_torsion_hook,
    _pad_tongs_pairs,
)
from abc_tongs_tasks.crank_finger_collisions import (
    MARKER,
    PAD_NAMES,
    install_crank_finger_collisions,
    piece_names,
    validate_crank_finger_model,
)
from abc_tongs_tasks.finger_collisions import pad_piece_names

FIXTURES = Path(__file__).parent / "fixtures" / "tongs_crank_4310"


def test_geometry_and_revision_use_one_immutable_source_read(tmp_path, monkeypatch):
    from abc_tongs_tasks import crank_finger_collisions as module

    piece = {
        "name": "tetrahedron",
        "vertices": [[0, 0, 0], [0.001, 0, 0], [0, 0.001, 0], [0, 0, 0.001]],
    }
    original = json.dumps(
        {
            "version": "plugin-crank-v2",
            "sides": {side: {"pieces": [piece]} for side in ("left", "right")},
        }
    ).encode()
    path = tmp_path / "geometry.json"
    path.write_bytes(original)
    caches = (
        module._geometry_bytes,
        module.collision_geometry,
        module.geometry_identity,
    )
    for cached in caches:
        cached.cache_clear()
    try:
        with monkeypatch.context() as patch:
            patch.setattr(module, "GEOMETRY_PATH", path)
            parsed = module.collision_geometry()
            path.write_bytes(b"changed after the source snapshot was loaded")
            assert module.collision_geometry() is parsed
            assert module.geometry_identity() == (
                "plugin-crank-v2:" + hashlib.sha256(original).hexdigest()
            )
    finally:
        for cached in caches:
            cached.cache_clear()


@pytest.fixture
def spec(tmp_path):
    frames = json.loads((FIXTURES / "source-frames.json").read_text())
    scene = mujoco.MjSpec()
    scene.option.gravity = [0, 0, 0]
    for side in ("left", "right"):
        target = tmp_path / f"tip_{side}.stl"
        target.write_bytes(
            gzip.decompress((FIXTURES / f"tip_{side}.stl.gz").read_bytes())
        )
        scene.add_mesh(name=f"crank_tip_{side}", file=str(target))
    for index, pad in enumerate(PAD_NAMES):
        side = "left" if "_tip_left_" in pad else "right"
        frame = frames[side]
        inertia = frame["inertial"]
        body = scene.worldbody.add_body(
            name=pad.removesuffix("_pad"),
            pos=[index * 0.3, 0, 0],
            explicitinertial=True,
            mass=float(inertia["mass"]),
            inertia=np.fromstring(inertia["diaginertia"], sep=" "),
            ipos=np.fromstring(inertia.get("pos", "0 0 0"), sep=" "),
            iquat=np.fromstring(inertia.get("quat", "1 0 0 0"), sep=" "),
        )
        body.add_freejoint()
        geometry = {
            "type": mujoco.mjtGeom.mjGEOM_MESH,
            "meshname": f"crank_tip_{side}",
            "pos": np.fromstring(frame["geom"].get("pos", "0 0 0"), sep=" "),
            "quat": np.fromstring(frame["geom"].get("quat", "1 0 0 0"), sep=" "),
            "density": 0,
        }
        body.add_geom(
            name=pad + "_visual", contype=0, conaffinity=0, group=2, **geometry
        )
        body.add_geom(
            name=pad,
            contype=1,
            conaffinity=2,
            group=3,
            condim=6,
            friction=[2, 0.1, 0.01],
            solref=[0.02, 1],
            solimp=[0.9, 0.95, 0.001, 0.5, 2],
            **geometry,
        )
    return scene


def test_exact_authored_dynamics_visuals_and_contact_materials(spec):
    baseline = spec.compile()
    install_crank_finger_collisions(spec)
    candidate = spec.compile()
    validate_crank_finger_model(candidate)
    assert (candidate.nq, candidate.nv, candidate.nu) == (
        baseline.nq,
        baseline.nv,
        baseline.nu,
    )
    for field in (
        "body_mass",
        "body_inertia",
        "body_ipos",
        "body_iquat",
        "jnt_stiffness",
        "dof_damping",
        "dof_armature",
    ):
        np.testing.assert_array_equal(
            getattr(candidate, field), getattr(baseline, field)
        )
    resolved = pad_piece_names(candidate, PAD_NAMES)
    assert len(resolved) == sum(len(piece_names(pad)) for pad in PAD_NAMES)
    for pad in PAD_NAMES:
        visual = pad + "_visual"
        for field in ("pos", "quat", "size", "rgba", "group", "contype", "conaffinity"):
            np.testing.assert_array_equal(
                getattr(candidate.geom(visual), field),
                getattr(baseline.geom(visual), field),
            )
        for name in piece_names(pad):
            for field in (
                "friction",
                "condim",
                "priority",
                "solmix",
                "contype",
                "conaffinity",
                "solref",
                "solimp",
                "margin",
                "gap",
            ):
                np.testing.assert_array_equal(
                    getattr(candidate.geom(name), field),
                    getattr(baseline.geom(pad), field),
                )
            assert spec.geom(name).density == spec.geom(name).mass == 0


def test_closing_recess_has_no_false_contact_and_actual_face_remains(spec):
    probes = json.loads((FIXTURES / "probes.json").read_text())
    probe = spec.worldbody.add_body(name="probe")
    probe.add_freejoint(name="probe_joint")
    probe.add_geom(
        name="probe",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.0001, 0, 0],
        mass=0.001,
        contype=2,
        conaffinity=1,
    )
    baseline = spec.compile()
    install_crank_finger_collisions(spec)
    candidate = spec.compile()
    frames = json.loads((FIXTURES / "source-frames.json").read_text())
    for model, corrected in ((baseline, False), (candidate, True)):
        data = mujoco.MjData(model)
        for pad in PAD_NAMES:
            side = "left" if "_tip_left_" in pad else "right"
            pose = frames[side]["geom"]
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(
                rotation, np.fromstring(pose.get("quat", "1 0 0 0"), sep=" ")
            )
            offset = np.fromstring(pose.get("pos", "0 0 0"), sep=" ")
            for case in probes[side]:
                point = rotation.reshape(3, 3) @ np.asarray(case["raw_m"]) + offset
                point += model.body(pad.removesuffix("_pad")).pos
                data.joint("probe_joint").qpos[:3] = point
                mujoco.mj_forward(model, data)
                family = piece_names(pad) if corrected else [pad]
                distance = min(
                    mujoco.mj_geomDistance(
                        model,
                        data,
                        model.geom(name).id,
                        model.geom("probe").id,
                        1,
                        None,
                    )
                    for name in family
                )
                if case["name"] == "distal_closing_side_void":
                    assert distance > 0.0005 if corrected else distance < -0.001
                elif case["name"] == "authored_surface_control":
                    assert distance < 0
                else:
                    assert distance > 0


def test_existing_pairs_expand_without_changing_effective_parameters(spec):
    target = spec.worldbody.add_body(name="object")
    target.add_geom(name="object", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.01] * 3)
    spec.add_pair(
        name="pad_contact",
        geomname1=PAD_NAMES[0],
        geomname2="object",
        condim=6,
        friction=[1.3, 1.3, 0.05, 0.001, 0.001],
        solref=[0.004, 1],
        solreffriction=[0.003, 1],
        solimp=[0.95, 0.99, 0.001, 0.5, 2],
    )
    baseline = spec.compile()
    install_crank_finger_collisions(spec)
    candidate = spec.compile()
    assert candidate.npair == len(piece_names(PAD_NAMES[0]))
    for field in (
        "pair_dim",
        "pair_friction",
        "pair_solref",
        "pair_solreffriction",
        "pair_solimp",
        "pair_margin",
        "pair_gap",
    ):
        expected = np.repeat(getattr(baseline, field), candidate.npair, axis=0)
        np.testing.assert_array_equal(getattr(candidate, field), expected)


def test_tongs_pair_hook_sees_every_crank_piece(spec, monkeypatch):
    install_crank_finger_collisions(spec)
    body = spec.worldbody.add_body(name="tongs_armL")
    body.add_geom(name="tongs_armL_g", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.01] * 3)

    def original(scene, pads, torsion):
        for pad in pads:
            scene.add_pair(
                geomname1=pad,
                geomname2="tongs_armL_g",
                friction=[1.3, 1.3, torsion, 0.001, 0.001],
                condim=6,
            )

    monkeypatch.setitem(
        sys.modules, "bread_env", SimpleNamespace(add_gripper_tongs_pairs=original)
    )
    _install_torsion_hook(0.05)
    import bread_env

    bread_env.add_gripper_tongs_pairs(spec, PAD_NAMES)
    model = spec.compile()
    pairs = _pad_tongs_pairs(SimpleNamespace(model=model, pad_geoms=PAD_NAMES))
    assert len(pairs) == sum(len(piece_names(pad)) for pad in PAD_NAMES)
    np.testing.assert_array_equal(model.pair_friction[pairs, 2], 0.05)


def test_authored_or_stale_compiled_model_is_rejected(spec, tmp_path):
    with pytest.raises(ValueError, match="lacks"):
        validate_crank_finger_model(spec.compile())
    install_crank_finger_collisions(spec)
    model = spec.compile()
    target = tmp_path / "qualified.mjb"
    mujoco.mj_saveModel(model, str(target))
    validate_crank_finger_model(mujoco.MjModel.from_binary_path(str(target)))
    spec.text(MARKER).data = "stale"
    with pytest.raises(ValueError, match="stale"):
        validate_crank_finger_model(spec.compile())


def test_unknown_source_is_rejected_before_mutation(spec):
    before = [geom.name for geom in spec.geoms]
    Path(spec.mesh("crank_tip_right").file).write_bytes(b"unrecognized mesh")
    with pytest.raises(ValueError, match="Unrecognized"):
        install_crank_finger_collisions(spec)
    assert [geom.name for geom in spec.geoms] == before


def test_missing_piece_and_double_install_are_rejected(spec):
    install_crank_finger_collisions(spec)
    with pytest.raises(ValueError, match="already installed"):
        install_crank_finger_collisions(spec)
    for geom in list(spec.geoms):
        if geom.name.startswith(PAD_NAMES[0] + "__"):
            spec.delete(geom)
    with pytest.raises(ValueError, match="incomplete"):
        pad_piece_names(spec, PAD_NAMES)
    with pytest.raises(ValueError, match="Incomplete"):
        validate_crank_finger_model(spec.compile())


def test_supplemental_whole_tip_substitution_is_rejected(spec):
    install_crank_finger_collisions(spec)
    extra = piece_names(PAD_NAMES[0])[1]
    spec.geom(extra).meshname = "crank_tip_left"
    with pytest.raises(ValueError, match="Unqualified plugin crank piece"):
        validate_crank_finger_model(spec.compile())


@pytest.mark.parametrize(
    "field,value",
    [
        ("scale", [1, 1, 1.1]),
        ("refpos", [0.001, 0, 0]),
        ("refquat", [0, 1, 0, 0]),
    ],
)
def test_unsupported_source_transform_fails_before_mutation(spec, field, value):
    before = [geom.name for geom in spec.geoms]
    setattr(spec.mesh("crank_tip_right"), field, value)
    with pytest.raises(ValueError, match="Unsupported"):
        install_crank_finger_collisions(spec)
    assert [geom.name for geom in spec.geoms] == before


def test_both_pair_endpoints_expand_and_unrelated_pair_is_unchanged(spec, monkeypatch):
    import copy

    from abc_tongs_tasks import crank_finger_collisions

    geometry = copy.deepcopy(crank_finger_collisions.collision_geometry())
    for side, count in (("left", 2), ("right", 3)):
        geometry["sides"][side]["pieces"] = geometry["sides"][side]["pieces"][:count]
    monkeypatch.setattr(crank_finger_collisions, "collision_geometry", lambda: geometry)
    first, second = PAD_NAMES[:2]
    spec.add_pair(
        name="finger_pair",
        geomname1=first,
        geomname2=second,
        friction=[1.2, 1.2, 0.03, 0.001, 0.001],
        condim=6,
    )
    for name in ("object_a", "object_b"):
        spec.worldbody.add_body(name=name).add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.01] * 3,
        )
    spec.add_pair(name="unrelated", geomname1="object_a", geomname2="object_b")
    baseline = spec.compile()
    install_crank_finger_collisions(spec)
    candidate = spec.compile()
    assert candidate.npair == len(piece_names(first)) * len(piece_names(second)) + 1
    for field in ("friction", "solref", "solimp", "margin", "gap"):
        np.testing.assert_array_equal(
            getattr(candidate.pair("unrelated"), field),
            getattr(baseline.pair("unrelated"), field),
        )
    observed = {
        frozenset((candidate.geom(int(a)).name, candidate.geom(int(b)).name))
        for a, b in zip(candidate.pair_geom1, candidate.pair_geom2, strict=True)
        if candidate.geom(int(a)).name != "object_a"
    }
    assert observed == {
        frozenset((a, b)) for a in piece_names(first) for b in piece_names(second)
    }


def test_station_hook_installs_before_hardware_composition(spec, monkeypatch):
    import abc_tongs_tasks

    monkeypatch.setitem(
        sys.modules,
        "robot_v4",
        SimpleNamespace(attach_robot=lambda *args: list(PAD_NAMES)),
    )
    calls = []

    def compose(scene, variant, physical_gripper):
        validate_crank_finger_model(scene.compile())
        calls.append(physical_gripper)

    monkeypatch.setattr(abc_tongs_tasks.abc_hw, "compose", compose)
    _install_station_hook(None, "crank")
    import robot_v4

    assert robot_v4.attach_robot(spec, "crank") == list(PAD_NAMES)
    assert calls == ["crank"]

"""CPU native crank construction, contact ownership and cache regressions."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

import abc_sim
from abc_sim.crank_contact import (
    CONTACT_FIELDS,
    FINGERS,
    PAIR_FIELDS,
    apply_crank_contact_geometry,
    compile_crank_scene,
    validate_crank_contact_model,
)
from abc_sim.physics import apply_physics_profile
from abc_sim.plugins import compile_built_scene

MODELS = Path(abc_sim.__file__).parent / "models"


def source(name="yam_grab_clutter_scene.xml"):
    return mujoco.MjSpec.from_file(str(MODELS / name))


@pytest.mark.parametrize(
    "name",
    [
        "yam_bimanual_empty.xml",
        "yam_grab_clutter_scene.xml",
        "yam_marker_scene.xml",
        "yam_marker_cap_scene.xml",
        "yam_drawer_scene.xml",
        "yam_conveyor_pick_scene.xml",
        "yam_sweep_scene.xml",
    ],
)
def test_native_full_model_inertia_material_and_visuals(name):
    spec = source(name)
    if (
        name == "yam_marker_scene.xml"
        and not (MODELS / "assets/marker/meshes/marker.obj").exists()
    ):
        pytest.skip(
            "Local marker task assets are not provisioned; source transform is tested separately"
        )
    baseline = spec.compile()
    donors = {}
    for arm, side, body_name in FINGERS:
        down = spec.body(f"{arm}_{'lf' if side == 'left' else 'rf'}_down")
        donor = next(g for g in down.geoms if g.type == mujoco.mjtGeom.mjGEOM_BOX)
        donors[body_name] = {
            k: np.array(getattr(donor, k), copy=True) for k in CONTACT_FIELDS
        }
    candidate = compile_crank_scene(spec)
    for field in (
        "body_mass",
        "body_inertia",
        "body_ipos",
        "body_iquat",
        "dof_armature",
        "dof_damping",
        "dof_frictionloss",
        "actuator_gainprm",
        "actuator_biasprm",
        "actuator_ctrlrange",
        "actuator_forcerange",
        "jnt_range",
        "body_parentid",
    ):
        np.testing.assert_array_equal(
            getattr(candidate, field), getattr(baseline, field), err_msg=field
        )
    for body_name, values in donors.items():
        for geom in spec.body(body_name).geoms:
            if "__crank_v3_" in geom.name:
                assert geom.density == 0
                for field, value in values.items():
                    np.testing.assert_array_equal(getattr(geom, field), value)
    # Geom additions shift numeric IDs. Compare every original geom in body-local order.
    for bid in range(baseline.nbody):
        old = np.flatnonzero(baseline.geom_bodyid == bid)
        new = [
            gid
            for gid in np.flatnonzero(candidate.geom_bodyid == bid)
            if "__crank_v3_" not in candidate.geom(int(gid)).name
        ]
        assert len(old) == len(new)
        for first, second in zip(old, new, strict=True):
            for field in (
                "geom_type",
                "geom_pos",
                "geom_quat",
                "geom_size",
                "geom_friction",
                "geom_solref",
                "geom_solimp",
                "geom_priority",
                "geom_margin",
                "geom_gap",
            ):
                np.testing.assert_array_equal(
                    getattr(baseline, field)[first], getattr(candidate, field)[second]
                )
            if baseline.geom_type[first] == mujoco.mjtGeom.mjGEOM_MESH:
                bm, cm = baseline.geom_dataid[first], candidate.geom_dataid[second]
                bv, cv = baseline.mesh_vertadr[bm], candidate.mesh_vertadr[cm]
                n = baseline.mesh_vertnum[bm]
                np.testing.assert_array_equal(
                    baseline.mesh_vert[bv : bv + n], candidate.mesh_vert[cv : cv + n]
                )
                bf, cf = baseline.mesh_faceadr[bm], candidate.mesh_faceadr[cm]
                n = baseline.mesh_facenum[bm]
                np.testing.assert_array_equal(
                    baseline.mesh_face[bf : bf + n], candidate.mesh_face[cf : cf + n]
                )
    # Reapplication to source/spec caches is idempotent.
    apply_crank_contact_geometry(spec)
    assert spec.compile().ngeom == candidate.ngeom


def test_all_authored_native_crank_scene_transforms():
    checked = []
    for path in sorted(MODELS.glob("*.xml")):
        if 'name="left_link_left_finger"' not in path.read_text():
            continue
        spec = mujoco.MjSpec.from_file(str(path))
        apply_crank_contact_geometry(spec)
        for _, side, name in FINGERS:
            expected = 42 if side == "left" else 50
            assert (
                sum("__crank_v3_" in g.name for g in spec.body(name).geoms) == expected
            )
        checked.append(path.name)
    assert "yam_marker_scene.xml" in checked and "yam_sweep_scene.xml" in checked
    assert len(checked) >= 20


def test_explicit_pairs_retire_old_contacts_and_keep_parameters():
    spec = source()
    down = spec.body("left_lf_down")
    boxes = [g for g in down.geoms if g.type == mujoco.mjtGeom.mjGEOM_BOX]
    probe = spec.worldbody.add_geom(
        name="pair_probe", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.001, 0, 0]
    )
    for i, box in enumerate(boxes):
        box.name = f"old_pad_{i}"
        pair = spec.add_pair(
            name=f"test_pair_{i}", geomname1=box.name, geomname2=probe.name
        )
        pair.friction = [3, 2, 0.04, 0.005, 0.006]
        pair.condim, pair.solref, pair.margin = 6, [0.006, 1], 0.0001
    values = {field: np.array(getattr(pair, field), copy=True) for field in PAIR_FIELDS}
    model = compile_crank_scene(spec)
    assert (
        len(spec.pairs) == 42
    )  # Equal old-pad overrides do not create duplicate pairs.
    for pair in spec.pairs:
        assert "__crank_v3_" in pair.geomname1
        for field, value in values.items():
            np.testing.assert_array_equal(getattr(pair, field), value)
    for old in boxes:
        assert old.density == 1000 and old.contype == old.conaffinity == 0
    assert model.npair == 42


def test_conflicting_pair_overrides_fail_explicitly():
    spec = source()
    boxes = [
        g
        for g in spec.body("left_lf_down").geoms
        if g.type == mujoco.mjtGeom.mjGEOM_BOX
    ]
    spec.worldbody.add_geom(
        name="probe", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.001, 0, 0]
    )
    for i, geom in enumerate(boxes):
        geom.name = f"old_{i}"
        pair = spec.add_pair(geomname1=geom.name, geomname2="probe")
        pair.friction = [i + 1, i + 1, 0.01, 0.001, 0.001]
    with pytest.raises(ValueError, match="Conflicting explicit pairs"):
        apply_crank_contact_geometry(spec)


def test_precompiled_models_fail_before_environment_swap():
    env = abc_sim.make_env("grab_clutter", render_cameras=False)
    try:
        env.reset(randomize=False)
        old_model, old_data = env.model, env.data
        obsolete = source().compile()
        with pytest.raises(ValueError, match="Obsolete compiled crank"):
            env.reload_from_model(obsolete)
        assert env.model is old_model and env.data is old_data
        with pytest.raises(ValueError, match="Obsolete compiled crank"):
            compile_built_scene(env, obsolete)
        candidate = compile_built_scene(env, source())
        env.reload_from_model(candidate)
        validate_crank_contact_model(env.model)
    finally:
        env.close()


@pytest.mark.parametrize(
    "task", ["grab_clutter", "sweep", "conveyor_pick", "marker", "marker_cap", "drawer"]
)
def test_native_reset_open_close_and_cached_reload(task):
    env = abc_sim.make_env(
        task,
        render_cameras=False,
        control_decimation=1,
        chunk_dim=1,
        physics_profile="round2_low_friction_v1",
    )
    try:
        for _ in range(2):
            env.reset(randomize=False)
            validate_crank_contact_model(env.model)
            for opening in (1.0, 0.0, 1.0):
                action = env.get_obs()["state"].copy()
                action[[6, 13]] = opening
                for _ in range(100):
                    env.step(action)
                assert np.isfinite(env.data.qpos).all()
                assert np.isfinite(env.data.qvel).all()
                assert not env.data.warning.number.any()
        cached = env.copy_model(env.model)
        env.reload_from_model(cached)
        validate_crank_contact_model(env.model)
    finally:
        env.close()


def test_main_physics_profile_preserves_intended_pad_donor():
    spec = source("yam_drawer_scene.xml")
    baseline = spec.compile()
    apply_physics_profile(baseline, "round2_low_friction_v1")
    candidate = compile_crank_scene(spec)
    apply_physics_profile(candidate, "round2_low_friction_v1")
    for arm, side, body_name in FINGERS:
        down = baseline.body(f"{arm}_{'lf' if side == 'left' else 'rf'}_down").id
        donor = next(
            gid
            for gid in np.flatnonzero(baseline.geom_bodyid == down)
            if baseline.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX
        )
        for gid in range(candidate.ngeom):
            if candidate.geom(gid).name.startswith(f"{body_name}__crank_v3_"):
                for field in (
                    "geom_friction",
                    "geom_solref",
                    "geom_solimp",
                    "geom_priority",
                    "geom_condim",
                    "geom_margin",
                    "geom_gap",
                ):
                    np.testing.assert_array_equal(
                        getattr(candidate, field)[gid], getattr(baseline, field)[donor]
                    )


def test_block_appearance_caches_use_current_contact_geometry():
    from abc_sim.block_appearance import (
        sample_appearance,
        sample_native_wood_appearance,
    )

    env = abc_sim.make_env(
        "blocks", render_cameras=False, physics_profile="round2_low_friction_v1"
    )
    try:
        env.reset(randomize=False)
        randomizer = env._task_randomizer
        for appearance in (
            sample_appearance(31),
            sample_native_wood_appearance(31),
            None,
            sample_appearance(31),
            sample_native_wood_appearance(31),
        ):
            randomizer._restore_visuals(appearance)
            validate_crank_contact_model(env.model)
            assert np.isfinite(env.data.qpos).all()
    finally:
        env.close()

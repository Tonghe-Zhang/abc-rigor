"""Production scene construction and replay for the marker-capping task."""

from __future__ import annotations

import json
from pathlib import Path

import abc_sim
import mujoco
import numpy as np
import pytest
from abc_sim.randomization.core import RandomizationState
from abc_sim.task_eval.base import PhysicsObservedTaskEvaluator
from abc_sim.task_specs import get_task_spec


@pytest.fixture(scope="module")
def env():
    instance = abc_sim.make_env(
        task="rl_cap_marker",
        render_cameras=False,
        physics_profile="round2_low_friction_v1",
    )
    yield instance
    instance.close()


def test_task_dispatch_and_physics_observer_use_real_scene(env):
    env.reset(seed=3)
    assert env.model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
    assert env.model.opt.impratio == 10
    assert get_task_spec("rl_cap_marker").env_task == "marker_cap"
    assert isinstance(env._task_evaluator, PhysicsObservedTaskEvaluator)
    assert env._task_evaluator.evaluation_interval_steps == 1
    assert env.model.joint("marker_joint").id >= 0
    assert env.model.joint("cap_joint").id >= 0
    before = float(env.data.time)
    env.advance_physics(30)
    assert env.data.time > before
    assert not env.evaluate_task().scalar_success()
    assert env.evaluate_task().scalar_reward() == 0
    assert np.isfinite(env.data.qpos).all()
    assert np.isfinite(env.data.qvel).all()


def test_seeded_products_are_visible_and_have_distinct_contact_geometry(env):
    products = set()
    styles, finishes, sides, headings = set(), set(), set(), []
    for seed in range(20):
        env.reset(seed=seed)
        assert env.model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
        assert env.model.opt.impratio == 10
        metadata = env._last_randomization.metadata
        design = metadata["marker_cap_design"]
        for name, height, radius in (
            (
                "cap_profile_mouth",
                0,
                design["nose_radius"] + design["radial_clearance"] + design["chamfer_width"],
            ),
            ("cap_profile_bore", design["chamfer_depth"], design["nose_radius"] + design["radial_clearance"]),
        ):
            site = env.model.site(name)
            np.testing.assert_allclose(site.pos, [0, 0, height], atol=1e-12)
            assert site.size[0] == pytest.approx(radius)
            assert site.rgba[3] == 0
            assert site.group == 5
        products.add(json.dumps(metadata, sort_keys=True))
        styles.add(metadata["marker_cap_design"]["label_style"])
        finishes.add(metadata["marker_cap_design"]["surface_finish"])
        sides.add(metadata["marker_start_side"])
        marker = env.model.body("marker_body").id
        cap = env.model.body("marker_cap").id
        axis = env.data.xmat[marker].reshape(3, 3)[:, 2]
        headings.append(np.arctan2(axis[1], axis[0]))
        for body in (marker, cap):
            body_geoms = env.model.geom_bodyid == body
            colliders = body_geoms & (env.model.geom_contype != 0)
            visuals = body_geoms & (env.model.geom_contype == 0)
            assert colliders.any()
            assert visuals.any()
            assert np.all(env.model.geom_group[visuals] <= 2)
            assert env.model.body_mass[body] > 0
            assert (env.model.body_inertia[body] > 0).all()
        assert not env.evaluate_task().scalar_success()
    assert len(products) == 20
    assert styles == {"plain", "stripe", "checker"}
    assert finishes == {"matte", "satin", "gloss"}
    assert sides == {"negative_y", "positive_y"}
    assert min(headings) < -2 and max(headings) > 2


def test_json_replay_restores_geometry_dynamics_and_object_poses(env):
    env.reset(seed=23)
    saved = json.loads(json.dumps(env._last_randomization.to_dict()))
    arrays = {
        name: getattr(env.model, name).copy()
        for name in (
            "geom_size",
            "geom_pos",
            "geom_rgba",
            "geom_friction",
            "geom_solref",
            "geom_solimp",
            "body_mass",
            "body_inertia",
            "mesh_vert",
            "mat_shininess",
            "mat_specular",
            "mat_texrepeat",
            "tex_data",
        )
    }
    qpos = env.data.qpos.copy()
    env.reset(seed=7)
    env._task_randomizer.apply(env.model, env.data, RandomizationState.from_dict(saved))
    np.testing.assert_allclose(env.data.qpos, qpos, rtol=0, atol=1e-12)
    for name, expected in arrays.items():
        np.testing.assert_array_equal(getattr(env.model, name), expected)
    assert env._last_randomization.to_dict() == saved


def test_old_cylindrical_asset_replay_is_rejected(env):
    env.reset(seed=3)
    saved = json.loads(json.dumps(env._last_randomization.to_dict()))
    assert saved["metadata"]["marker_cap_asset_version"] == 2
    saved["metadata"]["marker_cap_asset_version"] = 1
    with pytest.raises(ValueError, match="requires asset version 2"):
        env._task_randomizer.apply(env.model, env.data, RandomizationState.from_dict(saved))


def test_small_object_inertias_preserve_the_existing_robot(env):
    env.reset(seed=5)
    station_path = Path(abc_sim.__file__).parent / "models/yam_bimanual_empty.xml"
    station = mujoco.MjModel.from_xml_path(str(station_path))
    for body in range(1, station.nbody):
        actual = env.model.body(station.body(body).name).id
        for name in ("body_mass", "body_inertia", "body_ipos", "body_iquat"):
            np.testing.assert_allclose(
                getattr(env.model, name)[actual],
                getattr(station, name)[body],
                rtol=1e-7,
                atol=1e-10,
                err_msg=f"{station.body(body).name}: {name}",
            )
    for name in ("marker_body", "marker_cap"):
        assert env.model.body(name).inertia.max() < 0.001

"""Native randomized starts stay clear and settle within the wall budget."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest
from abc_sim import make_env


@pytest.mark.parametrize("seed", [0, 3, 16])
def test_randomized_spawn_has_positive_clearance_and_bounded_landing(seed):
    env = make_env(
        task="rl_cap_marker",
        render_cameras=False,
        physics_profile="round2_low_friction_v1",
    )
    try:
        _, info = env.reset(seed=seed)
        model, data = env.model, env.data
        design = info["randomization"].metadata["marker_cap_design"]
        bodies = {model.body(name).id for name in ("marker_body", "marker_cap")}
        table = model.geom("table_plane").id
        collision_geoms = {
            body: [
                geom
                for geom in range(model.ngeom)
                if model.geom_bodyid[geom] == body and (model.geom_contype[geom] or model.geom_conaffinity[geom])
            ]
            for body in bodies
        }
        for body, geoms in collision_geoms.items():
            clearance = min(mujoco.mj_geomDistance(model, data, geom, table, 1.0, None) for geom in geoms)
            assert 0.0 < clearance < 0.0003
            assert abs(data.xmat[body].reshape(3, 3)[2, 2]) < 1e-12
        assert not any(
            model.geom_bodyid[contact.geom1] in bodies or model.geom_bodyid[contact.geom2] in bodies
            for contact in data.contact
        )

        warnings_before = data.warning.number.copy()
        peak_table_penetration = 0.0
        assert model.opt.timestep == 0.002
        for _ in range(500):
            env.advance_physics(1)
            assert np.isfinite(data.qpos).all()
            assert np.isfinite(data.qvel).all()
            for contact in data.contact:
                first, second = model.geom_bodyid[[contact.geom1, contact.geom2]]
                if first not in bodies and second not in bodies:
                    continue
                assert table in (contact.geom1, contact.geom2)
                peak_table_penetration = max(peak_table_penetration, -contact.dist)
        assert peak_table_penetration <= design["wall_thickness"] / 4
        np.testing.assert_array_equal(data.warning.number, warnings_before)
        for name in ("marker_joint", "cap_joint"):
            dof = int(model.joint(name).dofadr[0])
            assert np.linalg.norm(data.qvel[dof : dof + 3]) < 0.02
    finally:
        env.close()

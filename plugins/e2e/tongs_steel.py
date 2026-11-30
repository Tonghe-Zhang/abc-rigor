"""Asset-backed checks for all tongs variants and the complete pickup task."""

import json
import time

import abc_sim
import mujoco
import numpy as np
from abc_tongs_tasks import _use_pack
from abc_tongs_tasks.fast import rigidify_heads
from abc_tongs_tasks.steel import finish_steel_tongs

_use_pack("pick")
import tongs_r3c4_variants as TV  # noqa: E402 -- the selected asset pack supplies this module

variants = []
for i in range(48):
    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.1])
    params, _ = TV.add(spec, [0, 0, 0.04], [1, 0, 0, 0], f"tongs_r3c4_{i:02d}")
    rigidify_heads(spec)
    before = spec.compile()
    finish_steel_tongs(spec, params, rigid=True)
    after = spec.compile()
    np.testing.assert_allclose(after.body_mass.sum(), before.body_mass.sum(), rtol=1e-12)
    np.testing.assert_array_equal(after.jnt_stiffness, before.jnt_stiffness)
    np.testing.assert_array_equal(after.dof_damping, before.dof_damping)
    data = mujoco.MjData(after)
    for _ in range(250):
        mujoco.mj_step(after, data)
    assert np.isfinite(data.qpos).all(), i
    assert not data.warning.number.any(), (i, data.warning.number)
    variants.append({"id": i, "family": params["variant"]["family"], "mass": float(after.body_mass.sum())})
print("VARIANTS_OK", len(variants), flush=True)

scenes = []
for seed in (0, 5):
    start = time.monotonic()
    env = abc_sim.make_env("tongs_pick_place", seed=seed, render_cameras=False, task_kwargs={"fast": True, "flex": 1})
    try:
        env.reset(seed=seed)
        model, data, evaluator = env.model, env.data, env.task.evaluator
        for side, owner in (("L", 33), ("R", 34)):
            geoms = [i for i in range(model.ngeom) if model.geom(i).name.startswith(f"tongs_fh{side}_steel_collision")]
            assert len(geoms) in (0, 48)
            assert np.all(evaluator.gown[geoms] == owner)
        action = env.get_state().copy()
        ready = time.monotonic()
        for _ in range(250):
            env.apply_action(action, physics_steps=1)
        assert np.isfinite(data.qpos).all()
        assert not data.warning.number.any(), data.warning.number
        assert not evaluator.grasp_stable
        scenes.append(
            dict(
                seed=seed,
                build_s=ready - start,
                step_ms=(time.monotonic() - ready) * 4,
                reward=env._last_reward,
                warnings=data.warning.number.tolist(),
            )
        )
        print("SCENE_OK", json.dumps(scenes[-1]), flush=True)
    finally:
        env.close()
print("E2E_OK", json.dumps({"variants": variants, "scenes": scenes}), flush=True)

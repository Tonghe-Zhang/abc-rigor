"""Asset-backed cap home, hold, and replay-reset check."""

import abc_sim
import numpy as np
from abc_sim.config import get_i2rt_sim_config

home = np.concatenate([get_i2rt_sim_config().robots[side].init_q for side in ("left", "right")])
for seed in (0, 5):
    env = abc_sim.make_env("open_cap", seed=seed, render_cameras=False)
    try:
        for replay in (False, True):
            env.reset(seed=seed, randomize=not replay)
            np.testing.assert_allclose(env.get_state(), home, atol=0.02)
            np.testing.assert_allclose(env.hold_action(), home)
            np.testing.assert_allclose(env.data.ctrl[env.act_ids], env._ctrl(home))
            env.apply_action(env.hold_action(), physics_steps=100)
            np.testing.assert_allclose(env.get_state(), home, atol=0.02)
            assert not env._info()["task_failed"], env._info()
            command = home.copy()
            command[[6, 13]] = 0
            env.apply_action(command, physics_steps=env._gdelay.n + 2)
        print(f"seed={seed}: home, hold, replay reset passed", flush=True)
    finally:
        env.close()
print("E2E_OK cap ABC home and open gripper reset", flush=True)

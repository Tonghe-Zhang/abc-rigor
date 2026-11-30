"""Asset-backed check: tongs reset to the ABC arm home with open grippers."""

import abc_sim
from abc_tongs_tasks import FINGER_OPEN
from abc_sim.config import get_i2rt_sim_config
import numpy as np

home = np.concatenate([robot.init_q for robot in get_i2rt_sim_config().robots.values()])
arms = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
for seed in (0, 5):
    env = abc_sim.make_env(
        "tongs_pick_place",
        seed=seed,
        render_cameras=False,
        task_kwargs={"fast": True, "flex": 1},
    )
    try:
        env.reset(seed=seed)
        state = env.get_state()
        np.testing.assert_allclose(env.data.ctrl[env._gdelay.ids], home[[6, 13]] * FINGER_OPEN)
        np.testing.assert_allclose(state[[6, 13]], home[[6, 13]], atol=0.02)
        assert np.all(state[[6, 13]] > 0.98)
        np.testing.assert_allclose(state[arms], home[arms], atol=0.02)
        print(f"seed={seed} initial native state={state.tolist()}", flush=True)
        command = state.copy()
        command[[6, 13]] = 0.0
        env.apply_action(command, physics_steps=env._gdelay.n + 2)
        np.testing.assert_allclose(env.data.ctrl[env._gdelay.ids], 0.0, atol=1e-8)
        env.reset(seed=seed, randomize=False)
        np.testing.assert_allclose(env.data.ctrl[env._gdelay.ids], home[[6, 13]] * FINGER_OPEN)
        np.testing.assert_allclose(env.get_state()[[6, 13]], home[[6, 13]], atol=0.02)
        np.testing.assert_allclose(env.get_state()[arms], home[arms], atol=0.02)
    finally:
        env.close()
print("E2E_OK tongs ABC home and open gripper reset", flush=True)

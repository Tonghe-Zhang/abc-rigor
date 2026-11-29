"""e2e: fast mode (task_kwargs fast=True / "heads") builds tongs_pick_place with rigid tongs heads (and rigid bag for True),
no tongs_fh flex, finite reward, no fail over 200 steps; prints build time and ms per env step.  Arg: output dir for stills."""
import sys, time, numpy as np
import abc_sim
from abc_sim.plugins import load_plugins
load_plugins()
out = sys.argv[1]
import imageio.v2 as iio
for fast in (True, "heads"):
  for d, k, s in (("bag",1,0),("tray",2,1),("bowl",3,2),("bag",3,3)):
    if fast == "heads" and d != "bag": continue
    t0 = time.time()
    env = abc_sim.make_env("tongs_pick_place", render_cameras=False, task_kwargs=dict(preset=d, n_targets=k, fast=fast))
    obs, info = env.reset(seed=s); tb = time.time() - t0
    u = env.unwrapped if hasattr(env, "unwrapped") else env
    m = u.physics.model if hasattr(u, "physics") else u.model
    import mujoco; fl = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_FLEX, i) or "" for i in range(m.nflex)]
    assert not any(n.startswith("tongs_fh") for n in fl), fl
    a = np.asarray(u.get_state()); t1 = time.time()
    for _ in range(200): obs, r, term, trunc, info = env.step(a)
    ms = (time.time() - t1) / 200 * 1e3
    assert np.isfinite(r) and info["task_eval"].get("fail_reason") is None, (r, info["task_eval"])
    print("CASE fast=%s" % fast, d, k, s, "| build+reset %.1fs | %.2f ms/step | nv %d nflex %d | rew %.3f" % (tb, ms, m.nv, m.nflex, r), flush=True)
    iio.imwrite(f"{out}/fast_{fast}_{d}_k{k}_s{s}.png", u.render("top", 640, 480))
print("E2E_OK")

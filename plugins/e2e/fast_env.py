"""e2e: tongs_pick_place is fast (rigid tongs heads + rigid bag) by default; ABC_TONGS_FAST=0 or task_kwargs fast=False
gives the calibrated flex heads + flex bag; task_kwargs fast wins over the env."""
import os, numpy as np, mujoco
import abc_sim
from abc_sim.plugins import load_plugins
load_plugins()
CASES = ((None, dict(), False), ("0", dict(), True), ("1", dict(fast=False), True), ("0", dict(fast=True), False),
         ("heads", dict(), False))
for envv, kw, want_head_flex in CASES:
    if envv is None:
        os.environ.pop("ABC_TONGS_FAST", None)
    else:
        os.environ["ABC_TONGS_FAST"] = envv
    env = abc_sim.make_env("tongs_pick_place", render_cameras=False, task_kwargs=dict(preset="bag", n_targets=1, **kw))
    env.reset(seed=0)
    u = env.unwrapped if hasattr(env, "unwrapped") else env
    m = u.physics.model if hasattr(u, "physics") else u.model
    fl = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_FLEX, i) or "" for i in range(m.nflex)]
    hf = any(n.startswith("tongs_fh") for n in fl)
    bag_flex = any(n and not n.startswith("tongs_fh") for n in fl)
    assert hf == want_head_flex, (envv, kw, fl[:4])
    # fast=True also swaps the flex bag for the rigid box; fast="heads" keeps the flex bag
    assert bag_flex == (want_head_flex or envv == "heads"), (envv, kw, fl)
    print("CASE ABC_TONGS_FAST=%s kw=%s -> head flex %s bag flex %s nflex %d nv %d" % (envv, kw, hf, bag_flex, m.nflex, m.nv), flush=True)
print("E2E_OK")

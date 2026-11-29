"""e2e: ABC_TONGS_FAST=1 env fallback turns fast mode on; task_kwargs fast=False still overrides it.  Run with ABC_TONGS_FAST=1."""
import os, sys, numpy as np, mujoco
import abc_sim
from abc_sim.plugins import load_plugins
load_plugins()
# env fallback: ABC_TONGS_FAST=1 -> rigid heads + rigid bag; task_kwargs fast=False overrides it
for kw, want_head_flex in ((dict(), False), (dict(fast=False), True)):
    env = abc_sim.make_env("tongs_pick_place", render_cameras=False, task_kwargs=dict(preset="bag", n_targets=1, **kw))
    env.reset(seed=0)
    u = env.unwrapped if hasattr(env, "unwrapped") else env
    m = u.physics.model if hasattr(u, "physics") else u.model
    fl = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_FLEX, i) or "" for i in range(m.nflex)]
    hf = any(n.startswith("tongs_fh") for n in fl)
    assert hf == want_head_flex, (kw, fl[:4])
    print("CASE env ABC_TONGS_FAST=%s kw=%s -> head flex %s nflex %d nv %d" % (os.environ.get("ABC_TONGS_FAST"), kw, hf, m.nflex, m.nv), flush=True)
print("E2E_OK")

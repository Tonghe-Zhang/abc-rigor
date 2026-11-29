"""e2e: open_cap k in {1,2} named targets through abc_sim.make_env (harness lid placement only, test-side)."""
import collections, mujoco, numpy as np
from abc_sim import make_env
def inner(e):
    while not hasattr(e, "evaluator"): e = getattr(e, "env", None) or getattr(e, "_env")
    return e
env = make_env("open_cap", render_cameras=False)
e = inner(env)
# 1. k distribution + prompts (default task_kwargs)
ks = collections.Counter()
for s in range(12):
    env.reset(seed=s); e = inner(env); ks[len(e.targets)] += 1
    assert len(set(e.targets)) == len(e.targets)
    if s < 12: print(f"seed {s} k={len(e.targets)} targets={[e.cs[t]['body'][4:] for t in e.targets]} :: {e.prompt}", flush=True)
print("k counts over 12 seeds:", dict(ks), flush=True); assert ks[1] >= 3 and ks[2] >= 3
def run(a, secs):
    out = None
    for _ in range(int(secs / e.model.opt.timestep)):
        _, r, term, trunc, info = env.step(a, render_obs=False); out = (r, term, info)
        if term: break
    return out
def beside(c):
    m, d = e.model, e.data; j = m.body_jntadr[c["lid_bid"]]; qa, va = m.jnt_qposadr[j], m.jnt_dofadr[j]
    p = d.xpos[c["bid"]].copy()          # clearest spot 9 cm from the jar (away from every other container + lid)
    others = np.array([d.xpos[b][:2] for o in e.cs if o is not c for b in (o["bid"], o["lid_bid"])])
    cands = [p[:2] + 0.09 * np.array([np.cos(a), np.sin(a)]) for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)]
    q = max(cands, key=lambda x: (np.linalg.norm(others - x, axis=1).min(), -abs(x[0] - p[0])))
    d.qpos[qa:qa+3] = [q[0], q[1], d.qpos[qa+2] - (p[2] - e.evaluator.table_top) + 0.005]
    d.qvel[va:va+6] = 0; mujoco.mj_forward(m, d)
# 2. k = 2: first lid landed -> mean reward (1 + 0)/2, no success; both -> 1.0 success
env2 = make_env("open_cap", render_cameras=False, task_kwargs=dict(k=2)); env = env2
env.reset(seed=3); e = inner(env); a = e.hold_action(); ev = e.evaluator
print("k=2 prompt:", e.prompt, flush=True); assert len(e.targets) == 2
r, term, info = run(a, 0.3); print("settle r", round(r, 3), term)
beside(e.cs[e.targets[0]]); r, term, info = run(a, 1.5); t = info["task_eval"]
print(f"one landed: r={r:.3f} success={info['task_success']} n_landed={t['n_landed']} term={term} fail={t['fail_reason']}", flush=True)
assert not info["task_success"] and not term and t["n_landed"] == 1 and abs(r - 0.5) < 0.06
beside(e.cs[e.targets[1]]); r, term, info = run(a, 1.5); t = info["task_eval"]
print(f"both landed: r={r:.3f} success={info['task_success']} n_landed={t['n_landed']} term={term} fail={t['fail_reason']}", flush=True)
assert info["task_success"] and r == 1.0   # abc default terminate_on_success=False
# 3. k = 2 shaping: target 0 full twist + grab, target 1 nothing -> (0.7 + 0)/2
env.reset(seed=3); e = inner(env); ev = e.evaluator
ev.pinch[0] = ev.hold[0] = True; ev.max_twist[e.targets[0]] = np.deg2rad(e.cs[e.targets[0]]["free_deg"])
r = float(e.evaluate_task().reward[0]); print("k=2 one full twist:", round(r, 3)); assert abs(r - 0.35) < 1e-5
# 4. k = 2: opening a non-target -> -0.5
env.reset(seed=3); e = inner(env); a = e.hold_action(); run(a, 0.3)
o = [i for i in range(len(e.cs)) if i not in e.targets][0]; beside(e.cs[o]); r, term, info = run(a, 1.0)
print(f"wrong container: r={r:.3f} term={term} fail={info['task_eval']['fail_reason']}"); assert r == -0.5 and term
# 5. k = 1 unchanged: one landed -> success 1.0
env = make_env("open_cap", render_cameras=False, task_kwargs=dict(k=1)); env.reset(seed=3); e = inner(env); a = e.hold_action()
run(a, 0.3); beside(e.cs[e.targets[0]]); r, term, info = run(a, 1.5)
print(f"k=1 landed: r={r:.3f} success={info['task_success']} prompt={e.prompt}"); assert info["task_success"] and r == 1.0
# 6. one gripper setup: open_cap and tongs_pick_place (bread) both run abc_hw.GRIP_* + delay
import abc_hw
def grip(e):
    while not hasattr(e, "_gdelay"): e = getattr(e, "env", None) or getattr(e, "_env")
    m = e.model if hasattr(e, "model") else e.task.model; ids = [i for i in range(m.nu) if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i).endswith("gripper")]
    assert ids
    return sorted({(float(m.actuator_gainprm[i, 0]), float(-m.actuator_biasprm[i, 2]), float(m.actuator_forcerange[i, 1])) for i in ids}), e._gdelay.n
want = [(abc_hw.GRIP_KP, abc_hw.GRIP_KV, abc_hw.GRIP_FORCE)]
gc = grip(e)
envt = make_env("tongs_pick_place", render_cameras=False); envt.reset(seed=0); gt = grip(envt)
print("gripper open_cap", gc, "tongs_pick_place", gt); assert gc[0] == want and gt == gc
print("E2E_OK")

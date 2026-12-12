"""abc_sim plugin: open a screw-cap container (paint jar / bottle / tethered-cap bottle) on mujoco 4.

    ABC_SIM_PLUGINS=abc_cap_tasks:register
    ABC_SIM_ASSET_SOURCE=<dir | s3:// prefix holding golden_restore/019cd8ca/portable>   (or
    ABC_SIM_ASSET_SOURCE_CAP_OPEN)

    env = abc_sim.make_env("open_cap", render_cameras=False)
    obs, info = env.reset(seed=3)        # per-seed scene: jars swapped / bottles added from the 70-variant catalogue
    obs, r, term, trunc, info = env.step(a14)     # ONE physics step (2 ms); a14 = 6 left joints, left grip, 6 right,
    right grip

Actions / state are in dataset units (the recorded YAM episode, replay.npz): q + joint_offset, gripper 1 = open
(x 0.0475 m finger travel).  Reward (native; grasping is <= 0.1, the rest is for actually opening the container):

    0.05  target lid pinched (both pads of one gripper on it)                                   latched
    0.05  target container held by the OTHER gripper                                            latched
    0.50  opening: signed unscrewing shapes progress; verified cap removal completes it
    0.10  lid removed: its opening rim clears the neck, with no container contact for 0.1 s     latched
    0.20  opened bottle released upright, still and table-supported for 0.2 s                    latched
    0.10  detached lid released safely and still for 0.2 s (table support; tethered caps excepted)

Earned milestones persist. Wrong-container opening, lid drops and tipped bottles are diagnostic incidents,
without penalties or termination. Success requires all milestones for every requested target.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import lzma
import os
import shutil
import sys
import tempfile
import threading
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any

import abc_hw
import mujoco
import numpy as np
from abc_sim.asset_source import AssetPack, _file_lock, cache_root
from abc_sim.physics import apply_physics_profile, resolve_physics_profile
from abc_sim.plugins import ExternalTask, register_task
from abc_sim.randomization.core import RandomizationSamplingError
from abc_sim.task_eval.base import TaskEvalResult
from abc_sim.task_specs import SimTaskSpec

logger = logging.getLogger(__name__)

PACK = AssetPack(name="cap_open", archive="golden_restore/019cd8ca/portable")
TASK = "open_cap"
DT_FREE = 0.1  # s without lid-container contact
LIFT_FREE = 0.005  # m lid off its seat (container frame)
DT_LAND = 0.2  # s the unmounted lid must rest (table, released, still) for success
V_LAND = 0.05  # m/s lid speed counted as "still"
OMEGA_LAND = 0.25  # rad/s released lids and bottles must also stop rotating
BOTTLE_UPRIGHT_Z = 0.97
W_PINCH, W_HOLD, W_TWIST, W_UNMOUNT, W_BOTTLE, W_LAND = 0.05, 0.05, 0.50, 0.10, 0.20, 0.10
DEFAULT_FREE_DEG = 228.0
TWIST_DEADBAND_DEG = 2.0
ORIG_JARS = (
    "magenta_paint_jar_a",
    "magenta_paint_jar_b",
    "orange_paint_jar",
    "red_paint_jar",
    "teal_paint_jar",
    "yellow_paint_jar",
)
ORIG_COLOUR = {
    "magenta_paint_jar_a": "magenta",
    "magenta_paint_jar_b": "magenta",
    "orange_paint_jar": "orange",
    "red_paint_jar": "red",
    "teal_paint_jar": "teal",
    "yellow_paint_jar": "yellow",
}

PROMPTS = (
    "Open {obj}",
    "Unscrew the {lid} of {obj}",
    "Take the {lid} off {obj}",
    "Twist off the {lid} of {obj}",
    "Remove the {lid} from {obj}",
    "Unscrew {obj} and lift the {lid} off",
    "Open {obj} by unscrewing its {lid}",
    "Hold {obj} and twist its {lid} off",
)
# k = 2 named targets (either order counts); {la}/{lb} are each container's own lid word
PROMPTS2 = (
    "Open {a} and {b}",
    "Unscrew the {la} of {a} and the {lb} of {b}",
    "Take the {la} off {a} and the {lb} off {b}",
    "Remove the {la} from {a} and the {lb} from {b}",
    "Open both {a} and {b}",
    "Twist off the {la} of {a} and the {lb} of {b}",
    "Open {a} and {b} by unscrewing them",
    "Unscrew {a} and {b} and lift their tops off",
)
K_CHOICES = (1, 2)  # number of named targets, drawn uniformly per seed


# ======================================================================================================== pack + build
_LOCK = threading.Lock()


def _work_port() -> str:
    """A pod-local port: symlinks to the pack + an unpacked scene.mjb (the pack itself is never written)."""
    root = str(PACK.path())
    w = os.path.join(str(cache_root().parent), "cap_work", hashlib.sha1(root.encode()).hexdigest()[:12], "port")
    os.makedirs(os.path.dirname(w), exist_ok=True)
    with _LOCK, _file_lock(Path(w).with_suffix(".lock")):
        if not os.path.exists(os.path.join(w, "scene.mjb")):
            os.makedirs(w, exist_ok=True)
            for f in os.listdir(root):
                if f in ("scene.mjb", "scene.mjb.xz") or f.startswith("."):
                    continue
                d = os.path.join(w, f)
                if not os.path.lexists(d):
                    os.symlink(os.path.join(root, f), d)
            src = os.path.join(root, "scene.mjb")
            tmp = os.path.join(w, f"scene.mjb.{os.getpid()}.tmp")
            if os.path.exists(src):
                shutil.copyfile(src, tmp)
            else:
                with lzma.open(src + ".xz") as fi, open(tmp, "wb") as fo:
                    shutil.copyfileobj(fi, fo, 1 << 24)
            os.replace(tmp, os.path.join(w, "scene.mjb"))
    return w


def _jarvar(port: str):
    v = os.path.join(port, "variants")
    if v not in sys.path:
        sys.path.insert(0, v)
    old, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # never drop __pycache__ into the pack
    try:
        import jarvar
    finally:
        sys.dont_write_bytecode = old
    return jarvar


_CACHE: OrderedDict = OrderedDict()
_BUILD_LOCK = threading.Lock()
CACHE_N = int(os.environ.get("ABC_CAP_SCENE_CACHE", "4"))
# The portable rebuild omits the source arena size. Reserve explicit contact workspace before camera composition
# or reset evaluates constraints; preserve source models that already request more.
CAP_ARENA_BYTES = 128 << 20


def sample_layout(seed: int, catalog: dict, audit: dict, opts: dict) -> tuple[list, list]:
    rng = np.random.default_rng([int(seed), 4417])
    ok = [k for k in catalog if audit.get(k, {}).get("pass", True)]
    jars = [k for k in ok if catalog[k]["family"] == "paint_jar" and float(catalog[k].get("sr", 9)) <= 1.7]
    p_swap = float(opts.get("p_swap", 0.5))
    swaps = [(j, str(rng.choice(jars))) for j in ORIG_JARS if rng.random() < p_swap]
    nadd = int(rng.integers(0, int(opts.get("max_adds", 3)) + 1))
    adds = [(str(rng.choice(ok)), None) for _ in range(nadd)]
    return swaps, adds


def build(seed: int, opts: dict | None = None, variant=None, physics_profile=None) -> dict:
    """Scene for ``seed``: dict(model, qpos0, ctrl0, R, log, port).  Built in a temp dir that is removed afterwards.

    The portable retains its native linear fingers. Station / camera presets are composed before jarvar adds objects;
    the actual linear hardware determines arm gains, including with the ``abc_crank`` camera preset."""
    opts = dict(opts or {})
    physics_profile = resolve_physics_profile(physics_profile)
    vkey = None if variant is None else json.dumps(variant.metadata(), sort_keys=True)
    pkey = None if physics_profile is None else json.dumps(physics_profile.to_dict(), sort_keys=True)
    key = (int(seed), json.dumps(opts, sort_keys=True), vkey, pkey)
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]
    port = _work_port()
    JV = _jarvar(port)
    cat = json.load(open(os.path.join(port, "variants", "catalog.json")))
    audit = {a["name"]: a for a in json.load(open(os.path.join(port, "variants", "audit.json")))}
    swaps, adds = sample_layout(seed, cat, audit, opts)
    tmp = tempfile.mkdtemp(prefix=f"cap_s{seed}_", dir=os.path.dirname(port))
    rebuild = JV.rebuild

    specs = []

    def std_rebuild(m0, *a, **k):
        sp = rebuild(m0, *a, **k)
        sp.memory = max(CAP_ARENA_BYTES, int(m0.narena))
        sp = abc_hw.compose(sp, variant, physical_gripper="linear")
        specs.append(sp)  # the final scene's spec (jarvar adds objects to it, then compiles)
        return sp

    _BUILD_LOCK.acquire()
    JV.rebuild = std_rebuild
    try:
        while True:
            try:
                m, log = JV.build_scene(
                    tmp,
                    swaps=swaps,
                    adds=adds,
                    seed=int(seed),
                    port=port,
                    catalog=cat,
                    stickers=bool(opts.get("stickers", True)),
                    strap_slack=(0.0, 60.0),
                )
                break
            except RuntimeError as e:
                if "no free table spot" not in str(e) or not adds:
                    raise
                adds = adds[:-1]
        apply_physics_profile(m, physics_profile)
        R = dict(np.load(os.path.join(tmp, "replay.npz")))
    finally:
        JV.rebuild = rebuild
        _BUILD_LOCK.release()
        shutil.rmtree(tmp, ignore_errors=True)
    out = dict(
        model=m,
        R=R,
        log=log,
        audit=audit,
        catalog=cat,
        swaps=swaps,
        adds=adds,
        spec=specs[-1] if specs else None,
        physics_profile=physics_profile,
    )
    _CACHE[key] = out
    while len(_CACHE) > max(1, CACHE_N):
        _CACHE.popitem(last=False)
    return out


def _hide_legacy_wrist_visuals(model) -> None:
    """Hide retained wrist shells when the calibrated gripper supplies its housing."""
    for side in ("left", "right"):
        replacement = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_gripper")
        if replacement < 0:
            continue
        wrist = model.body(f"{side}_link_6").id
        start = int(model.body_geomadr[wrist])
        for geom in range(start, start + int(model.body_geomnum[wrist])):
            if (
                model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH
                and model.geom_group[geom] == 2
                and not (model.geom_contype[geom] or model.geom_conaffinity[geom])
            ):
                model.geom_group[geom] = 4


# ======================================================================================================== fixture
FIXTURE = "obj_file_holder"  # the portable's file holder (bookshelf); its support group = holder + the books in it
P_FIXTURE = 0.3  # probability the fixture group is in a seed's scene


def _fixture_group(m: mujoco.MjModel, d: mujoco.MjData, root: str):
    """The fixture and what it holds: free root bodies (not the robot) whose centre of mass lies inside the xy
    footprint (mesh-vertex hull) of ``root`` and above its base.  Objects merely touching / leaning on it are not
    members (they stay scene objects).  No member names are assumed."""
    from abc_sim import layout

    rid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, root)
    if rid < 0:
        return None
    pts = layout._body_points(m, d, layout._subtree(m, rid))
    H = layout._hull(pts[:, :2])
    z0 = float(pts[:, 2].min())
    robot = layout._robot_bodies(m, layout.DEFAULT_ARMS)
    roots = [rid] + [
        b
        for b in range(1, m.nbody)
        if b != rid
        and b not in robot
        and layout._is_free_root(m, b)
        and d.xipos[b][2] > z0
        and layout._point_poly_dist(d.xipos[b][:2], H) < 0
    ]
    bodies = [b for r in roots for b in layout._subtree(m, r)]
    pts = layout._body_points(m, d, bodies)
    hull = layout._hull(pts[:, :2])
    geoms = {g for b in bodies for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b])}
    return layout._Group(roots, bodies, geoms, pts, hull, hull.mean(0), [m.body(r).name for r in roots])


def without_fixture(sc: dict, root: str = FIXTURE) -> dict:
    """The scene with the fixture group deleted from the model (recompiled; qpos0 / keyframes without its joints).
    Cached on the scene dict."""
    ck = "_without_" + root
    if ck in sc:
        return sc[ck]
    m, R = sc["model"], sc["R"]
    d = mujoco.MjData(m)
    d.qpos[:] = R["qpos0"]
    mujoco.mj_forward(m, d)
    g = _fixture_group(m, d, root)
    if g is None:
        raise KeyError(f"open_cap: fixture {root!r} not in the scene")
    drop = np.zeros(m.nq, bool)
    for r in g.roots:
        a = m.jnt_qposadr[m.body_jntadr[r]]
        drop[a : a + 7] = True
    dropv = np.zeros(m.nv, bool)
    for r in g.roots:
        a = m.jnt_dofadr[m.body_jntadr[r]]
        dropv[a : a + 6] = True
    if sc.get("spec") is None:
        raise RuntimeError("open_cap: scene spec not kept; cannot remove the fixture")
    spec = sc["spec"].copy()
    gone = set()
    for b in g.bodies:
        gone.add(m.body(b).name)
    ggeo = {m.geom(i).name for i in g.geoms if m.geom(i).name}
    for el in list(spec.pairs):
        if el.geomname1 in ggeo or el.geomname2 in ggeo:
            spec.delete(el)
    for el in list(spec.excludes):
        if el.bodyname1 in gone or el.bodyname2 in gone:
            spec.delete(el)
    for n in g.names:
        spec.delete(spec.body(n))
    for k in spec.keys:
        if len(k.qpos) == m.nq:
            k.qpos = np.asarray(k.qpos)[~drop]
        if len(k.qvel) == m.nv:
            k.qvel = np.asarray(k.qvel)[~dropv]
    m2 = spec.compile()
    apply_physics_profile(m2, sc["physics_profile"])
    if m2.nq != int((~drop).sum()) or m2.nu != m.nu:
        raise RuntimeError(
            f"open_cap: fixture removal changed more than the group ({m.nq}->{m2.nq}, nu {m.nu}->{m2.nu})"
        )
    R2 = dict(R)
    R2["qpos0"] = np.asarray(R["qpos0"])[~drop]
    act = np.asarray(R["actuator_ids"], int)
    if [m.actuator(int(i)).name for i in act] != [m2.actuator(int(i)).name for i in act]:
        raise RuntimeError("open_cap: actuator order changed by the fixture removal")
    out = dict(sc, model=m2, R=R2, fixture=None, removed=list(g.names))
    sc[ck] = out
    return out


def place_fixture(
    m, d, rng, root: str = FIXTURE, edge: float = 0.03, gap: float = 0.03, tries: int = 200
) -> dict | None:
    """Fixture group at the BACK (+x) table edge, fully on the table, upright as built, at a uniformly random y
    that keeps ``gap`` from every robot point (arms at their reset pose).  The other free objects are re-placed by
    ``layout.scatter`` right after, so they are not obstacles here; but a group the new footprint would land on
    (within ``gap``) is first moved into the footprint the fixture vacated, so scatter still sees it as its own
    group instead of merging it into the fixture's kept support group.  None if no spot is clear of the arms or a
    covered group has no room in the vacated footprint."""
    from abc_sim import layout

    g = _fixture_group(m, d, root)
    if g is None:
        return None
    tc, ts, _ = layout.table_box(m, d)
    tlo, thi = tc - ts + edge, tc + ts - edge
    lo, hi = g.hull.min(0), g.hull.max(0)
    ylo, yhi = tlo[1] - lo[1], thi[1] - hi[1]  # shifts that keep the footprint inside the table
    if yhi < ylo:
        raise RuntimeError(f"open_cap: fixture {g.names} wider than the table")
    robot = layout._robot_bodies(m, layout.DEFAULT_ARMS)
    rp = layout._body_points(m, d, sorted(robot))[:, :2]
    others = layout._groups(m, d, robot, exclude=tuple(g.names))  # grouped before anything moves
    dx = thi[0] - hi[0]
    q0 = d.qpos.copy()

    def vacate(H):
        """Moves (group, centre) putting every group H lands on into the vacated footprint, or None."""
        covered = [o for o in others if layout._poly_dist(H, o.hull) < gap]
        placed, moves = [H] + [o.hull for o in others if o not in covered], []
        for o in sorted(covered, key=lambda o: -float(np.ptp(o.hull, 0).prod())):
            olo, ohi = g.hull.min(0) - o.hull.min(0) + o.centre, g.hull.max(0) - o.hull.max(0) + o.centre
            if np.any(ohi < olo):
                return None
            for _ in range(50):
                c = rng.uniform(olo, ohi)
                oh = o.hull - o.centre + c
                if all(layout._poly_dist(oh, p) >= gap for p in placed):
                    break
            else:
                return None
            placed.append(oh)
            moves.append((o, c))
        return moves

    n_arm = n_vac = 0
    for _ in range(int(tries)):  # random y; a y whose covered groups do not fit is redrawn
        sh = np.array([dx, rng.uniform(ylo, yhi)])
        if min(layout._point_poly_dist(p, g.hull + sh) for p in rp) <= gap:
            n_arm += 1
            continue
        moves = vacate(g.hull + sh)
        if moves is not None:
            break
        n_vac += 1
    else:
        logger.warning(
            "open_cap fixture: no y in %d tries (%d hit the arms, %d no room to vacate)", tries, n_arm, n_vac
        )
        return None
    for o, c in moves:
        layout._move(m, d, o, q0, c, 0.0)
    layout._move(m, d, g, q0, g.centre + sh, 0.0)
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    return dict(names=g.names, centre=[round(float(v), 4) for v in g.centre + sh], vacated=[o.names for o, _ in moves])


# ======================================================================================================== containers
def containers(scene: dict) -> list[dict]:
    """Every screw-cap container in the scene: dict(body, lid, family, colour, cap, variant, free_deg, lid_word)."""
    m, log, cat, audit = scene["model"], scene["log"], scene["catalog"], scene["audit"]
    out = []
    for j in ORIG_JARS:
        sw = log["swaps"].get(j)
        var = sw["variant"] if sw else None
        col = (cat[var].get("color") if var else ORIG_COLOUR[j]) or "paint"
        out.append(dict(body=f"obj_{j}", lid=f"obj_{j}__lid", family="paint_jar", colour=col, cap=None, variant=var))
    for b, a in log["adds"].items():
        c = cat[a["variant"]]
        out.append(
            dict(
                body=b,
                lid=f"{b}__lid",
                family=c["family"],
                colour=c.get("color"),
                cap=c.get("cap"),
                variant=a["variant"],
            )
        )
    for c in out:
        c["free_deg"] = float(audit.get(c["variant"] or "", {}).get("free_angle_deg") or DEFAULT_FREE_DEG)
        c["lid_word"] = "lid" if c["family"] == "paint_jar" else "cap"
        c["bid"], c["lid_bid"] = m.body(c["body"]).id, m.body(c["lid"]).id
        # rigid group of the container (tethered: + ring) -- contacts with these keep the lid "on"
        c["group"] = {c["bid"]} | {m.body(n).id for n in (f"{c['body']}__tring",) if _has_body(m, n)}
    return out


def _has_body(m, name: str) -> bool:
    try:
        m.body(name)
        return True
    except KeyError:
        return False


COLOUR_WORDS = {
    "sky": "light blue",
    "natural": "translucent",
    "mint": "mint green",
    "lime": "lime green",
    "cool_white": "white",
    "warm_white": "off-white",
}


def _w(s: str | None) -> str:
    return COLOUR_WORDS.get(s or "", (s or "").replace("_", " "))


def noun(c: dict) -> str:
    if c["family"] == "paint_jar":
        return f"{_w(c['colour'])} paint jar"
    if not c.get("cap"):
        return f"{_w(c['colour'])} bottle with the {'tethered ' if c['family'] == 'tethered' else ''}cap"
    return f"{_w(c['colour'])} bottle with the {_w(c['cap'])} cap"


def phrase(items: list[dict], k: int) -> str:
    """Unambiguous phrase for items[k] (dict noun, y).  Robot frame: +y = the robot's left."""
    t = items[k]
    same = [i for i, it in enumerate(items) if it["noun"] == t["noun"]]
    if len(same) == 1:
        return f"the {t['noun']}"
    ys = sorted(((items[i]["y"], i) for i in same), reverse=True)
    pos = [i for _, i in ys].index(k)
    if len(same) == 2:
        return f"the {t['noun']} on the {'left' if pos == 0 else 'right'}"
    word = "leftmost" if pos == 0 else "rightmost" if pos == len(same) - 1 else None
    return f"the {word} {t['noun']}" if word else f"the {t['noun']} in the middle"


# ======================================================================================================== evaluator
class CapEvaluator:
    """Track signed unscrewing within the thread envelope and retained milestones."""

    def __init__(self, m: mujoco.MjModel, cs: list[dict], targets, table_z: float):
        targets = [int(t) for t in np.atleast_1d(targets)]
        if not targets or len(set(targets)) != len(targets):
            raise ValueError(f"open_cap: targets must be distinct, got {targets}")
        if any(not np.isfinite(c["free_deg"]) or c["free_deg"] <= TWIST_DEADBAND_DEG for c in cs):
            raise ValueError("open_cap: audited free angles must exceed the twist deadband")
        self.cs, self.targets, self.table_z = cs, targets, float(table_z)
        self.target = targets[0]                 # back-compat (k = 1 callers)
        names = [m.body(b).name for b in range(m.nbody)]
        self.robot = np.array([n.startswith(("left_", "right_", "pad_left", "pad_right")) for n in names])
        self.pads = {arm: {m.body(f"pad_{arm}_tip_left").id, m.body(f"pad_{arm}_tip_right").id}
                     for arm in ("left", "right")}
        self.thread_geoms = (
            (m.geom_type == mujoco.mjtGeom.mjGEOM_BOX) & (m.geom_priority == 2)
            & ((m.geom_contype != 0) | (m.geom_conaffinity != 0))
        )
        self.thread_bounds = []
        self.removal_geometry = []
        for c in cs:
            jar = self._thread_bounds(m, c["bid"])
            lid = self._thread_bounds(m, c["lid_bid"])
            lo, hi = lid.min(axis=0), lid.max(axis=0)
            self.thread_bounds.append((float(jar[:, 2].min()), float(jar[:, 2].max()),
                                       (lo + hi) / 2, (hi - lo) / 2))
            self.removal_geometry.append(self._removal_geometry(m, c))
        # colliding table surface: the play_table body's box (station scenes) plus static world geoms that collide and
        # are not the floor plane (the photo mesh bg_table does not collide; world geoms share body id 0, so contacts
        # are matched by geom id)
        tb = {0} | ({m.body("play_table").id} if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "play_table") >= 0
                    else set())
        self.table_geoms = {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in tb and (m.geom_contype[g] or
                            m.geom_conaffinity[g]) and int(m.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_PLANE)}
        if not self.table_geoms:
            raise RuntimeError("open_cap: no colliding table geom in the scene")
        self.reset_counters()

    @staticmethod
    def _thread_bounds(m, body):
        """Bound the portable asset's priority-2 ridge/lug boxes in body coordinates."""
        corners = np.array([
            [x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)
        ], dtype=float)
        points = []
        for geom in range(int(m.body_geomadr[body]), int(m.body_geomadr[body] + m.body_geomnum[body])):
            if (m.geom_type[geom] != mujoco.mjtGeom.mjGEOM_BOX or m.geom_priority[geom] != 2
                    or not (m.geom_contype[geom] or m.geom_conaffinity[geom])):
                continue
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, m.geom_quat[geom])
            points.append((corners * m.geom_size[geom]) @ rotation.reshape(3, 3).T + m.geom_pos[geom])
        if not points:
            raise ValueError(f"open_cap: missing collision thread boxes on {m.body(body).name}")
        points = np.vstack(points)
        lo, hi = points.min(axis=0), points.max(axis=0)
        return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                         for z in (lo[2], hi[2])])

    def _threads_overlap(self, d, i, p):
        """Require axial overlap of the two thread envelopes in the container frame."""
        c = self.cs[i]
        jar_lo, jar_hi, center, half = self.thread_bounds[i]
        relative_z = d.xmat[c["bid"]].reshape(3, 3)[:, 2] @ d.xmat[c["lid_bid"]].reshape(3, 3)
        lid_z = float(relative_z @ center + p[2])
        extent = float(np.abs(relative_z) @ half)
        return min(jar_hi, lid_z + extent) > max(jar_lo, lid_z - extent)

    @staticmethod
    def _removal_geometry(m, container):
        """Cache the neck collision envelope and the cap's open skirt rim."""
        corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        neck, skirt = [], []
        for part, body in (("neck", container["bid"]), ("skirt", container["lid_bid"])):
            for geom in range(int(m.body_geomadr[body]), int(m.body_geomadr[body] + m.body_geomnum[body])):
                if not (m.geom_contype[geom] or m.geom_conaffinity[geom]):
                    continue
                if part == "neck":
                    if m.geom_priority[geom] != 2:
                        continue
                elif "_skirt" not in m.geom(geom).name:
                    continue
                if m.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX:
                    points = corners * m.geom_size[geom]
                elif part == "neck" and m.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
                    mesh = m.geom_dataid[geom]
                    start, count = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
                    points = m.mesh_vert[start:start + count]
                else:
                    raise ValueError(f"open_cap: unsupported {part} collision geometry {m.geom(geom).name}")
                rotation = np.empty(9)
                mujoco.mju_quat2Mat(rotation, m.geom_quat[geom])
                transformed = points @ rotation.reshape(3, 3).T + m.geom_pos[geom]
                (neck if part == "neck" else skirt).append(transformed)
        if not neck or not skirt:
            raise ValueError(f"open_cap: missing neck/skirt removal geometry for {container['body']}")
        points = np.vstack(neck)
        lo, hi = points.min(axis=0), points.max(axis=0)
        rim_z = float(np.vstack(skirt)[:, 2].min())
        return (lo + hi) / 2, (hi - lo) / 2, rim_z

    def _neck_clearance(self, d, i, p):
        """Signed distance from the neck envelope to the cap's open rim plane."""
        c = self.cs[i]
        center, half, rim_z = self.removal_geometry[i]
        lid_axis = d.xmat[c["bid"]].reshape(3, 3).T @ d.xmat[c["lid_bid"]].reshape(3, 3)[:, 2]
        neck_top = float(lid_axis @ (center - p) + np.abs(lid_axis) @ half)
        return rim_z - neck_top

    def reset_counters(self):
        n = len(self.cs)
        self.twist = np.zeros(n)
        self.max_twist = np.zeros(n)
        self.prev = np.zeros(n)
        self.engaged = np.zeros(n, bool)
        self.nclear = np.zeros(n, int)
        self.gap_start_twist = np.zeros(n)
        self.gap_resumes = np.zeros(n, int)
        self.gap_discards = [dict(free=0, tilt=0, lateral=0, thread_envelope=0, timeout=0) for _ in self.cs]
        self.last_gap_discard = [None] * n
        self.was_threaded = np.zeros(n, bool)
        self.neck_clearance = np.zeros(n)
        self.removal_witness = np.zeros(n, bool)
        self.nfree = np.zeros(n, int)
        self.free = np.zeros(n, bool)
        self.seat = [None] * n
        self.z0 = np.zeros(n)
        k = len(self.targets)
        self.touch = np.zeros(k, bool)
        self.pinch = np.zeros(k, bool)
        self.hold = np.zeros(k, bool)
        self.held_once = np.zeros(k, bool)
        self.nland_t = np.zeros(k, int)
        self.landed_t = np.zeros(k, bool)
        self.nbottle_t = np.zeros(k, int)
        self.bottle_released_t = np.zeros(k, bool)
        self.failures: list[dict] = []
        self.ever_success = False
        self.dt = None

    # k = 1 views (older callers / e2e scripts poke these)
    @property
    def landed(self) -> bool:
        return bool(self.landed_t.all())

    @property
    def pinch_lid(self) -> bool:
        return bool(self.pinch[0])

    @pinch_lid.setter
    def pinch_lid(self, v):
        self.pinch[0] = bool(v)

    @property
    def hold_jar(self) -> bool:
        return bool(self.hold[0])

    @hold_jar.setter
    def hold_jar(self, v):
        self.hold[0] = bool(v)

    @property
    def touch_lid(self) -> bool:
        return bool(self.touch[0])

    def _rel(self, d, c):
        Rj = d.xmat[c["bid"]].reshape(3, 3)
        Rl = d.xmat[c["lid_bid"]].reshape(3, 3)
        Rr = Rj.T @ Rl
        p = Rj.T @ (d.xpos[c["lid_bid"]] - d.xpos[c["bid"]])
        return float(np.arctan2(Rr[1, 0], Rr[0, 0])), p, float(Rr[2, 2])

    def after_reset(self, m, d):
        self.reset_counters()
        from abc_sim import layout
        self.table_top = float(layout.table_box(m, d)[2])
        self.dt = float(m.opt.timestep)
        for i, c in enumerate(self.cs):
            th, p, _ = self._rel(d, c)
            self.prev[i], self.seat[i], self.z0[i] = th, p, float(d.xpos[c["bid"]][2])

    def after_physics_step(self, m, d):
        nc = d.ncon
        b1 = m.geom_bodyid[d.contact.geom1[:nc]]
        b2 = m.geom_bodyid[d.contact.geom2[:nc]]
        pairs = set(zip(b1.tolist(), b2.tolist())) | set(zip(b2.tolist(), b1.tolist()))
        thread_contact = self.thread_geoms[d.contact.geom1[:nc]] & self.thread_geoms[d.contact.geom2[:nc]]
        thread_pairs = set(zip(b1[thread_contact].tolist(), b2[thread_contact].tolist()))
        for i, c in enumerate(self.cs):
            th, p, cz = self._rel(d, c)
            dth = (th - self.prev[i] + np.pi) % (2 * np.pi) - np.pi
            self.prev[i] = th
            touching = any((c["lid_bid"], g) in pairs for g in c["group"])
            contacting = ((c["lid_bid"], c["bid"]) in thread_pairs
                          or (c["bid"], c["lid_bid"]) in thread_pairs)
            previous_gap = self.nclear[i]
            self.nclear[i] = 0 if contacting else self.nclear[i] + 1
            if self.free[i]:
                reason = "free"
            elif not cz > 0.85:
                reason = "tilt"
            elif not float(np.linalg.norm((p - self.seat[i])[:2])) < LIFT_FREE:
                reason = "lateral"
            elif not self._threads_overlap(d, i, p):
                reason = "thread_envelope"
            elif not contacting and self.nclear[i] * self.dt >= DT_FREE:
                reason = "timeout"
            else:
                reason = None
            engaged = reason is None and (contacting or self.engaged[i])
            self.was_threaded[i] |= engaged and contacting
            if self.engaged[i] and not contacting and previous_gap == 0:
                self.gap_start_twist[i] = self.twist[i]
            if engaged and self.engaged[i]:
                self.twist[i] += dth
                # Gap rotation remains pending until ridge/lug contact resumes.
                if contacting:
                    self.max_twist[i] = max(self.max_twist[i], self.twist[i])
                    self.gap_resumes[i] += int(previous_gap > 0)
            else:
                # Envelope exit or a sustained contact gap ends this session.
                # New contact establishes the next signed-angle baseline.
                if self.engaged[i] and (previous_gap > 0 or not contacting):
                    self.gap_discards[i][reason] += 1
                    self.last_gap_discard[i] = reason
                self.twist[i] = 0.0
            self.engaged[i] = engaged
            self.neck_clearance[i] = self._neck_clearance(d, i, p)
            if not self.free[i]:
                if touching:
                    self.removal_witness[i] = False
                elif self.was_threaded[i] and cz > 0 and self.neck_clearance[i] > 0:
                    # Retain the aperture crossing while an already removed lid rotates.
                    self.removal_witness[i] = True
            self.nfree[i] = 0 if (touching or not self.removal_witness[i]) else self.nfree[i] + 1
            if self.nfree[i] * self.dt >= DT_FREE and not self.free[i]:
                self.free[i] = True
                if i not in self.targets:
                    self._fail(f"opened_wrong_container:{c['body'][4:]}", robot=True)
        g1, g2 = d.contact.geom1[:nc], d.contact.geom2[:nc]
        for j, t in enumerate(self.targets):
            tgt = self.cs[t]
            lid_hits = {b for (a, b) in pairs if a == tgt["lid_bid"]}
            jar_hits = {b for (a, b) in pairs if a == tgt["bid"]}
            if any(self.robot[b] for b in lid_hits):
                self.touch[j] = True
            pinch = [arm for arm, pd in self.pads.items() if pd <= lid_hits]
            hold = [arm for arm, pd in self.pads.items() if pd <= jar_hits]
            self.pinch[j] |= bool(pinch)
            self.hold[j] |= bool(pinch) and bool(set(hold) - set(pinch))
            self.held_once[j] |= bool(hold)
            if self.free[t] and not self.landed_t[j]:
                lid = tgt["lid_bid"]
                v = np.zeros(6)
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, lid, v, 0)
                still = float(np.linalg.norm(v[3:])) < V_LAND and float(np.linalg.norm(v[:3])) < OMEGA_LAND
                released = self.touch[j] and not any(self.robot[b] for b in lid_hits)
                off_jar = not any(g in lid_hits for g in tgt["group"])
                on_table = tgt["family"] == "tethered" or any(
                    (b1[q] == lid and g2[q] in self.table_geoms) or (b2[q] == lid and g1[q] in self.table_geoms)
                    for q in range(nc))
                self.nland_t[j] = self.nland_t[j] + 1 if (still and released and off_jar and on_table) else 0
                if self.nland_t[j] * self.dt >= DT_LAND:
                    self.landed_t[j] = True
                elif (tgt["family"] != "tethered" and self.table_top is not None
                      and d.xipos[lid][2] < self.table_top - 0.05):
                    self._fail("lid_off_table")
            Rj = d.xmat[tgt["bid"]].reshape(3, 3)
            if self.free[t] and self.held_once[j] and not self.bottle_released_t[j]:
                v = np.zeros(6)
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, tgt["bid"], v, 0)
                still = float(np.linalg.norm(v[3:])) < V_LAND and float(np.linalg.norm(v[:3])) < OMEGA_LAND
                released = not any(self.robot[b] for a, b in pairs if a in tgt["group"])
                upright = Rj[2, 2] >= BOTTLE_UPRIGHT_Z
                supported = self._bottle_supported(m, d, tgt, b1, b2, g1, g2)
                self.nbottle_t[j] = self.nbottle_t[j] + 1 if still and released and upright and supported else 0
                if self.nbottle_t[j] * self.dt >= DT_LAND:
                    self.bottle_released_t[j] = True
            if not self.free[t] and (Rj[2, 2] < 0.5 or d.xpos[tgt["bid"]][2] < self.table_z - 0.05):
                self._fail("target_knocked_over")
        self.ever_success |= all(
            self.pinch[j] and self.hold[j] and self.opening_progress_of(j) >= 1.0
            and self.free[t] and self.landed_t[j] and self.bottle_released_t[j]
            for j, t in enumerate(self.targets))

    def _bottle_supported(self, m, d, container, b1, b2, g1, g2):
        load = 0.0
        force = np.zeros(6)
        for q in range(d.ncon):
            sign = (-1 if b1[q] in container["group"] and g2[q] in self.table_geoms else
                    1 if b2[q] in container["group"] and g1[q] in self.table_geoms else 0)
            if not sign:
                continue
            contact = d.contact[q]
            normal_up = sign * contact.frame[2]
            if normal_up >= 0.9 and abs(contact.pos[2] - self.table_top) <= 0.01:
                mujoco.mj_contactForce(m, d, q, force)
                load += force[0] * normal_up
        weight = float(sum(m.body_mass[b] for b in container["group"]) * -m.opt.gravity[2])
        if weight <= 0:
            raise ValueError("open_cap bottle release requires positive weight under downward gravity")
        return load >= 0.8 * weight

    def _fail(self, why: str, robot: bool = False):
        if not any(f["why"] == why for f in self.failures):
            self.failures.append(dict(why=why, robot=robot))

    @property
    def terminated(self) -> bool:
        return bool(self.ever_success)

    @property
    def robot_failed(self) -> bool:
        return False

    def progress_of(self, j: int) -> float:
        t = self.targets[j]
        tw = self.max_twist[t] - np.deg2rad(TWIST_DEADBAND_DEG)      # contact jitter is not progress
        return float(np.clip(tw / np.deg2rad(self.cs[t]["free_deg"] - TWIST_DEADBAND_DEG), 0.0, 1.0))

    def progress(self) -> float:
        return float(np.mean([self.progress_of(j) for j in range(len(self.targets))]))

    def opening_progress_of(self, j: int) -> float:
        return 1.0 if self.free[self.targets[j]] else self.progress_of(j)

    def target_components(self, j: int) -> dict[str, float]:
        return dict(pinch=float(W_PINCH * self.pinch[j]), hold=float(W_HOLD * self.hold[j]),
                    twist=float(W_TWIST * self.opening_progress_of(j)),
                    detach=float(W_UNMOUNT * bool(self.free[self.targets[j]])),
                    bottle_release=float(W_BOTTLE * self.bottle_released_t[j]),
                    lid_release=float(W_LAND * self.landed_t[j]))

    def target_score(self, j: int) -> float:
        return sum(self.target_components(j).values())

    def evaluate(self) -> TaskEvalResult:
        r = float(np.mean([self.target_score(j) for j in range(len(self.targets))]))
        components = [self.target_components(j) for j in range(len(self.targets))]
        per = [dict(target=self.cs[t]["body"][4:], target_variant=self.cs[t]["variant"],
                    twist_deg=float(np.rad2deg(self.twist[t])), max_twist_deg=float(np.rad2deg(self.max_twist[t])),
                    free_angle_deg=self.cs[t]["free_deg"], progress=self.progress_of(j), touched_lid=bool(self.touch[j]),
                    twist_progress=self.progress_of(j), opening_progress=self.opening_progress_of(j),
                    removal_neck_clearance_m=float(self.neck_clearance[t]),
                    removal_prior_thread_contact=bool(self.was_threaded[t]),
                    removal_aperture_witness=bool(self.removal_witness[t]),
                    pinched_lid=bool(self.pinch[j]), held_container=bool(self.hold[j]), lid_free=bool(self.free[t]),
                    lid_landed=bool(self.landed_t[j]), bottle_released=bool(self.bottle_released_t[j]),
                    twist_gap_resumes=int(self.gap_resumes[t]), twist_gap_discards=dict(self.gap_discards[t]),
                    twist_last_gap_discard=self.last_gap_discard[t],
                    twist_pending_gap_deg=float(np.rad2deg(self.twist[t] - self.gap_start_twist[t]))
                    if self.engaged[t] and self.nclear[t] else 0.0,
                    cap_engaged=bool(self.engaged[t]), score=self.target_score(j))
               for j, t in enumerate(self.targets)]
        met = dict(per[0])     # k = 1: identical keys to the single-target task
        met.update(k=len(self.targets), targets=[p["target"] for p in per], per_target=per,
                   target="+".join(p["target"] for p in per), progress=self.progress(),
                   twist_progress=self.progress(),
                   opening_progress=float(np.mean([self.opening_progress_of(j) for j in range(len(self.targets))])),
                   n_landed=int(self.landed_t.sum()), lid_landed=self.landed, lid_unmounted=bool(per[0]["lid_free"]),
                   n_bottle_released=int(self.bottle_released_t.sum()),
                   bottle_released=bool(self.bottle_released_t.all()),
                   opened=[c["body"][4:] for c, f in zip(self.cs, self.free) if f],
                   failures=[], incidents=[f["why"] for f in self.failures], robot_touch_failure=False,
                   reward_components={key: float(np.mean([row[key] for row in components])) for key in components[0]})
        if len(per) > 1:
            met.update(max_twist_deg=max(p["max_twist_deg"] for p in per),
                       lid_free=all(p["lid_free"] for p in per), lid_unmounted=all(p["lid_free"] for p in per))
        return TaskEvalResult(reward=np.asarray([r], np.float32), success=np.asarray([self.ever_success]),
                              metrics=met)


# A complete capture is the atomically published capture/ directory. Limits include NPZ headers and JSON bytes.
_PHYSICS_SNAPSHOT_MAX_BYTES = 1 << 20
_PHYSICS_SNAPSHOT_JSON_BYTES = 256 << 10
_PHYSICS_SNAPSHOT_WARNINGS = (
    mujoco.mjtWarning.mjWARN_INERTIA,
    mujoco.mjtWarning.mjWARN_BADQPOS,
    mujoco.mjtWarning.mjWARN_BADQVEL,
    mujoco.mjtWarning.mjWARN_BADQACC,
    mujoco.mjtWarning.mjWARN_BADCTRL,
)
_PHYSICS_SNAPSHOT_TRIGGERS = (1, 2, 3)


def _snapshot_json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"unsupported snapshot metadata type: {type(value).__name__}")


def _snapshot_time(value):
    value = float(value)
    return value if np.isfinite(value) else repr(value)


class _PhysicsFailureSnapshot:
    """Keep one native pre-step state; publish at most one failure capture per environment lifetime."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.instance_id = uuid.uuid4().hex
        self.reset_index = 0
        self.attempted = False
        self.state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self.warnings_before = np.empty((len(_PHYSICS_SNAPSHOT_WARNINGS), 2), dtype=np.int64)

    def reset(self, env):
        self.reset_index += 1
        if self.attempted:
            return
        try:
            size = mujoco.mj_stateSize(env.model, self.state_spec)
            count = size + env.model.nu + 2 * len(env.act_ids)
            if count * np.dtype(np.float64).itemsize > _PHYSICS_SNAPSHOT_MAX_BYTES - _PHYSICS_SNAPSHOT_JSON_BYTES:
                raise ValueError("native state exceeds the physics snapshot allocation limit")
            self.state = np.empty(size, dtype=np.float64)
            self.ctrl = np.empty(env.model.nu, dtype=np.float64)
            self.action = np.empty(len(env.act_ids), dtype=np.float64)
            self.command = np.empty(len(env.act_ids), dtype=np.float64)
        except Exception:
            self.attempted = True
            logger.exception(
                "open_cap physics snapshot initialization failed: instance=%s reset=%s seed=%s",
                self.instance_id,
                self.reset_index,
                env.seed,
            )

    def before_step(self, env, action, command):
        try:
            mujoco.mj_getState(env.model, env.data, self.state, self.state_spec)
            np.copyto(self.ctrl, env.data.ctrl)
            np.copyto(self.action, np.asarray(action, dtype=float).reshape(-1))
            np.copyto(self.command, command)
            self.pre_time = float(env.data.time)
            self.pre_step = env.cur_step
            for index, kind in enumerate(_PHYSICS_SNAPSHOT_WARNINGS):
                warning = env.data.warning[kind]
                self.warnings_before[index] = warning.number, warning.lastinfo
        except Exception:
            self.attempted = True
            logger.exception(
                "open_cap physics snapshot pre-step capture failed: instance=%s reset=%s seed=%s",
                self.instance_id,
                self.reset_index,
                env.seed,
            )

    def after_step(self, env):
        if self.attempted:
            return
        try:
            fresh = [
                index
                for index in _PHYSICS_SNAPSHOT_TRIGGERS
                if env.data.warning[_PHYSICS_SNAPSHOT_WARNINGS[index]].number > self.warnings_before[index, 0]
            ]
            if not fresh:
                return
            # Latch before serialization or I/O, including failed writes. Resets never rearm this instance.
            self.attempted = True
            destination = self._write(env, fresh)
            logger.error(
                "open_cap physics snapshot saved: path=%s instance=%s reset=%s seed=%s native_step=%s",
                destination,
                self.instance_id,
                self.reset_index,
                env.seed,
                self.pre_step,
            )
        except Exception:
            self.attempted = True
            logger.exception(
                "open_cap physics snapshot write failed: directory=%s instance=%s reset=%s seed=%s",
                self.directory,
                self.instance_id,
                self.reset_index,
                env.seed,
            )

    def _metadata(self, env, fresh):
        m, d = env.model, env.data
        option_fields = (
            "timestep",
            "impratio",
            "tolerance",
            "ls_tolerance",
            "noslip_tolerance",
            "ccd_tolerance",
            "sleep_tolerance",
            "gravity",
            "wind",
            "magnetic",
            "density",
            "viscosity",
            "o_margin",
            "o_solref",
            "o_solimp",
            "o_friction",
            "integrator",
            "cone",
            "jacobian",
            "solver",
            "iterations",
            "ls_iterations",
            "noslip_iterations",
            "ccd_iterations",
            "disableflags",
            "enableflags",
            "disableactuator",
            "sdf_initpoints",
            "sdf_iterations",
        )
        warnings = {}
        for index, kind in enumerate(_PHYSICS_SNAPSHOT_WARNINGS):
            warning = d.warning[kind]
            warnings[kind.name] = dict(
                before=self.warnings_before[index].tolist(), after=[int(warning.number), int(warning.lastinfo)]
            )
        return dict(
            format_version=1,
            reset_identity=dict(
                instance=self.instance_id, process_id=os.getpid(), reset_index=self.reset_index, seed=env.seed
            ),
            replay=dict(
                boundary="after_gripper_delay_before_mj_step",
                instruction="Restore integration_state with mj_setState, then call mj_step once directly.",
                requires="Matching reconstructed MjModel, MuJoCo version, native plugins and callbacks.",
                limitation="Metadata does not prove historical model identity. Post-warning state may be auto-reset.",
                excludes="Earlier action history, evaluator state and continuation beyond this native tick.",
                state_spec_name="mjSTATE_INTEGRATION",
                state_spec=int(self.state_spec),
                state_size=len(self.state),
            ),
            mujoco=dict(python_version=mujoco.__version__, native_version=mujoco.mj_versionString()),
            model_dimensions={
                name: int(getattr(m, name))
                for name in (
                    "nq",
                    "nv",
                    "na",
                    "nu",
                    "njnt",
                    "nbody",
                    "ngeom",
                    "neq",
                    "ntendon",
                    "nmocap",
                    "nuserdata",
                    "npluginstate",
                )
            },
            model_options={name: np.asarray(getattr(m.opt, name)).tolist() for name in option_fields},
            native_step=self.pre_step,
            pre_time=_snapshot_time(self.pre_time),
            post_time=_snapshot_time(d.time),
            episode_start_time=_snapshot_time(env.t0),
            fresh_warnings=[_PHYSICS_SNAPSHOT_WARNINGS[index].name for index in fresh],
            warnings=warnings,
            joints=[
                dict(
                    id=index,
                    name=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, index),
                    type=int(m.jnt_type[index]),
                    body_id=int(m.jnt_bodyid[index]),
                    body=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.jnt_bodyid[index])),
                    qpos_address=int(m.jnt_qposadr[index]),
                    dof_address=int(m.jnt_dofadr[index]),
                )
                for index in range(m.njnt)
            ],
            scene=dict(
                task=TASK,
                asset_pack=dict(name=PACK.name, archive=PACK.archive),
                seed=env.seed,
                task_kwargs=env.opts,
                swaps=env.scene["swaps"],
                adds=[a for a, _ in env.scene["adds"]],
                layout=env.layout_info,
                fixture=env.fixture_info,
                fixture_present=env.fixture_present,
                targets=env.targets,
                prompt=env.prompt,
            ),
            calibration=dict(
                hardware=env.hardware_metadata(),
                variant=None if env.variant is None else env.variant.metadata(),
                physics_profile=env.physics_profile_metadata(),
                joint_offset=env.joint_offset,
                grip_scale=env.grip_scale,
                grip_indices=env.grip_idx,
                actuator_ids=env.act_ids,
                actuator_bias=env.act_bias,
                gripper_delay_steps=env._gdelay.n,
            ),
            artifact_limit_bytes=_PHYSICS_SNAPSHOT_MAX_BYTES,
        )

    def _write(self, env, fresh):
        # Serialize and enforce both limits before creating files. No contacts, images, MjData or model dump.
        arrays = io.BytesIO()
        np.savez(
            arrays,
            integration_state=self.state,
            ctrl=self.ctrl,
            input_action=self.action,
            actuator_command=self.command,
            dof_joint_id=env.model.dof_jntid,
            actuator_trnid=env.model.actuator_trnid,
        )
        array_bytes = arrays.getvalue()
        if len(array_bytes) > _PHYSICS_SNAPSHOT_MAX_BYTES - _PHYSICS_SNAPSHOT_JSON_BYTES:
            raise ValueError("physics snapshot NPZ exceeds its byte limit")
        metadata = io.BytesIO()
        encoder = json.JSONEncoder(default=_snapshot_json_value, allow_nan=False, sort_keys=True, indent=2)
        for chunk in encoder.iterencode(self._metadata(env, fresh)):
            encoded = chunk.encode("utf-8")
            if metadata.tell() + len(encoded) > _PHYSICS_SNAPSHOT_JSON_BYTES:
                raise ValueError("physics snapshot JSON exceeds its byte limit")
            metadata.write(encoded)
        json_bytes = metadata.getvalue()
        self.directory.mkdir(parents=True, exist_ok=True)
        # mkdtemp exclusively reserves a new parent; capture cannot overwrite an older artifact.
        parent = Path(tempfile.mkdtemp(prefix="cap-physics-", dir=self.directory))
        pending = parent / ".pending"
        pending.mkdir()
        with (pending / "state.npz").open("xb") as stream:
            stream.write(array_bytes)
        with (pending / "metadata.json").open("xb") as stream:
            stream.write(json_bytes)
        destination = parent / "capture"
        pending.rename(destination)
        return destination


# ======================================================================================================== env
class CapAbcEnv:
    """abc_sim env surface (abc_sim.plugins.SimEnvSurface) for open_cap.  step() = ONE physics step."""

    # This portable retains its physical linear fingers for every station / camera preset.
    physical_gripper = "linear"
    _physics_failure_snapshot: _PhysicsFailureSnapshot | None = None
    # policy key -> model camera: the standard abc_sim station cameras (or a one-model YAM variant's), see abc_hw
    POLICY_CAMERAS = dict(abc_hw.POLICY_CAMERAS)
    CAMERAS = tuple(POLICY_CAMERAS.values())

    @property
    def task_runtime(self):
        return None

    def __init__(
        self,
        spec: SimTaskSpec | None = None,
        *,
        seed: int = 0,
        prompt: str | None = None,
        max_seconds: float = 60.0,
        reward_mode: str = "native",
        terminate_on_success: bool = True,
        terminate_on_failure: bool = True,
        task_kwargs: dict | None = None,
        physics_profile=None,
        physics_failure_snapshot_dir: str | Path | None = None,
        **_ignored: Any,
    ):
        self.spec, self.fixed_prompt = spec, prompt
        self.max_seconds, self.reward_mode = float(max_seconds), reward_mode
        if not np.isfinite(self.max_seconds) or self.max_seconds <= 0:
            raise ValueError("max_seconds must be finite and positive")
        self.term_success, self.term_failure = bool(terminate_on_success), bool(terminate_on_failure)
        self.opts = dict(task_kwargs or {})
        self.prompt: str | None = None
        self.cur_step, self.seed, self.scene = 0, None, None
        self.model = self.data = None
        # one-model hardware randomization: variant_cfg / environment_factory=partial(..., variant_cfg=) /
        # hardware_variant
        self._hw_kwargs = abc_hw.hw_kwargs(_ignored)
        self.opts = abc_hw.linear_gripper_options(self._hw_kwargs, self.opts)
        self.variant = None
        self.physics_profile = resolve_physics_profile(physics_profile)
        self._physics_failure_snapshot = (
            None if physics_failure_snapshot_dir is None else _PhysicsFailureSnapshot(physics_failure_snapshot_dir)
        )
        self._build(int(seed))

    def physics_profile_metadata(self) -> dict | None:
        """Return the physics profile applied before this scene's native simulation."""
        return None if self.physics_profile is None else self.physics_profile.to_dict()

    def hardware_metadata(self) -> dict:
        """Return the physical linear gripper independently of the camera preset."""
        from abc_sim.plugins import robot_hardware_metadata

        return robot_hardware_metadata(self.model, self.physical_gripper)

    def _build(self, seed: int) -> None:
        self.variant = abc_hw.resolve_variant(self._hw_kwargs, self.opts, seed)
        sc = build(
            seed,
            {k: v for k, v in self.opts.items() if k in ("p_swap", "max_adds", "stickers")},
            self.variant,
            self.physics_profile,
        )
        fx = self.opts.get("fixture", FIXTURE)
        p_fx = float(self.opts.get("p_fixture", P_FIXTURE))
        self.fixture_present = bool(fx) and np.random.default_rng([seed, 5521]).random() < p_fx
        if fx and not self.fixture_present:
            sc = without_fixture(sc, fx)
        if self.scene is not sc:
            self.scene, self.model = sc, sc["model"]
            self.data = mujoco.MjData(self.model)
            R = sc["R"]
            self.joint_offset = np.asarray(R["joint_offset"], float)
            self.grip_idx = np.asarray(R["grip_idx"], int)
            self.grip_scale = float(R["grip_scale"])
            self.act_ids = np.asarray(R["actuator_ids"], int)
            self.act_bias = np.asarray(R["act_bias"], float)
            self.qadr = self.model.jnt_qposadr[self.model.actuator_trnid[self.act_ids, 0]]
            self.cs = containers(sc)
            missing = [
                c
                for c in self.POLICY_CAMERAS.values()
                if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, c) < 0
            ]
            if missing:
                raise RuntimeError(f"policy cameras {missing} missing from the compiled scene")
        m, d, R = self.model, self.data, sc["R"]
        _hide_legacy_wrist_visuals(m)
        # The portable's linear fingers use the fleet-identified servo and transport delay.
        gids = self.act_ids[self.grip_idx]
        if "grip_servo" in self.opts:
            raise ValueError(
                "open_cap: task_kwargs grip_servo was removed; linear fingers use abc_hw.GRIP_* "
                "(grip_kp / grip_kv / grip_force / grip_delay_s still override it)"
            )
        abc_hw.set_gripper_servo(
            m,
            float(self.opts.get("grip_kp", abc_hw.GRIP_KP)),
            float(self.opts.get("grip_kv", abc_hw.GRIP_KV)),
            float(self.opts.get("grip_force", abc_hw.GRIP_FORCE)),
            act_ids=gids,
        )
        self._gdelay = abc_hw.GripperDelay(
            gids, float(self.opts.get("grip_delay_s", abc_hw.GRIP_DELAY_S)), float(m.opt.timestep)
        )
        mujoco.mj_resetData(m, d)
        d.qpos[:] = R["qpos0"]
        d.qvel[:] = 0
        d.ctrl[:] = np.asarray(R["ctrl"][0], float)
        self._reset_robot_home()
        self._validate_reset_state(seed, "home initialization")
        mujoco.mj_forward(m, d)
        self._validate_reset_state(seed, "home forward")
        self.layout_info = None
        self.fixture_info = None
        if self.opts.get("layout", "scatter") not in (None, False, "package", "none"):
            from abc_sim import layout  # reach-gated absolute + relative layout randomization (shared rule)

            if self.fixture_present:  # back edge, random y; then an obstacle the other groups scatter around
                self.fixture_info = place_fixture(m, d, np.random.default_rng([seed, 5522]), fx)
                if self.fixture_info is None:
                    raise RandomizationSamplingError(
                        f"open_cap seed {seed}: no back-edge spot for fixture {fx!r} clear of the arms"
                    )
                self._validate_reset_state(seed, "fixture placement")
            self.layout_info = layout.scatter(
                m, d, np.random.default_rng([seed, 7741]), keep=(fx,) if self.fixture_present else ()
            )
            self._validate_reset_state(seed, "scatter")
            if "reason" in self.layout_info:
                raise RandomizationSamplingError(
                    f"open_cap seed {seed}: reset scatter retained an unvalidated layout after "
                    f"{self.layout_info['attempts']} attempts (moved={self.layout_info['moved']}, "
                    f"reason={self.layout_info['reason']!r}, sim_time={float(d.time)!r})"
                )
        # targets: task_kwargs targets=[i, j] / target=i (k = 1) / k=1|2; else k uniform over K_CHOICES (own stream, so
        # the k = 1 target + prompt draws are unchanged from the single-target task)
        rng = np.random.default_rng([seed, 9311])
        n = len(self.cs)
        if "targets" in self.opts:
            targets = [int(t) for t in self.opts["targets"]]
        elif "target" in self.opts:
            targets = [int(self.opts["target"])]
        else:
            kc = tuple(self.opts.get("k_choices", K_CHOICES))
            k = int(self.opts["k"]) if "k" in self.opts else int(np.random.default_rng([seed, 9312]).choice(kc))
            targets = [int(rng.integers(n))]
            while len(targets) < min(k, n):
                targets.append(int(rng.choice([i for i in range(n) if i not in targets])))
        tz = float(np.min([d.xpos[c["bid"]][2] for c in self.cs]))
        self.evaluator = CapEvaluator(m, self.cs, targets, tz)
        self.evaluator.after_reset(m, d)
        self.targets = targets
        self.seed, self.cur_step, self.t0 = seed, 0, float(d.time)
        items = [dict(noun=noun(c), y=float(d.xpos[c["bid"]][1])) for c in self.cs]
        self.target_phrases = [phrase(items, t) for t in targets]
        self.target_phrase = " and ".join(self.target_phrases)
        if len(targets) == 1:
            self.prompt = self.fixed_prompt or str(rng.choice(PROMPTS)).format(
                obj=self.target_phrases[0], lid=self.cs[targets[0]]["lid_word"]
            )
        else:
            a, b = self.target_phrases[:2]
            self.prompt = self.fixed_prompt or str(rng.choice(PROMPTS2)).format(
                a=a, b=b, la=self.cs[targets[0]]["lid_word"], lb=self.cs[targets[1]]["lid_word"]
            )
        if self._physics_failure_snapshot is not None:
            self._physics_failure_snapshot.reset(self)

    def _validate_reset_state(self, seed: int, phase: str) -> None:
        """Reject numerical failures before admitting a reset to the evaluator."""
        m, d = self.model, self.data
        context = f"open_cap seed {seed}: reset {phase} at sim_time={float(d.time)!r}"
        for kind in (
            mujoco.mjtWarning.mjWARN_INERTIA,
            mujoco.mjtWarning.mjWARN_BADQPOS,
            mujoco.mjtWarning.mjWARN_BADQVEL,
            mujoco.mjtWarning.mjWARN_BADQACC,
            mujoco.mjtWarning.mjWARN_BADCTRL,
        ):
            warning = d.warning[kind]
            if warning.number:
                raise RandomizationSamplingError(
                    f"{context}: MuJoCo {kind.name} (count={warning.number}, lastinfo={warning.lastinfo})"
                )
        state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mujoco.mj_stateSize(m, state_spec))
        mujoco.mj_getState(m, d, state, state_spec)
        for name, values in (("integration state", state), ("qacc", d.qacc), ("act_dot", d.act_dot)):
            invalid = np.flatnonzero(~np.isfinite(values))
            if invalid.size:
                index = int(invalid[0])
                raise RandomizationSamplingError(f"{context}: nonfinite {name}[{index}]={values[index]!r}")

    # ---------------------------------------------------------------------------------------------- env surface
    def _reset_robot_home(self) -> None:
        from abc_sim.config import get_i2rt_sim_config

        robots = get_i2rt_sim_config().robots
        home = np.concatenate([robots[side].init_q for side in ("left", "right")])
        target = home + self.joint_offset
        target[self.grip_idx] *= self.grip_scale
        target += self.act_bias
        lo, hi = self.model.actuator_ctrlrange[self.act_ids].T
        limited = self.model.actuator_ctrllimited[self.act_ids].astype(bool)
        if not np.isfinite(target).all() or np.any(limited & ((target < lo) | (target > hi))):
            raise ValueError("ABC home pose must lie within the cap actuator limits")
        self.data.qpos[self.qadr] = target
        joints = self.model.actuator_trnid[self.act_ids, 0]
        self.data.qvel[self.model.jnt_dofadr[joints]] = 0
        self.data.ctrl[self.act_ids] = target
        self._gdelay.reset()
        self._home_action = home

    def reset(self, seed: int | None = None, options: dict | None = None, randomize: bool = True):
        seed = abc_hw.next_seed(self, seed, randomize)
        self._build(seed)
        return self._obs(), self._info()

    def _ctrl(self, action) -> np.ndarray:
        a = np.asarray(action, float).reshape(-1)
        if a.shape[0] != len(self.act_ids):
            raise ValueError(f"action must have {len(self.act_ids)} entries")
        q = a + self.joint_offset
        q[self.grip_idx] *= self.grip_scale
        lo, hi = self.model.actuator_ctrlrange[self.act_ids].T
        lim = self.model.actuator_ctrllimited[self.act_ids].astype(bool)
        c = q + self.act_bias
        return np.where(lim, np.clip(c, lo, hi), c)

    def apply_action(self, action, physics_steps: int = 1) -> None:
        m, d, ev = self.model, self.data, self.evaluator
        c = self._ctrl(action)
        gi = self.grip_idx
        arm = np.ones(len(c), bool)
        arm[gi] = False
        d.ctrl[self.act_ids[arm]] = c[arm]
        for _ in range(int(physics_steps)):
            self._gdelay.step(d, c[gi])  # gripper command reaches the servo GRIP_DELAY_S late (real transport delay)
            snapshot = self._physics_failure_snapshot
            if snapshot is None or snapshot.attempted:
                mujoco.mj_step(m, d)
            else:
                snapshot.before_step(self, action, c)
                try:
                    mujoco.mj_step(m, d)
                finally:
                    snapshot.after_step(self)
            ev.after_physics_step(m, d)
            self.cur_step += 1
            if self._done() or float(d.time - self.t0) >= self.max_seconds:
                break

    def _done(self) -> bool:
        ev = self.evaluator
        return bool(ev.ever_success and self.term_success)

    def step(self, action, render_obs: bool = True):
        self.apply_action(action, 1)
        info = self._info()
        terminated = self._done()
        truncated = (not terminated) and bool(info["time_limit_reached"])
        return self._obs(), float(info["task_reward"]), terminated, truncated, info

    def _map_reward(self, r: float) -> float:
        return r

    def evaluate_task(self) -> TaskEvalResult:
        r = self.evaluator.evaluate()
        return TaskEvalResult(
            reward=np.asarray([self._map_reward(float(r.reward[0]))], np.float32),
            success=r.success,
            metrics=dict(r.metrics, task_terminated=self._done()),
        )

    def _info(self) -> dict:
        res = self.evaluator.evaluate()
        met = dict(res.metrics)
        r = self._map_reward(float(res.reward[0]))
        t = float(self.data.time - self.t0)
        failed = False
        met.update(
            ever_failed=failed,
            fail_reason=None,
            task_terminated=self._done(),
            reward=r,
            prompt=self.prompt,
            scene=dict(
                seed=self.seed,
                swaps=self.scene["swaps"],
                adds=[a for a, _ in self.scene["adds"]],
                fixture=self.fixture_info if self.fixture_present else None,
            ),
        )
        return dict(
            task_reward=r,
            task_success=bool(res.success[0]),
            task_failed=failed,
            task_eval=met,
            episode_step=self.cur_step,
            sim_time=t,
            time_limit_reached=t >= self.max_seconds,
            physical_gripper=self.physical_gripper,
            station_camera_variant=None if self.variant is None else self.variant.name,
            robot_touch_failure=bool(met["robot_touch_failure"]),
        )

    def _obs(self) -> dict:
        return dict(
            prompt=self.prompt,
            state=self.get_state(),
            qpos=self.data.qpos[self.qadr].copy(),
            time=float(self.data.time - self.t0),
        )

    def get_state(self) -> np.ndarray:
        q = self.data.qpos[self.qadr].astype(np.float64) - self.act_bias - self.joint_offset
        q[self.grip_idx] = (
            self.data.qpos[self.qadr][self.grip_idx] - self.act_bias[self.grip_idx]
        ) / self.grip_scale - self.joint_offset[self.grip_idx]
        return q

    def hold_action(self) -> np.ndarray:
        """Dataset-unit action holding the standard ABC home pose."""
        return self._home_action.copy()

    def forget_arm_state(self) -> None:
        pass

    def render(self, cam: str = "top", w: int = 640, h: int = 480, renderer=None):
        r = renderer or mujoco.Renderer(self.model, h, w)
        r.update_scene(self.data, camera=self.POLICY_CAMERAS.get(cam, cam))
        img = r.render()
        if renderer is None:
            r.close()
        return img

    def close(self) -> None:
        self.data = None


# ======================================================================================================== registration
def _make(
    *,
    task=None,
    prompt=None,
    seed=0,
    max_episode_steps=None,
    terminate_on_success=True,
    terminate_on_failure=True,
    reward_mode="native",
    task_kwargs=None,
    max_seconds=None,
    physics_profile=None,
    physics_failure_snapshot_dir=None,
    **_ignored,
):
    if max_seconds is None:  # max_episode_steps counts physics steps (2 ms) when given
        max_seconds = 60.0 if not max_episode_steps else float(max_episode_steps) * 0.002
    return CapAbcEnv(
        task if isinstance(task, SimTaskSpec) else None,
        seed=int(seed or 0),
        prompt=prompt,
        max_seconds=max_seconds,
        reward_mode=reward_mode,
        terminate_on_success=terminate_on_success,
        terminate_on_failure=terminate_on_failure,
        task_kwargs=task_kwargs,
        physics_profile=physics_profile,
        physics_failure_snapshot_dir=physics_failure_snapshot_dir,
        **abc_hw.hw_kwargs(_ignored),
    )


def register(replace: bool = True) -> None:
    spec = SimTaskSpec(
        name=TASK,
        env_task=TASK,
        prompt="Unscrew and remove the cap of the named container",
        aliases=("open the bottle cap", "open cap", "unscrew the cap"),
        max_chunks=120,
        description="open a screw-cap paint jar / bottle / tethered-cap bottle (mujoco 4, per-seed "
        "scene from 70 audited variants; the env prompt names the target)",
    )
    register_task(
        ExternalTask(
            env_task=TASK,
            specs=(spec,),
            env_factory=_make,
            assets=(PACK,),
            description=spec.description,
            provides_task_evaluation=True,
        ),
        replace=replace,
    )


__all__ = ["PACK", "TASK", "CapAbcEnv", "CapEvaluator", "build", "containers", "noun", "phrase", "register"]

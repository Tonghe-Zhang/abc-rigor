"""tongs_pick_place: grab the tongs, pick up 1-3 named objects and put them into one receptacle (user design
2026-11-29).

Per seed (own streams, independent of the pack's scene streams):
  destination   the real2sim flex paper bag (p 0.5), else an empty tray (p 0.25: the tray mesh, 6 colours, x0.85-1.0)
                or a scanned bowl (p 0.25: 12 scans, x1.6-1.9) -- the place pack's receptacle builders.
  k targets     1, 2 or 3 (uniform), each a rigid pick-catalogue object of a new class.
                Deformable library breads and catalogue bread objects are excluded.
  distractors   2-4 real catalogue objects, all of classes not used by any target (the prompt never needs "which one").
  tong pose     always robot-right; tips always point away from the robot.
Evaluator (TongPPEval) = the pack's bread -> bag tongs evaluator with the catalogue targets / distractors registered
as extra
"bread" keys (50+i): success = every target released inside the receptacle, resting, supported, carried with the tongs;
A functional single-gripper tong acquisition earns 0.2 permanently. Each target's first genuine
tongs lift earns 0.4/N permanently; its current valid placement earns 0.4/N.
Wrong picks, drops and direct hand contact are recoverable incidents with no penalty or task termination.
Pack modules are imported lazily (after the plugin's _use_pack("pick")).
"""

from __future__ import annotations

import os
import re
from copy import deepcopy

import mujoco
import numpy as np

from abc_tongs_tasks.acquisition import FunctionalTongAcquisition

P_DEST = {"bag": 0.5, "tray": 0.25, "bowl": 0.25}
N_TARGETS = (1, 2, 3)
N_DISTRACTORS = (2, 4)
P_BREAD = {"bag": 0.0, "tray": 0.0, "bowl": 0.0}
STREAMS = dict(dest=131, objects=132, poses=133, recep=134)
PALETTE = dict(
    lavender=(0.55, 0.545, 0.625),
    black=(0.08, 0.08, 0.09),
    white=(0.88, 0.88, 0.86),
    beige=(0.76, 0.69, 0.57),
    grey=(0.45, 0.47, 0.50),
    dark_green=(0.18, 0.30, 0.24),
)
BOWL_SCALE, TRAY2_SCALE = (1.6, 1.9), (0.85, 1.0)
BOWL_NAMES = [
    "blue",
    "blue_2",
    "white",
    "white_2",
    "white_3",
    "white_4",
    "white_5",
    "white_6",
    "white_7",
    "white_8",
    "white_9",
    "yellow",
]
CLAYOUT = dict(
    tray=dict(x=(0.33, 0.95), y=(-0.45, 0.45), yaw=(-np.pi / 2, np.pi / 2), reach=0.60),
    bowl=dict(x=(0.36, 0.85), y=(-0.47, 0.47), yaw=(-np.pi, np.pi), reach=0.56),
)
OBJ_REGION = dict(x=(0.33, 1.11), y=(-0.51, 0.51), reach=0.56, base_clear=0.13, gap=0.03, tries=400, restarts=40)
GOAL_Z_EXTRA = 0.06  # interior box height above the rim (things may stick out of a bowl / tray)
SCENE_LAYOUT_ATTEMPTS = 16


class _PlacementError(RuntimeError):
    """The sampled layout cannot accommodate every required object."""


def obj_class(name: str) -> str:
    """look-class of a pick-catalogue object (distinct classes => unambiguous nouns)"""
    s = name.split("__")[-1].lower()
    for key, cls in (
        ("paint_jar", "paint_jar"),
        ("mango", "mango"),
        ("bunch", "banana"),
        ("glass_jar", "glass_jar"),
        ("bit_", "bit"),
        ("toy_car", "toy_car"),
        ("toy_vehicle", "toy_car"),
        ("croissant", "bread"),
        ("bun", "bread"),
        ("block", "block"),
        ("cube", "block"),
        ("pink_", "block"),
        ("wood_end", "block"),
    ):
        if key in s:
            return cls
    return s


def _join(xs: list[str]) -> str:
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


# ------------------------------------------------------------------------------------------------------ prompts
GET = ("Grab", "Fetch", "Pick up", "Use", "Leverage", "Grip", "Go get", "Take hold of", "Get", "Take", "Grasp")
USE = ("pick up", "grip", "grab", "move", "lift", "transfer", "carry", "put")
TEMPLATES = (
    "{G} the tongs and use them to {U} {O} {P} {D}",
    "{G} the tongs, then {U} {O} {P} {D} with them",
    "{G} the tongs to {U} {O} {P} {D}",
    "Using the tongs, {U} {O} {P} {D}",
    "With the tongs, {U} {O} {P} {D}",
    "{U_} {O} {P} {D} using the tongs",
    "{U_} {O} {P} {D} with the tongs",
    "{O_} should go {P} {D}: {g} the tongs and {U} {it}",
    "Please {g} the tongs and {U} {O} {P} {D}",
)
PREP = {"bag": ("into", "inside"), "tray": ("onto", "into"), "bowl": ("into", "inside")}
MOTION = ("move", "transfer", "carry", "put")  # take the destination directly ("move X into Y")
PLACE = ("put", "place", "drop", "release")  # static verbs ("grip X") get "and drop it into Y"


def dest_phrase(rec: dict, rng) -> str:
    if rec["kind"] == "bag":
        return str(rng.choice(["the paper bag", "the brown paper bag", "the bag"]))
    if rec["kind"] == "tray":
        c = rec["colour"].replace("_", " ")
        return (
            str(rng.choice([f"the empty {c} tray", f"the {c} tray"]))
            if rec.get("bread_tray") is False
            else f"the empty {c} tray"
        )
    return f"the {rec['name']} bowl"


def sample_prompt(rng, nouns: list[str], rec: dict) -> str:
    object_name = _join([n if n.startswith(("the ", "both ", "all ")) else f"the {n}" for n in nouns])
    D = dest_phrase(rec, rng)
    many = len(nouns) > 1 or object_name.startswith(("both ", "all ", "the two ", "the three "))
    for _ in range(20):
        t, G, U = str(rng.choice(TEMPLATES)), str(rng.choice(GET)), str(rng.choice(USE))
        if G in ("Use", "Leverage") and "and use them" in t:
            continue
        if t.startswith("{O_}") and U not in ("move", "transfer", "carry"):
            continue
        break
    P = str(rng.choice(PREP[rec["kind"]]))
    it = "them" if many else "it"
    if U in ("move", "transfer", "carry") and rng.random() < 0.3:
        P = "to"
    if U not in MOTION and not t.startswith("{O_}"):
        P = f"and {rng.choice(PLACE)} {it} {P}"
    s = t.format(
        G=G,
        g=G[0].lower() + G[1:],
        U=U,
        U_=U[0].upper() + U[1:],
        O=object_name,
        O_=object_name[0].upper() + object_name[1:],
        P=P,
        D=D,
        it=it,
    )
    return s


# ------------------------------------------------------------------------------------------------------ classes
_CACHE: dict = {}


def _evaluator_class(BR):
    """Bind target reward tracking to the selected asset pack's contact evaluator."""

    class TongPPEval(BR.BreadTongsEvaluator):
        """bread -> bag evaluator over breads + catalogue objects (keys 50+i) into the 'bag' body (bag / tray /
        bowl)."""

        def __init__(self, objects=(), wrong_lift_mm=30.0, goal_name="bag", **kw):
            super().__init__(**kw)
            self.objects = [(str(k), str(b)) for k, b in objects]
            self.wrong_lift = float(wrong_lift_mm) / 1000.0
            self.goal_name = goal_name

        def _bind_extra(self, m):
            for k, body in self.objects:
                bodies = self._sub(body)
                if not bodies:
                    raise ValueError(f"no body {body}")
                self.breads[k] = dict(flex=-1, bodies=bodies)
                for b in bodies:
                    self.bown[b] = BR.BREAD0 + int(k)
                self.gown[np.isin(m.geom_bodyid, list(bodies))] = BR.BREAD0 + int(k)
            super()._bind_extra(m)

        def after_reset(self, m, d):
            self.acquisition = FunctionalTongAcquisition(m)
            self.acquisition.reset(d)
            super().after_reset(m, d)
            if not self.targets or len(set(self.targets)) != len(self.targets_cfg):
                raise ValueError("tongs_pick_place requires all requested targets in the scene")
            self.lift_eligible = {k: True for k in self.targets}

        def after_physics_step(self, m, d):
            carried = dict(self.carried)
            ever_success, success_step = self.ever_success, self.success_step
            super().after_physics_step(m, d)
            for k in self.targets:
                contacts = self.touch.get(BR.BREAD0 + int(k), set())
                if any(BR._robot(c) for c in contacts):
                    self.lift_eligible[k] = False
                elif contacts & set(BR.SUPPORT) or any(BR._bread(c) for c in contacts):
                    self.lift_eligible[k] = True
                if not self.lift_eligible[k]:
                    # A hand transfer must return to support before a fresh tool lift can qualify.
                    self.carried[k] = carried[k]
                    self.attr[k] = self.credited[k] = False
            complete = all(self.credited.values())
            self.ever_success = ever_success or complete
            self.success_step = self.nstep if complete and not ever_success else success_step
            self.acquisition.observe(d)

        def _extra_step(self, m, d):
            super()._extra_step(m, d)
            for k in self.excluded:
                s = self.touch.get(BR.BREAD0 + int(k), set())
                if not ({BR.T_HEAD_L, BR.T_HEAD_R} <= s) or any(not BR._tongs(x) for x in s) or not self.held:
                    continue
                if float(self._centre(d, k)[2]) - float(self.spawn[k][2]) >= self.wrong_lift:
                    self._fail(f"distractor{k}_picked_wrong_object")

        @property
        def robot_failed(self):
            return False

        @property
        def terminated(self):
            return False

        def _reward(self):
            return 0.2 * self.acquisition.earned + 0.4 * (
                sum(self.carried.values()) + sum(self.credited.values())
            ) / len(self.targets)

        def _stage(self):
            if all(self.credited.values()):
                return "success"
            return "carrying" if any(self.carried.values()) else "start"

        def _metrics(self):
            metrics = super()._metrics()
            metrics.update(
                evaluator_revision="abc-tongs-pp-functional-acquisition-v1",
                failed=False,
                task_terminated=False,
                failures=[],
                incidents=list(self.failures),
                lift_eligible=dict(self.lift_eligible),
                reward_components=dict(
                    acquisition=float(0.2 * self.acquisition.earned),
                    lift=float(0.4 * sum(self.carried.values()) / len(self.targets)),
                    placement=float(0.4 * sum(self.credited.values()) / len(self.targets)),
                ),
            )
            metrics.update(self.acquisition.metrics())
            return metrics

        def evaluate_model_data(self, m, d):
            result = super().evaluate_model_data(m, d)
            return BR.TaskEvalResult(
                reward=result.reward, success=np.asarray([all(self.credited.values())]), metrics=result.metrics
            )

    return TongPPEval


def classes():
    """(TongPickPlaceEnv, TongPPEval, TongPickPlaceTask) bound to the currently imported pack modules."""
    import bread_env_v3 as BE3
    import bread_env_v4 as BE4
    import bread_reward as BR
    import bread_tasks as BT
    import pick_env as PE

    key = (id(PE), id(BR), id(BT))
    if key in _CACHE:
        return _CACHE[key]
    BE = BE3.BE

    def _load_bowl(bowl_dir, i):
        z = np.load(os.path.join(bowl_dir, f"bowl_{int(i):02d}.npz"))
        return {k: z[k] for k in z.files}

    class TongPickPlaceEnv(PE.PickEnv):
        def __init__(self, seed=0, dest=None, n_targets=None, bowl_dir=None, p_dest=None, seeds_override=None, **kw):
            so = dict(seeds_override or {})
            R = {k: np.random.default_rng([int(so.pop(f"pp_{k}", seed)), s]) for k, s in STREAMS.items()}
            self._RR = R
            p = dict(P_DEST if p_dest is None else p_dest)
            ks = [k for k in P_DEST if p.get(k, 0) > 0]
            pv = np.asarray([float(p[k]) for k in ks])
            self.dest = str(dest) if dest else ks[int(R["dest"].choice(len(ks), p=pv / pv.sum()))]
            if self.dest not in P_DEST:
                raise ValueError(f"dest must be one of {sorted(P_DEST)}")
            if self.dest == "bowl" and not bowl_dir:
                raise ValueError("bowl destination needs bowl_dir (place pack code/sim4/bowls)")
            self.bowl_dir = bowl_dir
            k = int(n_targets) if n_targets is not None else int(R["objects"].choice(N_TARGETS))
            if not 1 <= k <= 3:
                raise ValueError("n_targets must be 1..3")
            ro = R["objects"]
            nb = int(sum(ro.random() < P_BREAD[self.dest] for _ in range(k)))
            cat = [c for c in PE.catalogue() if obj_class(c["name"]) != "bread"]
            perm = [cat[int(i)] for i in ro.permutation(len(cat))]
            used, pool_t, pool_d = set(), [], []
            for c in perm:
                cl = obj_class(c["name"])
                if cl in used:
                    continue
                used.add(cl)
                (pool_t if len(pool_t) < k - nb else pool_d).append(c)
            self.n_dis = int(ro.integers(N_DISTRACTORS[0], N_DISTRACTORS[1] + 1))
            self._tpool, self._dpool = pool_t, pool_d
            self.nb, self.k = nb, k
            kw["n_breads"] = max(nb, 1)
            if self.dest == "bag":
                kw.setdefault("bag_model", "flex")
            else:
                kw["bag_model"] = "rigid"  # no bag in the scene
            self._rec_params()
            BT.BreadPlaceEnv.__init__(self, seed=seed, seeds_override=so, **kw)
            pr = self.params
            if nb == 0:
                pr["breads"] = []
            tg = [dict(key=str(i), kind="bread", label=pr["breads"][i]["label"], body=f"bread{i}") for i in range(nb)]
            tg += [
                dict(key=str(50 + i), kind="object", name=c["name"], cls=obj_class(c["name"]), body=b, pose=ps)
                for i, (b, c, ps) in enumerate(self.pp_objects)
                if i < len(self._tpool)
            ]
            ds = [
                dict(key=str(50 + i), name=c["name"], cls=obj_class(c["name"]), body=b, pose=ps)
                for i, (b, c, ps) in enumerate(self.pp_objects)
                if i >= len(self._tpool)
            ]
            pr["pick_place"] = dict(
                dest=self.dest,
                receptacle=self.rec,
                n_targets=k,
                n_breads=nb,
                targets=tg,
                distractors=ds,
                streams={f: s for f, s in STREAMS.items()},
                layout_attempts=self._layout_attempts,
            )
            pr["pick"] = None

        # ---------------------------------------------------------------- receptacle draws (before the build)
        def _rec_params(self):
            r = self._RR["recep"]
            if self.dest == "bag":
                self.rec = dict(kind="bag")
            elif self.dest == "tray":
                s = float(r.uniform(*TRAY2_SCALE))
                col = str(
                    r.choice([c for c in PALETTE if not (self.nb > 0 and c in ("lavender", "grey"))])
                )  # unlike the bread tray
                self.rec = dict(
                    kind="tray",
                    body="bag",
                    colour=col,
                    scale=round(s, 4),
                    a=round(BE.TRAY["a"] * s, 5),
                    b=round(BE.TRAY["b"] * s, 5),
                    bread_tray=self.nb > 0,
                )
            else:
                i = int(r.integers(len(BOWL_NAMES)))
                s = float(r.uniform(*BOWL_SCALE))
                bw = _load_bowl(self.bowl_dir, i)
                V = np.concatenate([bw[f"col{j}_V"] for j in range(int(bw["ncol"]))]) * s
                self._bowl = bw
                self.rec = dict(
                    kind="bowl",
                    body="bag",
                    id=i,
                    scan=BOWL_NAMES[i],
                    name=BOWL_NAMES[i].split("_")[0],
                    scale=round(s, 4),
                    radius_m=round(float(np.hypot(V[:, 0], V[:, 1]).max()), 4),
                    height_m=round(float(V[:, 2].max()), 4),
                    mass_kg=round(float(bw["mass"]) * s**3, 4),
                )

        def _rec_rect(self):
            if self.rec["kind"] == "tray":
                return (-self.rec["a"], self.rec["a"], -self.rec["b"], self.rec["b"])
            rb = self.rec["radius_m"] + 0.005
            return (-rb, rb, -rb, rb)

        def goal_half(self):
            if self.rec["kind"] == "bag":
                return None
            if self.rec["kind"] == "tray":
                W = BE.TRAY["wall"]
                return (self.rec["a"] - W, self.rec["b"] - W, BE.TRAY["rim"] + GOAL_Z_EXTRA)
            R = self.rec["radius_m"]
            return (0.65 * R, 0.65 * R, self.rec["height_m"] + GOAL_Z_EXTRA)

        # ---------------------------------------------------------------- pack hooks
        def _bag(self, spec):
            if self.dest == "bag":
                return super(BT.BreadPlaceEnv, self)._bag(spec)
            return BT.BreadPlaceEnv._bag(self, spec)

        def _bag_flex(self, spec):
            if self.dest == "bag":
                return super(BT.BreadPlaceEnv, self)._bag_flex(spec)
            return BT.BreadPlaceEnv._bag_flex(self, spec)

        def _params(self, *a, **kw):
            if self.dest == "bag":
                return super(BT.BreadPlaceEnv, self)._params(*a, **kw)
            return BT.BreadPlaceEnv._params(self, *a, **kw)

        def _apply_friction(self):
            return BE3.BreadEnvV3._apply_friction(self)

        def _build(self, w, h):
            self.layout = self._sample_layout()
            placements, receptacle_pose = self._place_scene()
            spec = BT.BreadPlaceEnv._build(self, w, h)
            if self.nb == 0:
                for nm in ("bread0", "tray"):
                    b = next((b for b in spec.worldbody.bodies if b.name == nm), None)
                    if b is not None:
                        spec.delete(b)
            if receptacle_pose is not None:
                (self._add_tray2 if self.rec["kind"] == "tray" else self._add_bowl)(spec, *receptacle_pose)
            self.pp_objects = []
            for i, (c, xy, yaw) in enumerate(placements):
                body = f"pp_o{i}"
                self.pp_objects.append((body, c, self._add_obj(spec, c, body, body, xy, yaw)))
            return spec

        def _sample_layout(self):
            """Place the full scene with reachable tongs opening along station +X."""
            cfg = deepcopy(BE3.LAYOUT)
            # Station +Y is robot-left. Keep the hinge on robot-right.
            cfg["tongs"]["y"] = (cfg["tongs"]["y"][0], -0.06)
            cfg["tongs"]["yaw"] = (0.0, 0.0)
            return BE4.sample_layout_robot(self._R["scene_layout"], BE3.LAYOUT_TONGS_L, cfg=cfg)

        def _place_scene(self):
            """Draw a complete feasible layout before constructing its physics bodies."""
            original_rec = deepcopy(self.rec)
            for attempt in range(SCENE_LAYOUT_ATTEMPTS):
                self._layout_attempts = attempt + 1
                self.rec = deepcopy(original_rec)
                K = self._pick_blocked()
                if self.nb > 0 and self.layout:
                    K.append((BE3._corners(BE3._rect("tray", 0), *self.layout["tray"]), 0.03))
                try:
                    receptacle_pose = None
                    if self.dest == "bag" and self.layout:
                        K.append((BE3._corners(BE3._rect("bag", 0), *self.layout["bag"]), 0.03))
                        self.rec["pose"] = [round(float(v), 4) for v in self.layout["bag"]]
                    else:
                        receptacle_pose = self._place_rec_shrink(K)
                        self.rec["pose"] = [round(float(v), 4) for v in receptacle_pose]
                        K.append((BE3._corners(self._rec_rect(), *receptacle_pose), 0.03))
                    return self._place_objs(K), receptacle_pose
                except _PlacementError:
                    if self.layout is None or attempt + 1 == SCENE_LAYOUT_ATTEMPTS:
                        from abc_sim import RandomizationSamplingError

                        raise RandomizationSamplingError(
                            f"pick_place: no feasible target placement after {attempt + 1} scene layouts"
                        )
                    # Preserve targets and physical draws; advance only the scene-layout stream.
                    self.layout = self._sample_layout()
            raise AssertionError("The bounded scene sampler must return or raise.")

        def _place_rec_shrink(self, K):
            """crowded tables: shrink the receptacle in 8 % steps (down to 0.6x of its draw) before giving up"""
            for i in range(7):
                try:
                    return self._place_rec(K)
                except _PlacementError:
                    if i == 6:
                        raise
                f = 0.92
                self.rec["scale"] = round(self.rec["scale"] * f, 4)
                ks = ("a", "b") if self.rec["kind"] == "tray" else ("radius_m", "height_m")
                for k in ks:
                    self.rec[k] = round(self.rec[k] * f, 5)
                if self.rec["kind"] == "bowl":
                    self.rec["mass_kg"] = round(self.rec["mass_kg"] * f**3, 4)
                self.rec["shrunk"] = True

        def _place_rec(self, K):
            """the bag's layout slot when the receptacle fits there, else a reach-gated draw (place pack rule)"""
            rng, rect, base = self._RR["poses"], self._rec_rect(), BE3.LAYOUT
            x0, x1, y0, y1 = BE3.TABLE_XY
            c = CLAYOUT[self.rec["kind"]]
            cands = ([tuple(self.layout["bag"])] if self.layout else []) + [
                tuple(float(rng.uniform(*c[k])) for k in ("x", "y", "yaw")) for _ in range(4000)
            ]
            for x, y, yaw in cands:
                Q = BE3._corners(rect, x, y, yaw)
                ctr = Q.mean(0)
                if Q[:, 0].min() < max(x0 + base["edge"], base["x_min"]) or Q[:, 0].max() > x1 - base["edge"]:
                    continue
                if Q[:, 1].min() < y0 + base["edge"] or Q[:, 1].max() > y1 - base["edge"]:
                    continue
                if min(np.hypot(*(Q - b).T).min() for b in BE3.ARM_BASES) < base["base_clear"]:
                    continue
                if min(np.hypot(*(ctr - b)) for b in BE3.ARM_BASES) > c["reach"]:
                    continue
                if any(BE3._overlap(Q, P, mg) for P, mg in K):
                    continue
                return x, y, yaw
            raise _PlacementError("pick_place: no feasible receptacle pose")

        @staticmethod
        def _object_footprint(c):
            """Enclosing collision quad in the recorded resting frame, relative to the placed centre."""
            with np.load(c["path"]) as obj:
                points = PE.col_points(obj) @ PE.q2m(obj["rest_quat"]).T
            points = points[:, :2] - c["c_xy"]
            areas, quads = [], []
            # The catalogue measures horizontal width on this same orientation grid.
            for angle in np.deg2rad(np.arange(0, 180, 2)):
                cosine, sine = np.cos(angle), np.sin(angle)
                projected = points @ np.array([[cosine, sine], [-sine, cosine]])
                lower, upper = projected.min(0), projected.max(0)
                areas.append(np.prod(upper - lower))
                quads.append(BE3._corners((lower[0], upper[0], lower[1], upper[1]), 0, 0, -angle))
            return quads[int(np.argmin(areas))]

        def _place_objs(self, K):
            """Yaw-aware collision bounds; require every target, then place up to n_dis distractors."""
            R, rng = OBJ_REGION, self._RR["poses"]
            footprints = {}
            for _ in range(R["restarts"]):
                out, occupied, ok, nd = [], [], True, 0
                for j, c in enumerate(self._tpool + self._dpool):
                    tgt = j < len(self._tpool)
                    if not tgt and nd >= self.n_dis:
                        break
                    r = c["r_xy"]
                    if c["name"] not in footprints:
                        footprints[c["name"]] = self._object_footprint(c)
                    for _ in range(R["tries"]):
                        x, y = float(rng.uniform(*R["x"])), float(rng.uniform(*R["y"]))
                        yaw = float(rng.uniform(-np.pi, np.pi))
                        cosine, sine = np.cos(yaw), np.sin(yaw)
                        Q = footprints[c["name"]] @ np.array([[cosine, sine], [-sine, cosine]]) + [x, y]
                        if (
                            Q[:, 0].min() < R["x"][0]
                            or Q[:, 0].max() > R["x"][1]
                            or Q[:, 1].min() < R["y"][0]
                            or Q[:, 1].max() > R["y"][1]
                        ):
                            continue
                        db = [float(np.hypot(x - bx, y - by)) for bx, by in BE3.ARM_BASES]
                        if min(db) - r < R["base_clear"] or min(db) > R["reach"]:
                            continue
                        if any(BE3._overlap(Q, P, mg) for P, mg in K):
                            continue
                        if any(BE3._overlap(Q, P, R["gap"]) for P in occupied):
                            continue
                        out.append((c, (x, y), yaw))
                        occupied.append(Q)
                        nd += not tgt
                        break
                    else:
                        if tgt:
                            ok = False
                            break
                if ok:
                    if len(out) < len(self._tpool) + self.n_dis:  # keep the record honest: drop unplaced distractors
                        self.n_dis = len(out) - len(self._tpool)
                    self._dpool = [c for c, _, _ in out[len(self._tpool) :]]
                    return out
            raise _PlacementError("pick_place: could not place the target objects")

        # ---------------------------------------------------------------- receptacle builders (place pack, as is)
        def _add_tray2(self, spec, x, y, yaw):
            T, t2 = BE.TRAY, self.rec
            a, b, W, s2 = t2["a"], t2["b"], T["wall"], t2["scale"] ** 2
            TVv, TFv = BE.VM.tray_mesh(a, b, T["floor"], T["rim"])
            spec.add_mesh(
                name="pp_tray_vis", uservert=np.asarray(TVv, float).ravel(), userface=np.asarray(TFv, int).ravel()
            )
            spec.add_material(name="pp_tray_m", rgba=list(PALETTE[t2["colour"]]) + [1.0], specular=0.08, shininess=0.15)
            body = spec.worldbody.add_body(name="bag", pos=[x, y, BE.TABLE_Z], quat=BE._qyaw(yaw))
            body.add_freejoint()
            G = mujoco.mjtGeom
            body.add_geom(
                name="pp_tray_vis",
                type=G.mjGEOM_MESH,
                meshname="pp_tray_vis",
                material="pp_tray_m",
                contype=0,
                conaffinity=0,
                group=1,
                mass=0,
            )
            kw = dict(type=G.mjGEOM_BOX, group=3, rgba=[0, 0, 0, 0], friction=[0.8, 0.01, 0.001])
            body.add_geom(
                name="pp_tray_floor",
                size=[a, b, T["floor"] / 2],
                pos=[0, 0, T["floor"] / 2],
                mass=T["mass"] * 0.6 * s2,
                **kw,
            )
            for i, (px, py, sx, sy) in enumerate(
                [(a - W, 0, W, b), (-a + W, 0, W, b), (0, b - W, a, W), (0, -b + W, a, W)]
            ):
                body.add_geom(
                    name=f"pp_tray_rim{i}",
                    size=[sx, sy, T["rim"] / 2],
                    pos=[px, py, T["rim"] / 2],
                    mass=T["mass"] * 0.1 * s2,
                    **kw,
                )

        def _add_bowl(self, spec, x, y, yaw):
            bw, s = self._bowl, self.rec["scale"]
            body = spec.worldbody.add_body(name="bag", pos=[x, y, BE.TABLE_Z + 0.0005], quat=BE._qyaw(yaw))
            body.add_freejoint()
            body.explicitinertial = True
            body.mass = float(bw["mass"]) * s**3
            body.ipos = np.asarray(bw["ipos"], float).ravel() * s
            body.iquat = np.asarray(bw["iquat"], float).ravel()
            body.inertia = np.asarray(bw["inertia"], float).ravel() * s**5
            G = mujoco.mjtGeom
            for j in range(int(bw["nvis"])):
                V = bw[f"vis{j}_V"].astype(float) * s
                F = bw[f"vis{j}_F"].astype(int)
                uv = bw[f"vis{j}_uv"].astype(float)
                img = bw[f"vis{j}_img"]
                nm = f"pp_bowl_vis{j}"
                mkw = dict(name=nm, uservert=V.ravel(), userface=F.ravel())
                if img.size:
                    mkw.update(usertexcoord=uv.reshape(-1, 2).ravel(), userfacetexcoord=np.arange(3 * len(F)))
                    im = np.ascontiguousarray(img[:, :, :3].astype(np.uint8))
                    t = spec.add_texture(
                        name=f"{nm}_t",
                        type=mujoco.mjtTexture.mjTEXTURE_2D,
                        width=im.shape[1],
                        height=im.shape[0],
                        nchannel=3,
                    )
                    t.data = im.tobytes()
                spec.add_mesh(**mkw)
                m_ = spec.add_material(
                    name=f"{nm}_m",
                    rgba=[float(c) for c in np.asarray(bw[f"vis{j}_rgba"]).ravel()[:4]],
                    specular=0.15,
                    shininess=0.3,
                )
                if img.size:
                    tx = [""] * len(m_.textures)
                    tx[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = f"{nm}_t"
                    m_.textures = tx
                body.add_geom(
                    name=nm,
                    type=G.mjGEOM_MESH,
                    meshname=nm,
                    material=f"{nm}_m",
                    contype=0,
                    conaffinity=0,
                    group=2,
                    mass=0,
                )
            fr = [float(v) for v in np.asarray(bw["friction"]).ravel()]
            for j in range(int(bw["ncol"])):
                nm = f"pp_bowl_col{j}"
                spec.add_mesh(
                    name=nm,
                    uservert=(bw[f"col{j}_V"].astype(float) * s).ravel(),
                    userface=bw[f"col{j}_F"].astype(int).ravel(),
                )
                body.add_geom(
                    name=nm,
                    type=G.mjGEOM_MESH,
                    meshname=nm,
                    group=3,
                    rgba=[0, 0, 0, 0],
                    condim=int(bw["condim"]),
                    friction=fr,
                    solref=[0.01, 1],
                    solimp=[0.9, 0.95, 0.001, 0.5, 2],
                    mass=0,
                )

    TongPPEval = _evaluator_class(BR)

    class TongPickPlaceTask(BT.BreadTask):
        def __init__(self, seed=0, robot="linear", substeps=25, max_seconds=60.0, eval_kw=None, **env_kw):
            super().__init__(
                task="place",
                seed=seed,
                robot=robot,
                substeps=substeps,
                max_seconds=max_seconds,
                eval_kw=eval_kw,
                **env_kw,
            )
            self.task = "pick_place"

        def reset(self, seed=None):
            if seed is not None:
                self.seed = int(seed)
            self.env = TongPickPlaceEnv(seed=self.seed, robot=self.robot, **self.env_kw)
            m, d = self.model, self.data = self.env.model, self.env.data
            self._act = [m.actuator(i).name for i in range(m.nu)]
            self.action_names = list(self._act)
            self.action_low, self.action_high = m.actuator_ctrlrange[:, 0].copy(), m.actuator_ctrlrange[:, 1].copy()
            self._jq = []
            self._jv = []
            for a in self._act:
                j = m.actuator_trnid[m.actuator(a).id, 0]
                self._jq.append(m.jnt_qposadr[j])
                self._jv.append(m.jnt_dofadr[j])
            self._setup_gripper(m)
            from abc_sim.config import get_i2rt_sim_config

            robots = get_i2rt_sim_config().robots
            home = {
                f"{side}_joint{index + 1}": angle
                for side, robot in robots.items()
                for index, angle in enumerate(robot.init_q[:6])
            }
            for side, robot in robots.items():
                name = f"{side}_gripper"
                low, high = m.actuator(name).ctrlrange
                home[name] = low + robot.init_q[6] * (high - low)
            target = np.array([home[name] for name in self.action_names])
            if not np.isfinite(target).all() or np.any(target < self.action_low) or np.any(target > self.action_high):
                raise ValueError("ABC home pose must lie within the tongs actuator limits")
            d.qpos[self._jq] = target
            d.qvel[self._jv] = 0
            d.ctrl[:] = target
            mujoco.mj_forward(m, d)
            for _ in range(BT.SETTLE_STEPS):
                mujoco.mj_step(m, d)
            pp = self.env.params["pick_place"]
            objs = [(t["key"], t["body"]) for t in pp["targets"] if t["kind"] == "object"]
            objs += [(o["key"], o["body"]) for o in pp["distractors"]]
            self.eval_args = dict(
                self.eval_kw,
                targets=[t["key"] for t in pp["targets"]],
                objects=objs,
                bag_half=self.env.goal_half(),
                goal_name="bag" if pp["dest"] == "bag" else "receptacle",
            )
            self.directive = dict(
                task="pick_place",
                dest=pp["dest"],
                receptacle=dict(pp["receptacle"]),
                targets=[t.get("label") or t.get("name") for t in pp["targets"]],
                target_keys=[t["key"] for t in pp["targets"]],
                distractors=[o["name"] for o in pp["distractors"]],
                n_targets=pp["n_targets"],
            )
            self.evaluator = TongPPEval(**self.eval_args)
            self.evaluator._bind(m)
            self.evaluator.after_reset(m, d)
            self.t0 = float(d.time)
            self.n_steps = 0
            self.last = self.evaluator.evaluate_model_data(m, d)
            return self._obs()

        @property
        def params(self):
            return dict(self.env.params, task="pick_place", directive=self.directive)

    _CACHE[key] = (TongPickPlaceEnv, TongPPEval, TongPickPlaceTask)
    return _CACHE[key]


def target_nouns(params: dict, noun_fn) -> list[str]:
    """prompt nouns of the targets: breads by label (all breads in the scene are targets), objects by look"""
    pp = params["pick_place"]
    br = [t["label"] for t in pp["targets"] if t["kind"] == "bread"]
    ob = [noun_fn(t["name"]) for t in pp["targets"] if t["kind"] == "object"]
    if len(br) > 1 and len(set(br)) < len(br):
        br = ["both pieces of bread" if len(br) == 2 else "all three pieces of bread"]
    return [b if re.match(r"(the|a|both|all) ", b) else f"the {b}" for b in br] + [f"the {o}" for o in ob]

"""Shell game: plan sampling and the scripted cup schedule shared by randomizer, runtime and evaluator.

Slots are numbered 1..n from left to right in the top camera image (slot 1 has the largest world y).
A plan is a JSON-friendly dict, so it replays from ``RandomizationState.metadata["shell_game"]``.
"""

from __future__ import annotations

import math
from copy import deepcopy
from typing import Any

import numpy as np

MAX_CUPS = 5
TABLE_Z = 0.75
CUP_RADIUS, CUP_HEIGHT, CUP_REST_Z = 0.034, 0.09, TABLE_Z + 0.001
OBJECT_HALF = 0.015
MAX_WATCH_SECONDS = 38.0
MIN_SWAP_SECONDS = 0.8
CUP_JOINTS = tuple(f"shell_cup_{k}_joint" for k in range(MAX_CUPS))
OBJECT_JOINT = "shell_object_joint"
WATCH_PROMPT = "watch the shell game"
COLORS = {
    "red": (0.85, 0.12, 0.1),
    "blue": (0.1, 0.3, 0.85),
    "green": (0.1, 0.6, 0.2),
    "yellow": (0.95, 0.8, 0.1),
    "orange": (0.95, 0.45, 0.05),
    "purple": (0.5, 0.2, 0.7),
    "white": (0.93, 0.93, 0.93),
    "black": (0.08, 0.08, 0.08),
}
DEFAULTS = {
    "n_cups": (3, 4, 5),
    "n_swaps": (2, 3, 4, 5, 6, 7, 8),
    "swap_s": (0.8, 2.0),
    "stall_s": (0.0, 1.0),
    "start_slot": None,
    "pairs": None,
    "cup_color": None,
    "object_color": None,
}


def _smooth(s: float) -> float:
    s = min(1.0, max(0.0, s))
    return s * s * (3 - 2 * s)


def _choice(rng: np.random.Generator, value: Any) -> Any:
    return value[int(rng.integers(len(value)))] if isinstance(value, (tuple, list)) else value


def sample_plan(seed: int | None, request: dict[str, Any] | None = None) -> dict[str, Any]:
    """Sample cups, start slot, swap pairs and timing. ``request`` overrides any key of ``DEFAULTS``."""
    if request is not None and not isinstance(request, dict):
        raise TypeError("Shell-game reset options must be a dictionary.")
    unknown = set(request or {}) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown shell_game reset options {sorted(unknown)}; allowed: {sorted(DEFAULTS)}")
    opt, rng = {**DEFAULTS, **(request or {})}, np.random.default_rng(seed)
    for name, minimum, maximum in (("swap_s", MIN_SWAP_SECONDS, 2.0), ("stall_s", 0.0, 1.0)):
        bounds = np.asarray(opt[name], dtype=float)
        if bounds.shape != (2,) or not np.isfinite(bounds).all() or not minimum <= bounds[0] <= bounds[1] <= maximum:
            raise ValueError(f"{name} must be ordered finite bounds within [{minimum}, {maximum}].")
    n = int(_choice(rng, opt["n_cups"]))
    if not 2 <= n <= MAX_CUPS:
        raise ValueError(f"n_cups must be in 2..{MAX_CUPS}, got {n}")
    start = int(rng.integers(1, n + 1)) if opt["start_slot"] is None else int(opt["start_slot"])
    pairs = opt["pairs"]
    if pairs is None:
        count = int(_choice(rng, opt["n_swaps"]))
        if not 2 <= count <= 8:
            raise ValueError("A shell game must have 2..8 swaps.")
        pairs = [sorted(int(s) + 1 for s in rng.choice(n, 2, replace=False)) for _ in range(count)]
    pairs = [[int(a), int(b)] for a, b in pairs]
    if not 1 <= start <= n or any(not 1 <= a < b <= n for a, b in pairs):
        raise ValueError(f"start_slot / pairs must name slots 1..{n} (pairs sorted): {start}, {pairs}")
    spacing, row_x = float(rng.uniform(0.105, 0.13)), float(rng.uniform(0.5, 0.56))
    ys = (np.arange(n)[::-1] - (n - 1) / 2) * spacing + rng.uniform(-0.02, 0.02)
    slots = [[row_x, float(y)] for y in ys]
    names = sorted(COLORS)
    cup = opt["cup_color"] or names[int(rng.integers(len(names)))]
    obj = opt["object_color"] or [c for c in names if c != cup][int(rng.integers(len(names) - 1))]
    lo, hi = opt["swap_s"]
    pace = float(rng.uniform(lo, hi))  # seconds for a neighbour swap in this episode
    segments = [
        ["show", float(rng.uniform(0.6, 1.5))],
        ["cover", float(rng.uniform(1.0, 1.8))],
        ["align", float(rng.uniform(0.7, 1.2))],
    ]
    for k, (a, b) in enumerate(pairs):
        segments.append([f"stall{k}", max(0.05, float(rng.uniform(*opt["stall_s"])))])
        segments.append(
            [f"swap{k}", float(np.clip(pace * (0.75 + 0.25 * (b - a)) * rng.uniform(0.85, 1.2), lo, hi * 1.5))]
        )
    segments.append(["tail", float(rng.uniform(0.3, 1.0))])
    final = start
    for a, b in pairs:
        final = b if final == a else a if final == b else final
    plan = {
        "n_cups": n,
        "start_slot": start,
        "final_slot": final,
        "pairs": pairs,
        "slots": slots,
        "segments": segments,
        "object_xy": [row_x - float(rng.uniform(0.09, 0.12)), slots[start - 1][1] + float(rng.uniform(-0.03, 0.03))],
        "cup_color": cup,
        "object_color": obj,
        "watch_seconds": float(sum(d for _, d in segments)),
    }
    return validate_plan(plan)


def validate_plan(plan: dict[str, Any]) -> dict[str, Any]:
    """Validate a complete bounded recording before reset or replay mutates physics."""
    if not isinstance(plan, dict):
        raise TypeError("A shell-game recording must contain a plan dictionary.")
    required = {
        "n_cups",
        "start_slot",
        "final_slot",
        "pairs",
        "slots",
        "segments",
        "object_xy",
        "cup_color",
        "object_color",
        "watch_seconds",
    }
    if set(plan) != required:
        raise ValueError("Shell-game plan fields do not match the recorded contract.")
    n, start, final = (plan[key] for key in ("n_cups", "start_slot", "final_slot"))
    if any(type(value) is not int for value in (n, start, final)) or not 2 <= n <= MAX_CUPS or not 1 <= start <= n:
        raise ValueError("Shell-game cup count and starting slot are invalid.")
    pairs = plan["pairs"]
    if not isinstance(pairs, list) or not 2 <= len(pairs) <= 8:
        raise ValueError("A shell-game recording must contain 2..8 swaps.")
    tracked = start
    for pair in pairs:
        if (
            not isinstance(pair, (tuple, list))
            or len(pair) != 2
            or any(type(value) is not int for value in pair)
            or not 1 <= pair[0] < pair[1] <= n
        ):
            raise ValueError("Shell-game swaps must name ordered distinct active slots.")
        a, b = pair
        tracked = b if tracked == a else a if tracked == b else tracked
    if final != tracked:
        raise ValueError("The recorded final slot disagrees with the complete shuffle.")
    slots, object_xy = np.asarray(plan["slots"], dtype=float), np.asarray(plan["object_xy"], dtype=float)
    if (
        slots.shape != (n, 2)
        or object_xy.shape != (2,)
        or not np.isfinite(slots).all()
        or not np.isfinite(object_xy).all()
    ):
        raise ValueError("Shell-game coordinates must be finite and cover every active cup.")
    spacing = slots[:-1, 1] - slots[1:, 1]
    if (
        np.any(spacing < 0.105 - 1e-9)
        or np.any(spacing > 0.13 + 1e-9)
        or not np.allclose(slots[:, 0], slots[0, 0], atol=1e-9, rtol=0)
        or not 0.5 <= slots[0, 0] <= 0.56
        or np.max(np.abs(slots[:, 1])) > 0.28
        or not 0.09 - 1e-9 <= slots[0, 0] - object_xy[0] <= 0.12 + 1e-9
        or abs(object_xy[1] - slots[start - 1, 1]) > 0.03 + 1e-9
    ):
        raise ValueError("Shell-game coordinates leave the admitted visible station layout.")
    names = ["show", "cover", "align", *[name for k in range(len(pairs)) for name in (f"stall{k}", f"swap{k}")], "tail"]
    segments = plan["segments"]
    if len(segments) != len(names) or [segment[0] for segment in segments] != names:
        raise ValueError("The complete reveal, cover, alignment, swaps and tail must be recorded in order.")
    durations = np.asarray([segment[1] for segment in segments], dtype=float)
    if not np.isfinite(durations).all() or np.any(durations <= 0):
        raise ValueError("Shell-game segment durations must be finite and positive.")
    bounds = [(0.6, 1.5), (1.0, 1.8), (0.7, 1.2)]
    bounds += [(low, high) for _ in pairs for low, high in ((0.05, 1.0), (MIN_SWAP_SECONDS, 3.0))]
    bounds += [(0.3, 1.0)]
    if any(not lo - 1e-9 <= duration <= hi + 1e-9 for duration, (lo, hi) in zip(durations, bounds, strict=True)):
        raise ValueError("Recorded shell-game timing exceeds the admitted capture cadence.")
    duration = float(durations.sum())
    if (
        not math.isfinite(plan["watch_seconds"])
        or not math.isclose(duration, plan["watch_seconds"], abs_tol=1e-9)
        or duration > MAX_WATCH_SECONDS
    ):
        raise ValueError("Shell-game watch duration is inconsistent or exceeds its bound.")
    if (
        plan["cup_color"] not in COLORS
        or plan["object_color"] not in COLORS
        or plan["cup_color"] == plan["object_color"]
    ):
        raise ValueError("The cube and cups require distinct declared colors.")
    return deepcopy(plan)


def act_prompt(plan: dict[str, Any]) -> str:
    return f"lift the cup that hides the {plan['object_color']} cube"


class Schedule:
    """Cup and object poses as a function of time during the watch phase. Cup k starts on slot k + 1."""

    def __init__(self, plan: dict[str, Any]):
        plan = validate_plan(plan)
        self.plan, self.n = plan, plan["n_cups"]
        self.slots, self.object_xy = np.array(plan["slots"]), np.array(plan["object_xy"])
        self.names = [name for name, _ in plan["segments"]]
        self.ends = np.cumsum([d for _, d in plan["segments"]])
        self.duration, self.hider = float(self.ends[-1]), plan["start_slot"] - 1
        at, self.before = list(range(self.n)), {}  # at[slot] = cup; cup positions before each swap
        for k, (a, b) in enumerate(plan["pairs"]):
            self.before[k] = (at[a - 1], at[b - 1], list(at))
            at[a - 1], at[b - 1] = at[b - 1], at[a - 1]
        self.final_cups = at
        assert at.index(self.hider) + 1 == plan["final_slot"]

    def _xy(self, at: list[int]) -> np.ndarray:
        xy = np.empty((self.n, 2))
        xy[at] = self.slots
        return xy

    def poses(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Cup positions ``(n, 3)`` and the object position ``(3,)`` at time ``t`` (clamped to the watch phase)."""
        i = min(int(np.searchsorted(self.ends, t, side="right")), len(self.ends) - 1)
        name, t0 = self.names[i], float(self.ends[i - 1]) if i else 0.0
        s = min(1.0, max(0.0, (t - t0) / (self.ends[i] - t0)))
        xy, lift, covered = self._xy(list(range(self.n))), np.zeros(self.n), True
        h, home = self.hider, self.slots[self.hider]
        if name == "show":
            covered = False
        elif name == "cover":  # the cup hops onto the object, which sits in front of the row
            xy[h] = home + (self.object_xy - home) * _smooth((s - 0.2) / 0.6)
            lift[h], covered = (CUP_HEIGHT + 0.03) * math.sin(math.pi * s), False
        elif name == "align":  # cup and object slide back onto the slot
            xy[h] = self.object_xy + (home - self.object_xy) * _smooth(s)
        elif name.startswith(("stall", "swap")):
            i_cup, j_cup, at = self.before[int(name[5:] if name.startswith("stall") else name[4:])]
            xy = self._xy(at)
            if name.startswith("swap"):  # the two cups pass each other on opposite arcs
                pi, pj = xy[i_cup].copy(), xy[j_cup].copy()
                d = pj - pi
                dist = float(np.linalg.norm(d))
                bulge = (
                    np.array([-d[1], d[0]])
                    / dist
                    * min(0.14, max(0.075, 0.55 * dist))
                    * math.sin(math.pi * _smooth(s)) ** 0.6
                )
                xy[i_cup], xy[j_cup] = pi + d * _smooth(s) + bulge, pj - d * _smooth(s) - bulge
        else:
            xy = self._xy(self.final_cups)
        obj = xy[h] if covered else self.object_xy
        return np.column_stack([xy, CUP_REST_Z + lift]), np.array([obj[0], obj[1], TABLE_Z + OBJECT_HALF])


def watch(env: Any, action: np.ndarray | None = None) -> list[dict[str, Any]]:
    """Capture ordinary observations from reveal through handover for local review.

    The policy video adapter owns bounded temporal sampling and model admission;
    returning observations here does not attach a clip to policy context.
    """
    frames = [env.get_obs()]
    action = np.asarray(frames[0]["state"], dtype=np.float32) if action is None else action
    while env.task_runtime.watch_phase_active(env.data):
        frames.append(env.step(action)[0])
    return frames

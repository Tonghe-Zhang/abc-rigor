from __future__ import annotations

import hashlib
import json
import math
from colorsys import hsv_to_rgb, rgb_to_hsv
from copy import deepcopy
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from typing import Any, ClassVar

import mujoco
import numpy as np

from abc_sim.task_eval.ball_tray import (
    HOLD_WINDOW_S,
    format_hold_prompt,
    sample_hold_duration_s,
)

from ..core import PerturbRange, RandomizationState, SceneRandomizer
from ..requests import BallTrayMixtureRequest, BallTrayPhysicsRequest, BallTrayPrintRequest, BallTrayResetRequest

_BALL_TRAY_BALL_JOINT = "ball_tray_ball_joint"
_BALL_TRAY_TRAY_JOINT = "ball_tray_joint"
_BALL_TRAY_BALL_BODY = "ball_tray_ball"
_BALL_TRAY_BODY = "ball_tray"
_BALL_TRAY_CENTER_SITE = "ball_tray_center_site"
_BALL_TRAY_BALL_RADIUS_M = 0.022
_BALL_TRAY_USABLE_HALF_EXTENTS_M = (0.126, 0.1215)
_BALL_TRAY_SCALE_RANGE = (0.95, 1.05)
_BALL_TRAY_POSITION_X_RANGE_M = (-0.025, 0.025)
_BALL_TRAY_POSITION_Y_RANGE_M = (-0.025, 0.025)
_BALL_TRAY_FLOOR_HALF_HEIGHT_M = 0.004
_BALL_TRAY_SPAWN_X_RANGE_M = (0.0, 0.0)
_BALL_TRAY_SPAWN_Y_RANGE_M = (0.0, 0.0)
_BALL_TRAY_LINEAR_VELOCITY_RANGE_M_S = (0.0, 0.0)
_BALL_TRAY_ANGULAR_VELOCITY_RANGE_RAD_S = (0.0, 0.0)
_BALL_TRAY_COUNTDOWN_DURATION_RANGE_S = (5.0, 15.0)
# Appearance and size randomization (sim2real). Half of the scenes keep the modelled blue tray and red ball;
# the rest draw a tray finish and a ball colour that stays distinguishable from it. A quarter of all scenes
# use the 2x-diameter green ball.
_BALL_TRAY_MATERIAL = "ball_tray_material"
_BALL_TRAY_HANDLE_MATERIAL = "ball_tray_handle_material"
_BALL_TRAY_BALL_MATERIAL = "ball_tray_ball_material"
_BALL_FLOOR_PAIR = "ball_tray_ball_floor"
BALL_TRAY_PHYSICS_REVISION = "ball-tray-physical-v1"
_BALL_TRAY_HANDLE_SHADE = 0.72  # handles are a darker shade of the tray
_BALL_TRAY_COLOR_RANDOMIZE_PROB = 0.5
_BALL_TRAY_LARGE_BALL_SCALE = 2.0
_BALL_TRAY_LARGE_BALL_RGBA = (0.20, 0.72, 0.22, 1.0)
_BALL_TRAY_MIN_COLOR_DISTANCE = 0.4  # RGB distance between ball and tray
_BALL_TRAY_FINISHES = (
    (0.08, 0.42, 0.70),  # modelled blue
    (0.10, 0.10, 0.11),  # black
    (0.88, 0.88, 0.86),  # white
    (0.62, 0.64, 0.66),  # steel grey
    (0.76, 0.58, 0.38),  # light wood
    (0.40, 0.24, 0.12),  # dark wood
    (0.70, 0.12, 0.12),  # red
    (0.12, 0.42, 0.20),  # dark green
    (0.92, 0.78, 0.20),  # yellow
)
_BALL_COLORS = (
    (0.95, 0.18, 0.08),  # modelled red
    (0.98, 0.50, 0.05),  # orange
    (0.98, 0.88, 0.10),  # yellow
    (0.20, 0.72, 0.22),  # green
    (0.95, 0.95, 0.95),  # white
    (0.95, 0.45, 0.70),  # pink
    (0.45, 0.20, 0.70),  # purple
    (0.10, 0.30, 0.90),  # blue
)
_MIXTURE_COHORTS = ("pingpong", "pickleball", "varied")
_MIXTURE_PROBABILITIES = (0.4, 0.4, 0.2)
_MIXTURE_FRICTION_CALIBRATION = "user_provided_generic_PLA_estimate_not_pair_calibrated"
_COLOR_PROFILE_REVISION = "focused_ball_profiles_v2"
_PICKLEBALL_GREEN_PROBABILITY = 0.8
_PICKLEBALL_GREEN_HSV_BOUNDS = ((95.0, 145.0), (0.55, 0.90), (0.55, 0.95))
_PICKLEBALL_COLOR_MAX_ATTEMPTS = 128
_PICKLEBALL_NON_GREEN_COLORS = tuple(
    color for color in _BALL_COLORS if not 95.0 <= rgb_to_hsv(*color)[0] * 360 <= 145.0
)
_TRAY_PRINT_PROFILE_SHA256 = "15d3e464b66c7fe3493e49ce78d09001d216e18c1a85057cdccbd8ffebfbe7a6"


@lru_cache(maxsize=1)
def _tray_print_profile() -> dict[str, Any]:
    raw = Path(__file__).with_name("ball_tray_print_profile.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != _TRAY_PRINT_PROFILE_SHA256:
        raise ValueError("Tray print profile differs from the verified shell/core moment artifact.")
    return json.loads(raw)


def _tray_print_properties(
    request: BallTrayPrintRequest, density: float, infill: float, scale: float
) -> dict[str, Any]:
    for name, value, bounds in (
        ("density", density, request.density_kg_m3_range),
        ("infill", infill, request.infill_fraction_range),
    ):
        if type(value) not in (int, float) or not math.isfinite(value) or not bounds[0] <= value <= bounds[1]:
            raise ValueError(f"Tray print {name} is outside its sampling bounds.")
    if (
        type(scale) not in (int, float)
        or not math.isfinite(scale)
        or not _BALL_TRAY_SCALE_RANGE[0] <= scale <= _BALL_TRAY_SCALE_RANGE[1]
    ):
        raise ValueError("Tray print scale must be within the native [0.95, 1.05] bounds.")
    profile = _tray_print_profile()
    moments = np.asarray(profile["shell_unit_density_moments"]) + infill * np.asarray(
        profile["core_unit_density_moments"]
    )
    volume = float(moments[0])
    if not math.isfinite(volume) or volume <= 0 or not np.all(np.isfinite(moments)):
        raise ValueError("Tray print moments must have positive volume and finite entries.")
    com = moments[1:4] / volume
    xx, yy, zz, xy, xz, yz = moments[4:]
    second = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    tensor = (
        density
        * scale**5
        * (np.trace(second) * np.eye(3) - second - volume * (np.dot(com, com) * np.eye(3) - np.outer(com, com)))
    )
    inertia = np.diag(tensor)
    mass = density * volume * scale**3
    if (
        not math.isfinite(mass)
        or mass <= 0
        or not np.all(np.isfinite(com))
        or not np.all(np.isfinite(tensor))
        or not np.array_equal(tensor, tensor.T)
        or np.any(inertia <= 0)
        or np.any(2 * inertia > inertia.sum())
    ):
        raise ValueError("Tray print moments produce nonphysical mass, COM or inertia.")
    # This profile is reflection-symmetric; only roundoff may be off diagonal.
    if np.max(np.abs(tensor - np.diag(inertia))) > 1e-12 * np.max(inertia):
        raise ValueError("Tray print inertia must be axis-aligned in the tray body frame.")
    return {
        "profile_revision": request.profile_revision,
        "profile_sha256": _TRAY_PRINT_PROFILE_SHA256,
        "source_archive_sha256": profile["archive_sha256"],
        "source_geometry_sha256": profile["tray_stl_sha256"],
        "estimate": "homogenized_slicer_estimate_not_weighed_or_sliced",
        "frame": profile["frame"],
        "assumptions": deepcopy(profile["assumptions"]),
        "limitations": deepcopy(profile["limitations"]),
        "sampling": {
            "density_kg_m3_range": list(request.density_kg_m3_range),
            "infill_fraction_range": list(request.infill_fraction_range),
            "profile_revision": request.profile_revision,
        },
        "density_kg_m3": density,
        "infill_fraction": infill,
        "scale": scale,
        "effective_material_volume_m3": volume * scale**3,
        "mass_kg": mass,
        "com_m": (com * scale).tolist(),
        "inertia_kg_m2": inertia.tolist(),
        "inertia_tensor_kg_m2": np.diag(inertia).tolist(),
        "inertial_quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
    }


def _mixture_scale_range(mixture: BallTrayMixtureRequest, cohort: str, base_radius_m: float) -> tuple[float, float]:
    if not math.isfinite(base_radius_m) or base_radius_m <= 0:
        raise ValueError("Mixture requires a positive finite base ball radius.")
    if cohort not in _MIXTURE_COHORTS:
        raise ValueError(f"Unknown ball-tray mixture cohort: {cohort!r}.")
    return tuple(value / (2 * base_radius_m) for value in getattr(mixture, f"{cohort}_diameter_m_range"))


def _sample_mixture(
    seed: int | None, mixture: BallTrayMixtureRequest, base_radius_m: float
) -> tuple[str, float, list[float], list[float], BallTrayPhysicsRequest, str]:
    # Component, size and physics streams do not consume pose/hold-duration draws.
    draw = _independent_uniform(seed, 0x4D495854, (0.0, 1.0))
    cohort = "pingpong" if draw < 0.4 else "pickleball" if draw < 0.8 else "varied"
    interval = _mixture_scale_range(mixture, cohort, base_radius_m)
    scale = _independent_uniform(seed, 0x53495A45, interval)
    if cohort == "varied":
        _, tray, ball = _sample_appearance(
            np.random.default_rng(np.random.SeedSequence(None if seed is None else [seed, 0x42414C4C])),
            scale,
            BallTrayResetRequest(None, "varied", interval),
        )
    else:
        tray = [*_BALL_TRAY_FINISHES[0], 1.0]
        ball = [*_BALL_COLORS[4 if cohort == "pingpong" else 3], 1.0]
        if cohort == "pickleball" and mixture.revision == _COLOR_PROFILE_REVISION:
            ball = _sample_pickleball_color(seed, tray)
    friction_cohort = (
        "lower" if _independent_uniform(seed, 0x46524348, (0.0, 1.0)) < mixture.lower_probability else "main"
    )
    return cohort, scale, tray, ball, mixture.physics_for(cohort, friction_cohort), friction_cohort


def _sample_pickleball_color(seed: int | None, tray: list[float]) -> list[float]:
    rng = np.random.default_rng(np.random.SeedSequence(None if seed is None else [seed, 0x50434F4C]))
    green = rng.random() < _PICKLEBALL_GREEN_PROBABILITY
    for _ in range(_PICKLEBALL_COLOR_MAX_ATTEMPTS):
        if green:
            hue, saturation, value = (float(rng.uniform(*bounds)) for bounds in _PICKLEBALL_GREEN_HSV_BOUNDS)
            color = hsv_to_rgb(hue / 360, saturation, value)
        else:
            color = _PICKLEBALL_NON_GREEN_COLORS[int(rng.integers(len(_PICKLEBALL_NON_GREEN_COLORS)))]
        if np.linalg.norm(np.subtract(color, tray[:3])) >= _BALL_TRAY_MIN_COLOR_DISTANCE:
            return [*color, 1.0]
    raise ValueError("Pickleball color rejection exhausted the bounded contrast sampler.")


def _color_profile(tray: list[float], ball: list[float]) -> dict[str, Any]:
    return {
        "revision": _COLOR_PROFILE_REVISION,
        "pickleball_green_probability": _PICKLEBALL_GREEN_PROBABILITY,
        "green_hsv_bounds": [list(bounds) for bounds in _PICKLEBALL_GREEN_HSV_BOUNDS],
        "min_rgb_distance": _BALL_TRAY_MIN_COLOR_DISTANCE,
        "max_attempts": _PICKLEBALL_COLOR_MAX_ATTEMPTS,
        "tray_rgba": list(tray),
        "ball_rgba": list(ball),
    }


def _sample_appearance(
    rng: np.random.Generator,
    ball_scale: float,
    request: BallTrayResetRequest = BallTrayResetRequest(),
) -> tuple[float, list[float], list[float]]:
    """Ball scale factor (the given one unless the large ball is drawn), tray RGBA and ball RGBA."""
    draw = rng.random()
    if request.large_ball_probability is not None:
        large = draw < request.large_ball_probability
        ball_scale = _BALL_TRAY_LARGE_BALL_SCALE if large else ball_scale
    else:
        large = ball_scale >= _BALL_TRAY_LARGE_BALL_SCALE
    tray, ball = _BALL_TRAY_FINISHES[0], _BALL_COLORS[0]
    randomize_colors = rng.random() < _BALL_TRAY_COLOR_RANDOMIZE_PROB
    if randomize_colors:
        tray = _BALL_TRAY_FINISHES[int(rng.integers(len(_BALL_TRAY_FINISHES)))]
    if randomize_colors or request.ball_color_mode == "varied":
        candidates = [
            color for color in _BALL_COLORS if np.linalg.norm(np.subtract(color, tray)) >= _BALL_TRAY_MIN_COLOR_DISTANCE
        ]
        ball = candidates[int(rng.integers(len(candidates)))]
    if large and request.ball_color_mode == "legacy":
        ball = _BALL_TRAY_LARGE_BALL_RGBA[:3]
        if np.linalg.norm(np.subtract(ball, tray)) < _BALL_TRAY_MIN_COLOR_DISTANCE:
            tray = _BALL_TRAY_FINISHES[0]
    return ball_scale, [*map(float, tray), 1.0], [*map(float, ball), 1.0]


def _independent_uniform(seed: int | None, stream: int, interval: tuple[float, float]) -> float:
    entropy = None if seed is None else [seed, stream]
    return float(np.random.default_rng(np.random.SeedSequence(entropy)).uniform(*interval))


def _sample_sliding_friction(seed: int | None, physics: BallTrayPhysicsRequest) -> float:
    low, high = physics.sliding_friction_range
    if low == high:
        return low
    if physics.sliding_friction_distribution == "uniform":
        return _independent_uniform(seed, 0x46524943, (low, high))
    return math.exp(_independent_uniform(seed, 0x46524943, (math.log(low), math.log(high))))


class BallTrayBalancingRandomizer(SceneRandomizer):
    """Fast reset sampler for ball-on-tray balancing."""

    perturbations: ClassVar[list[PerturbRange]] = []

    def __init__(self) -> None:
        super().__init__()
        self._scale_model: Any | None = None
        self._scale_baseline: dict[str, Any] | None = None
        self._physics_model: Any | None = None

    def prepare_env(self) -> None:
        """Correct a newly bound nominal model without resampling its physics."""
        if self._env_ref is None:
            raise RuntimeError("Bind the ball-tray environment before preparing nominal physics.")
        model, data = self._env_ref.model, self._env_ref.data
        if self._physics_model is not model:
            self._apply_runtime_scales(model, data, 1.0, 1.0)

    def prepare_reset(
        self,
        *,
        request: Any | None = None,
        randomize: bool = True,
        seed: int | None = None,
        keep_arm_state: bool = False,
    ) -> None:
        """Initialize fresh nominal models; retain sampled physics on the same model."""
        if not randomize:
            self.prepare_env()

    def randomize(
        self,
        model: Any,
        data: Any,
        seed: int | None = None,
        request: Any | None = None,
    ) -> RandomizationState:
        reset_request = BallTrayResetRequest.from_value(request)
        rng = np.random.default_rng(seed)
        tray_scale = float(rng.uniform(*_BALL_TRAY_SCALE_RANGE))
        ball_scale = float(rng.uniform(*_BALL_TRAY_SCALE_RANGE))
        physics = reset_request.physics
        cohort = None
        if reset_request.mixture is not None:
            base_radius = float(self._scale_baseline_for(model)["ball"]["geom_size"][0, 0])
            cohort, ball_scale, tray_rgba, ball_rgba, physics, friction_cohort = _sample_mixture(
                seed, reset_request.mixture, base_radius
            )
        else:
            if reset_request.ball_scale_range is not None:
                ball_scale = _independent_uniform(seed, 0x53495A45, reset_request.ball_scale_range)
            # Appearance draws do not consume pose and hold-duration draws.
            ball_scale, tray_rgba, ball_rgba = _sample_appearance(
                np.random.default_rng(np.random.SeedSequence([seed or 0, 0x42414C4C])),
                ball_scale,
                reset_request,
            )
        mass, ratio, friction = None, 0.4, None
        if physics is not None:
            if self._ball_floor_contact(model) is None:
                raise ValueError(f"Ball physics sampling requires the named {_BALL_FLOOR_PAIR} contact pair.")
            mass = _independent_uniform(seed, 0x4D415353, physics.mass_kg_range)
            ratio = _independent_uniform(seed, 0x494E4552, physics.inertia_ratio_range)
            friction = _sample_sliding_friction(seed, physics)
        tray_physics = None
        if reset_request.mixture is not None and reset_request.mixture.tray_print is not None:
            tray_request = reset_request.mixture.tray_print
            tray_physics = _tray_print_properties(
                tray_request,
                _independent_uniform(seed, 0x5452444E, tray_request.density_kg_m3_range),
                _independent_uniform(seed, 0x54524946, tray_request.infill_fraction_range),
                tray_scale,
            )
        self._apply_runtime_scales(
            model,
            data,
            tray_scale,
            ball_scale,
            mass_kg=mass,
            inertia_ratio=ratio,
            sliding_friction=friction,
            tray_physics=tray_physics,
        )
        self._apply_colors(model, tray_rgba, ball_rgba)
        site_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_SITE,
            _BALL_TRAY_CENTER_SITE,
        )
        if site_id < 0:
            raise ValueError(f"Site {_BALL_TRAY_CENTER_SITE!r} not found in model")

        joint_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            _BALL_TRAY_BALL_JOINT,
        )
        if joint_id < 0:
            raise ValueError(f"Joint {_BALL_TRAY_BALL_JOINT!r} not found in model")
        if model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(f"Joint {_BALL_TRAY_BALL_JOINT!r} must be a free joint")
        tray_joint_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            _BALL_TRAY_TRAY_JOINT,
        )
        if tray_joint_id < 0:
            raise ValueError(f"Joint {_BALL_TRAY_TRAY_JOINT!r} not found in model")
        if model.jnt_type[tray_joint_id] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(f"Joint {_BALL_TRAY_TRAY_JOINT!r} must be a free joint")

        tray_qpos_addr = int(model.jnt_qposadr[tray_joint_id])
        tray_pos = np.asarray(
            data.qpos[tray_qpos_addr : tray_qpos_addr + 3],
            dtype=np.float64,
        ).copy()
        tray_pos[0] += float(rng.uniform(*_BALL_TRAY_POSITION_X_RANGE_M))
        tray_pos[1] += float(rng.uniform(*_BALL_TRAY_POSITION_Y_RANGE_M))
        tray_pos[2] += _BALL_TRAY_FLOOR_HALF_HEIGHT_M * (tray_scale - 1.0)
        tray_quat = np.asarray(
            data.qpos[tray_qpos_addr + 3 : tray_qpos_addr + 7],
            dtype=np.float64,
        ).copy()
        rot_world_from_tray = np.empty((3, 3), dtype=np.float64)
        mujoco.mju_quat2Mat(rot_world_from_tray.ravel(), tray_quat)
        tray_center = tray_pos + rot_world_from_tray @ np.asarray(
            model.site_pos[site_id],
            dtype=np.float64,
        )
        local_x = 0.0
        local_y = 0.0
        ball_radius_m = float(model.geom_size[self._ball_geom_id(model), 0])
        local_pos = np.array(
            [local_x, local_y, ball_radius_m + 0.001],
            dtype=np.float64,
        )
        ball_pos = tray_center + rot_world_from_tray @ local_pos
        ball_quat = [1.0, 0.0, 0.0, 0.0]
        linear_velocity = np.zeros(3, dtype=np.float64)
        angular_velocity = np.zeros(3, dtype=np.float64)
        balance_duration_s = sample_hold_duration_s(rng)
        states = {
            _BALL_TRAY_TRAY_JOINT: {
                "pos": tray_pos.tolist(),
                "quat": tray_quat.tolist(),
            },
            _BALL_TRAY_BALL_JOINT: {
                "pos": ball_pos.tolist(),
                "quat": ball_quat,
            },
        }
        self._apply_states(model, data, states)
        self._apply_free_joint_velocity(
            model,
            data,
            _BALL_TRAY_TRAY_JOINT,
            np.zeros(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
        )
        self._apply_free_joint_velocity(
            model,
            data,
            _BALL_TRAY_BALL_JOINT,
            linear_velocity,
            angular_velocity,
        )
        mujoco.mj_forward(model, data)

        state = RandomizationState(
            seed=seed or 0,
            object_states=states,
            scale_states={
                _BALL_TRAY_TRAY_JOINT: tray_scale,
                _BALL_TRAY_BALL_JOINT: ball_scale,
            },
            metadata={
                "prompt": format_hold_prompt(balance_duration_s),
                "prompt_type": "ball_tray_balancing",
                "ball_body": _BALL_TRAY_BALL_BODY,
                "ball_joint": _BALL_TRAY_BALL_JOINT,
                "tray_body": _BALL_TRAY_BODY,
                "tray_joint": _BALL_TRAY_TRAY_JOINT,
                "tray_center_site": _BALL_TRAY_CENTER_SITE,
                "ball_radius_m": ball_radius_m,
                "usable_half_extents_m": [extent * tray_scale for extent in _BALL_TRAY_USABLE_HALF_EXTENTS_M],
                "tray_scale": tray_scale,
                "ball_scale": ball_scale,
                "large_ball": ball_scale >= _BALL_TRAY_LARGE_BALL_SCALE,
                "ball_size_mode": (
                    "focused_mixture"
                    if reset_request.mixture is not None
                    else "uniform"
                    if reset_request.ball_scale_range is not None
                    else "legacy_mixture"
                ),
                "ball_physics": self._physics_metadata(model, ratio, physics),
                "tray_rgba": tray_rgba,
                "ball_rgba": ball_rgba,
                "scale_range": list(_BALL_TRAY_SCALE_RANGE),
                "tray_position": tray_pos.tolist(),
                "tray_position_x_range_m": list(_BALL_TRAY_POSITION_X_RANGE_M),
                "tray_position_y_range_m": list(_BALL_TRAY_POSITION_Y_RANGE_M),
                "spawn_local_pos": local_pos.tolist(),
                "ball_linear_velocity": linear_velocity.tolist(),
                "ball_angular_velocity": angular_velocity.tolist(),
                "balance_duration_s": balance_duration_s,
                "hold_duration_s": balance_duration_s,
                "hold_window_s": list(HOLD_WINDOW_S),
                "hold_duration_range_s": list(_BALL_TRAY_COUNTDOWN_DURATION_RANGE_S),
                "balance_duration_range_s": list(_BALL_TRAY_COUNTDOWN_DURATION_RANGE_S),
            },
        )
        if tray_physics is not None:
            state.metadata["tray_physics"] = tray_physics
        if reset_request.mixture is not None:
            state.metadata["ball_sampling"] = asdict(reset_request)
            state.metadata["ball_mixture"] = {
                "revision": reset_request.mixture.revision,
                "cohort": cohort,
                "probabilities": list(_MIXTURE_PROBABILITIES),
                "base_radius_m": base_radius,
                "friction_cohort": friction_cohort,
                "sliding_friction": friction,
                "friction_calibration": _MIXTURE_FRICTION_CALIBRATION,
            }
            if reset_request.mixture.revision == _COLOR_PROFILE_REVISION:
                state.metadata["ball_mixture"]["color_profile"] = _color_profile(tray_rgba, ball_rgba)
        elif reset_request != BallTrayResetRequest():
            state.metadata["ball_sampling"] = {
                "large_ball_probability": reset_request.large_ball_probability,
                "ball_color_mode": reset_request.ball_color_mode,
            }
            if reset_request.ball_scale_range is not None:
                state.metadata["ball_sampling"]["ball_scale_range"] = list(reset_request.ball_scale_range)
            if physics is not None:
                state.metadata["ball_sampling"]["physics"] = asdict(physics)
        return state

    def _validate_mixture(
        self, model: Any, state: RandomizationState, mixture: BallTrayMixtureRequest
    ) -> BallTrayPhysicsRequest:
        record = state.metadata.get("ball_mixture")
        expected_fields = {
            "revision",
            "cohort",
            "probabilities",
            "base_radius_m",
            "friction_cohort",
            "sliding_friction",
            "friction_calibration",
        }
        if mixture.revision == _COLOR_PROFILE_REVISION:
            expected_fields.add("color_profile")
        if not isinstance(record, dict) or set(record) != expected_fields:
            raise ValueError("Mixture replay requires complete cohort metadata.")
        cohort = record["cohort"]
        friction_cohort = record["friction_cohort"]
        base_radius = float(self._scale_baseline_for(model)["ball"]["geom_size"][0, 0])
        if (
            type(cohort) is not str
            or cohort not in _MIXTURE_COHORTS
            or record["revision"] != mixture.revision
            or record["probabilities"] != list(_MIXTURE_PROBABILITIES)
            or record["base_radius_m"] != base_radius
            or record["friction_calibration"] != _MIXTURE_FRICTION_CALIBRATION
            or type(friction_cohort) is not str
            or friction_cohort not in ("main", "lower")
            or (mixture.lower_probability == 0 and friction_cohort == "lower")
            or (mixture.lower_probability == 1 and friction_cohort == "main")
        ):
            raise ValueError("Recorded mixture identity differs from its sampling contract.")
        contact = state.metadata["ball_physics"]["ball_floor_contact"]
        if (
            not isinstance(contact, dict)
            or not isinstance(contact.get("friction"), list)
            or len(contact["friction"]) != 5
            or type(record["sliding_friction"]) not in (int, float)
            or not math.isfinite(record["sliding_friction"])
            or record["sliding_friction"] != contact["friction"][0]
        ):
            raise ValueError("Recorded mixture sliding friction differs from its physical contact.")
        low, high = _mixture_scale_range(mixture, cohort, base_radius)
        if not low <= state.scale_states[_BALL_TRAY_BALL_JOINT] <= high:
            raise ValueError("Recorded mixture ball size is outside its component bounds.")
        tray, ball = state.metadata.get("tray_rgba"), state.metadata.get("ball_rgba")
        for rgba in (tray, ball):
            if (
                not isinstance(rgba, list)
                or len(rgba) != 4
                or rgba[3] != 1.0
                or any(type(x) not in (int, float) or not math.isfinite(x) or not 0 <= x <= 1 for x in rgba)
            ):
                raise ValueError("Invalid recorded mixture color.")
        if mixture.revision == _COLOR_PROFILE_REVISION:
            if json.dumps(record["color_profile"], sort_keys=True, allow_nan=False) != json.dumps(
                _color_profile(tray, ball), sort_keys=True, allow_nan=False
            ):
                raise ValueError("Recorded color profile differs from its revision, bounds or exact RGBA.")
        if cohort == "varied":
            if (
                tuple(tray[:3]) not in _BALL_TRAY_FINISHES
                or tuple(ball[:3]) not in _BALL_COLORS
                or np.linalg.norm(np.subtract(ball[:3], tray[:3])) < _BALL_TRAY_MIN_COLOR_DISTANCE
            ):
                raise ValueError("Recorded varied component colors violate its palette or contrast.")
        elif cohort == "pickleball" and mixture.revision == _COLOR_PROFILE_REVISION:
            hue, saturation, value = rgb_to_hsv(*ball[:3])
            green = all(
                low - 1e-12 <= component <= high + 1e-12
                for component, (low, high) in zip(
                    (hue * 360, saturation, value), _PICKLEBALL_GREEN_HSV_BOUNDS, strict=True
                )
            )
            if (
                tray != [*_BALL_TRAY_FINISHES[0], 1.0]
                or (not green and tuple(ball[:3]) not in _PICKLEBALL_NON_GREEN_COLORS)
                or np.linalg.norm(np.subtract(ball[:3], tray[:3])) < _BALL_TRAY_MIN_COLOR_DISTANCE
            ):
                raise ValueError("Recorded pickleball color violates its HSV bounds, palette or contrast.")
        elif tray != [*_BALL_TRAY_FINISHES[0], 1.0] or ball != [*_BALL_COLORS[4 if cohort == "pingpong" else 3], 1.0]:
            raise ValueError("Recorded focus component must use its fixed ball color and blue tray.")
        return mixture.physics_for(cohort, friction_cohort)

    def _validate_scene(self, model: Any, state: RandomizationState) -> None:
        physics = state.metadata.get("ball_physics")
        if not isinstance(physics, dict) or physics.get("revision") != BALL_TRAY_PHYSICS_REVISION:
            raise ValueError(
                "Ball replay requires recorded ball-tray-physical-v1 physics; legacy inertia is incompatible."
            )
        if set(physics) != {
            "revision",
            "mass_kg",
            "radius_m",
            "inertia_ratio",
            "inertia_kg_m2",
            "ball_geom_friction",
            "ball_floor_contact",
            "sampling",
        }:
            raise ValueError("Incomplete or unknown recorded ball physics fields.")
        for name in ("mass_kg", "inertia_ratio", "radius_m"):
            value = physics.get(name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid recorded ball physics {name}.")
        if physics["inertia_ratio"] > 2 / 3:
            raise ValueError("Recorded isotropic ball inertia ratio exceeds 2/3.")
        for joint in (_BALL_TRAY_TRAY_JOINT, _BALL_TRAY_BALL_JOINT):
            scale = state.scale_states.get(joint)
            if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
                raise ValueError(f"Invalid recorded scale for {joint}.")
        baseline = self._scale_baseline_for(model)["ball"]
        scale = state.scale_states[_BALL_TRAY_BALL_JOINT]
        request = BallTrayResetRequest.from_value(state.metadata.get("ball_sampling"))
        tray_request = None if request.mixture is None else request.mixture.tray_print
        if tray_request is None:
            if "tray_physics" in state.metadata:
                raise ValueError("Recorded tray physics requires an explicit tray_print request.")
        else:
            saved_tray = state.metadata.get("tray_physics")
            if not isinstance(saved_tray, dict):
                raise ValueError("Tray print replay requires recorded tray physics.")
            expected_tray = _tray_print_properties(
                tray_request,
                saved_tray.get("density_kg_m3"),
                saved_tray.get("infill_fraction"),
                state.scale_states[_BALL_TRAY_TRAY_JOINT],
            )
            if json.dumps(saved_tray, sort_keys=True, allow_nan=False) != json.dumps(
                expected_tray, sort_keys=True, allow_nan=False
            ):
                raise ValueError("Recorded tray print physics differs from its profile or sampled moments.")
        mode = (
            "focused_mixture"
            if request.mixture is not None
            else "uniform"
            if request.ball_scale_range is not None
            else "legacy_mixture"
        )
        if state.metadata.get("ball_size_mode") != mode or state.metadata.get("ball_scale") != scale:
            raise ValueError("Recorded ball size mode or scale is inconsistent.")
        if (
            request.ball_scale_range is not None
            and not request.ball_scale_range[0] <= scale <= request.ball_scale_range[1]
        ):
            raise ValueError("Recorded ball scale is outside its sampling interval.")
        radius = float(baseline["geom_size"][0, 0]) * scale
        if physics["radius_m"] != radius or state.metadata.get("ball_radius_m") != radius:
            raise ValueError("Recorded ball radius differs from the scaled model.")
        request_physics = request.physics
        if request.mixture is not None:
            request_physics = self._validate_mixture(model, state, request.mixture)
        elif "ball_mixture" in state.metadata:
            raise ValueError("Recorded cohort metadata requires a mixture request.")
        expected_inertia = physics["inertia_ratio"] * physics["mass_kg"] * radius**2
        inertia = physics.get("inertia_kg_m2")
        if (
            not isinstance(inertia, list)
            or len(inertia) != 3
            or any(type(x) not in (int, float) or not math.isfinite(x) or x != expected_inertia for x in inertia)
        ):
            raise ValueError("Recorded ball inertia does not equal k*m*r^2 on all three axes.")
        current = self._ball_floor_contact(model)
        saved = physics.get("ball_floor_contact")
        if (current is None) != (saved is None):
            raise ValueError("Recorded ball-floor contact topology differs from the model.")
        if current is not None:
            if not isinstance(saved, dict) or set(saved) != set(current):
                raise ValueError("Invalid recorded ball-floor contact parameters.")
            for name in current.keys() - {"friction", "effective_friction"}:
                if current[name] != saved[name]:
                    raise ValueError(f"Recorded ball-floor {name} differs from the model.")
            values = saved["friction"]
            if (
                not isinstance(values, list)
                or len(values) != 5
                or any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in values)
                or values[0] != values[1]
                or values[2:] != current["friction"][2:]
            ):
                raise ValueError("Invalid recorded ball-floor friction.")
            if saved["effective_friction"] != np.maximum(values, mujoco.mjMINMU).tolist():
                raise ValueError("Recorded effective ball-floor friction differs from MuJoCo's friction floor.")
        if physics.get("ball_geom_friction") != model.geom_friction[self._ball_geom_id(model)].tolist():
            raise ValueError("Recorded ball geom friction differs from the model.")
        sampling = physics.get("sampling")
        if sampling is None:
            if request_physics is not None:
                raise ValueError("Recorded ball sampling request omits its physics values.")
            if physics["inertia_ratio"] != 0.4 or physics["mass_kg"] != baseline["body_mass"] * scale**3:
                raise ValueError("Recorded legacy ball physics differs from density-preserving scaling.")
            if (
                saved is not None
                and saved["friction"] != self._scale_baseline_for(model)["ball_floor_contact"]["friction"]
            ):
                raise ValueError("Recorded default ball-floor friction differs from the model baseline.")
        else:
            physics_request = BallTrayPhysicsRequest.from_value(sampling)
            if request_physics != physics_request:
                raise ValueError("Recorded ball physics sampling requests disagree.")
            if saved is None:
                raise ValueError("Sampled physics requires a recorded ball-floor contact pair.")
            for value, interval in (
                (physics["mass_kg"], physics_request.mass_kg_range),
                (physics["inertia_ratio"], physics_request.inertia_ratio_range),
                (saved["friction"][0], physics_request.sliding_friction_range),
            ):
                if not interval[0] <= value <= interval[1]:
                    raise ValueError("Recorded ball physics is outside its sampling interval.")

    def _restore_scene(self, model: Any, data: Any, state: RandomizationState) -> RandomizationState:
        self._validate_scene(model, state)
        physics = state.metadata["ball_physics"]
        contact = physics["ball_floor_contact"]
        self._apply_runtime_scales(
            model,
            data,
            float(state.scale_states.get(_BALL_TRAY_TRAY_JOINT, 1.0)),
            float(state.scale_states.get(_BALL_TRAY_BALL_JOINT, 1.0)),
            mass_kg=physics["mass_kg"],
            inertia_ratio=physics["inertia_ratio"],
            sliding_friction=None if contact is None else contact["friction"][0],
            tray_physics=state.metadata.get("tray_physics"),
        )
        self._apply_colors(
            model,
            state.metadata.get("tray_rgba", [*_BALL_TRAY_FINISHES[0], 1.0]),
            state.metadata.get("ball_rgba", [*_BALL_COLORS[0], 1.0]),
        )
        self._apply_states(model, data, state.object_states)
        linear_velocity = np.asarray(
            state.metadata.get("ball_linear_velocity", [0.0, 0.0, 0.0]),
            dtype=np.float64,
        )
        angular_velocity = np.asarray(
            state.metadata.get("ball_angular_velocity", [0.0, 0.0, 0.0]),
            dtype=np.float64,
        )
        self._apply_free_joint_velocity(
            model,
            data,
            _BALL_TRAY_TRAY_JOINT,
            np.zeros(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
        )
        self._apply_free_joint_velocity(
            model,
            data,
            _BALL_TRAY_BALL_JOINT,
            linear_velocity,
            angular_velocity,
        )
        mujoco.mj_forward(model, data)
        return state

    def _apply_runtime_scales(
        self,
        model: Any,
        data: Any,
        tray_scale: float,
        ball_scale: float,
        *,
        mass_kg: float | None = None,
        inertia_ratio: float = 0.4,
        sliding_friction: float | None = None,
        tray_physics: dict[str, Any] | None = None,
    ) -> None:
        baseline = self._scale_baseline_for(model)
        self._ball_floor_contact(model)
        self._ball_geom_id(model)
        radius = float(baseline["ball"]["geom_size"][0, 0]) * ball_scale
        mass = baseline["ball"]["body_mass"] * ball_scale**3 if mass_kg is None else mass_kg
        inertia = inertia_ratio * mass * radius**2
        if not all(math.isfinite(x) and x > 0 for x in (radius, mass, inertia)):
            raise ValueError("Scaled ball radius, mass and inertia must be positive and finite.")
        self._scale_body_from_baseline(model, baseline["tray"], tray_scale)
        self._scale_body_from_baseline(model, baseline["ball"], ball_scale)
        if tray_physics is not None:
            tray = baseline["tray"]["body_id"]
            model.body_mass[tray] = tray_physics["mass_kg"]
            model.body_ipos[tray] = tray_physics["com_m"]
            model.body_inertia[tray] = tray_physics["inertia_kg_m2"]
            model.body_iquat[tray] = tray_physics["inertial_quaternion_wxyz"]
        ball = baseline["ball"]["body_id"]
        model.body_mass[ball] = mass
        # The robot's compiler clamp must not define the small ball's inertia.
        model.body_inertia[ball] = inertia
        pair = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_PAIR, _BALL_FLOOR_PAIR)
        if pair >= 0:
            model.pair_friction[pair, :2] = (
                baseline["ball_floor_contact"]["friction"][:2] if sliding_friction is None else sliding_friction
            )
        mujoco.mj_setConst(model, data)
        self._physics_model = model

    @staticmethod
    def _ball_geom_id(model: Any) -> int:
        body = model.body(_BALL_TRAY_BALL_BODY).id
        geoms = np.flatnonzero(model.geom_bodyid == body)
        if len(geoms) != 1 or model.geom_type[geoms[0]] != mujoco.mjtGeom.mjGEOM_SPHERE:
            raise ValueError("Ball physics requires one centered spherical ball geom.")
        geom = int(geoms[0])
        if np.any(model.geom_pos[geom]) or np.any(model.body_ipos[body]):
            raise ValueError("Ball geom and center of mass must coincide with the body origin.")
        return geom

    @classmethod
    def _ball_floor_contact(cls, model: Any) -> dict[str, Any] | None:
        if model.opt.enableflags & mujoco.mjtEnableBit.mjENBL_OVERRIDE:
            raise ValueError("Ball physics does not support global contact overrides.")
        pair = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_PAIR, _BALL_FLOOR_PAIR)
        if pair < 0:
            return None
        ball = cls._ball_geom_id(model)
        floor = model.geom("ball_tray_floor_collision").id
        if {int(model.pair_geom1[pair]), int(model.pair_geom2[pair])} != {ball, floor}:
            raise ValueError("Named ball-floor pair refers to different geoms.")
        matching = ((model.pair_geom1 == ball) & (model.pair_geom2 == floor)) | (
            (model.pair_geom1 == floor) & (model.pair_geom2 == ball)
        )
        if np.count_nonzero(matching) != 1:
            raise ValueError("Ball-floor physics requires exactly one explicit pair for these geoms.")
        return {
            "name": _BALL_FLOOR_PAIR,
            "dim": int(model.pair_dim[pair]),
            "friction": model.pair_friction[pair].tolist(),
            "effective_friction": np.maximum(model.pair_friction[pair], mujoco.mjMINMU).tolist(),
            "solref": model.pair_solref[pair].tolist(),
            "solreffriction": model.pair_solreffriction[pair].tolist(),
            "solimp": model.pair_solimp[pair].tolist(),
            "margin": float(model.pair_margin[pair]),
            "gap": float(model.pair_gap[pair]),
        }

    def _physics_metadata(self, model: Any, ratio: float, sampling: BallTrayPhysicsRequest | None) -> dict[str, Any]:
        geom = self._ball_geom_id(model)
        body = int(model.geom_bodyid[geom])
        return {
            "revision": BALL_TRAY_PHYSICS_REVISION,
            "mass_kg": float(model.body_mass[body]),
            "radius_m": float(model.geom_size[geom, 0]),
            "inertia_ratio": ratio,
            "inertia_kg_m2": model.body_inertia[body].tolist(),
            "ball_geom_friction": model.geom_friction[geom].tolist(),
            "ball_floor_contact": self._ball_floor_contact(model),
            "sampling": None if sampling is None else asdict(sampling),
        }

    @staticmethod
    def _apply_colors(model: Any, tray_rgba: list[float], ball_rgba: list[float]) -> None:
        handle_rgba = [*(np.asarray(tray_rgba[:3]) * _BALL_TRAY_HANDLE_SHADE), tray_rgba[3]]
        for name, rgba in (
            (_BALL_TRAY_MATERIAL, tray_rgba),
            (_BALL_TRAY_HANDLE_MATERIAL, handle_rgba),
            (_BALL_TRAY_BALL_MATERIAL, ball_rgba),
        ):
            material_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, name)
            if material_id < 0:
                raise ValueError(f"Material {name!r} not found in model")
            model.mat_rgba[material_id] = rgba

    def _scale_baseline_for(self, model: Any) -> dict[str, Any]:
        if self._scale_model is model and self._scale_baseline is not None:
            return self._scale_baseline

        self._scale_model = model
        self._scale_baseline = {
            "tray": self._capture_body_scale_baseline(model, _BALL_TRAY_BODY),
            "ball": self._capture_body_scale_baseline(model, _BALL_TRAY_BALL_BODY),
            "ball_floor_contact": self._ball_floor_contact(model),
        }
        return self._scale_baseline

    @staticmethod
    def _capture_body_scale_baseline(model: Any, body_name: str) -> dict[str, Any]:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id < 0:
            raise ValueError(f"Body {body_name!r} not found in model")
        geom_ids = np.flatnonzero(np.asarray(model.geom_bodyid) == body_id)
        site_ids = np.flatnonzero(np.asarray(model.site_bodyid) == body_id)
        return {
            "body_id": body_id,
            "geom_ids": geom_ids,
            "site_ids": site_ids,
            "geom_pos": np.asarray(model.geom_pos[geom_ids], dtype=np.float64).copy(),
            "geom_size": np.asarray(model.geom_size[geom_ids], dtype=np.float64).copy(),
            "geom_rbound": np.asarray(model.geom_rbound[geom_ids], dtype=np.float64).copy(),
            "geom_aabb": np.asarray(model.geom_aabb[geom_ids], dtype=np.float64).copy(),
            "site_pos": np.asarray(model.site_pos[site_ids], dtype=np.float64).copy(),
            "site_size": np.asarray(model.site_size[site_ids], dtype=np.float64).copy(),
            "body_ipos": np.asarray(model.body_ipos[body_id], dtype=np.float64).copy(),
            "body_iquat": np.asarray(model.body_iquat[body_id], dtype=np.float64).copy(),
            "body_mass": float(model.body_mass[body_id]),
            "body_inertia": np.asarray(
                model.body_inertia[body_id],
                dtype=np.float64,
            ).copy(),
        }

    @staticmethod
    def _scale_body_from_baseline(
        model: Any,
        baseline: dict[str, Any],
        scale: float,
    ) -> None:
        body_id = int(baseline["body_id"])
        geom_ids = baseline["geom_ids"]
        site_ids = baseline["site_ids"]
        model.geom_pos[geom_ids] = baseline["geom_pos"] * scale
        model.geom_size[geom_ids] = baseline["geom_size"] * scale
        model.geom_rbound[geom_ids] = baseline["geom_rbound"] * scale
        model.geom_aabb[geom_ids] = baseline["geom_aabb"] * scale
        model.site_pos[site_ids] = baseline["site_pos"] * scale
        model.site_size[site_ids] = baseline["site_size"] * scale
        model.body_ipos[body_id] = baseline["body_ipos"] * scale
        model.body_iquat[body_id] = baseline["body_iquat"]
        model.body_mass[body_id] = baseline["body_mass"] * scale**3
        model.body_inertia[body_id] = baseline["body_inertia"] * scale**5

    @staticmethod
    def _apply_free_joint_velocity(
        model: Any,
        data: Any,
        joint_name: str,
        linear_velocity: np.ndarray,
        angular_velocity: np.ndarray,
    ) -> None:
        joint_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            joint_name,
        )
        if joint_id < 0:
            return
        dof_adr = int(model.jnt_dofadr[joint_id])
        data.qvel[dof_adr : dof_adr + 3] = linear_velocity
        data.qvel[dof_adr + 3 : dof_adr + 6] = angular_velocity

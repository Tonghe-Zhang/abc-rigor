"""Reset request models and task-local sampling exceptions."""

from __future__ import annotations

import math
from dataclasses import dataclass
from dataclasses import fields as _fields
from typing import Any, Literal

_NUTS_BOLTS_MAX_OBJECTS_PER_TYPE = 20
_LEGO_MAX_BLOCKS_PER_COLOR = 9


def _ball_tray_interval(value: Any, name: str, *, allow_zero: bool = False) -> tuple[float, float]:
    if (
        not isinstance(value, (tuple, list))
        or len(value) != 2
        or any(type(x) not in (int, float) or not math.isfinite(x) for x in value)
        or value[0] > value[1]
        or (value[0] < 0 if allow_zero else value[0] <= 0)
    ):
        domain = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} must be an ordered pair of finite {domain} numbers.")
    return tuple(map(float, value))


@dataclass(frozen=True)
class BallTrayPhysicsRequest:
    """Independent ball mass, isotropic inertia ratio, and ball-floor sliding friction."""

    mass_kg_range: tuple[float, float]
    sliding_friction_range: tuple[float, float]
    inertia_ratio_range: tuple[float, float] = (0.4, 2 / 3)
    sliding_friction_distribution: str = "log_uniform"

    def __post_init__(self) -> None:
        for name in ("mass_kg_range", "sliding_friction_range", "inertia_ratio_range"):
            interval = _ball_tray_interval(getattr(self, name), name, allow_zero=name == "sliding_friction_range")
            object.__setattr__(self, name, interval)
        if self.inertia_ratio_range[1] > 2 / 3:
            raise ValueError("inertia_ratio_range must not exceed 2/3 for an isotropic ball.")
        if type(self.sliding_friction_distribution) is not str or self.sliding_friction_distribution not in (
            "uniform",
            "log_uniform",
        ):
            raise ValueError("sliding_friction_distribution must be 'uniform' or 'log_uniform'.")
        if self.sliding_friction_distribution == "log_uniform" and self.sliding_friction_range[0] <= 0:
            raise ValueError("log_uniform sliding friction requires a positive lower bound.")

    @classmethod
    def from_value(cls, value: Any) -> BallTrayPhysicsRequest:
        if isinstance(value, cls):
            return value
        if not isinstance(value, dict):
            raise TypeError("Ball tray physics must be a dict or BallTrayPhysicsRequest.")
        unknown = set(value) - {field.name for field in _fields(cls)}
        if unknown:
            raise ValueError(f"Unknown BallTrayPhysicsRequest fields: {sorted(unknown, key=str)}")
        return cls(**value)


@dataclass(frozen=True)
class BallTrayPrintRequest:
    """Homogenized shell/infill estimate; not an actual weighed or sliced print."""

    density_kg_m3_range: tuple[float, float] = (1178.0, 1302.0)
    infill_fraction_range: tuple[float, float] = (0.25, 0.40)
    profile_revision: Literal["bambu_h2d_pla_estimate_v1"] = "bambu_h2d_pla_estimate_v1"

    def __post_init__(self) -> None:
        if type(self.profile_revision) is not str or self.profile_revision != "bambu_h2d_pla_estimate_v1":
            raise ValueError("Unknown tray print revision.")
        object.__setattr__(
            self, "density_kg_m3_range", _ball_tray_interval(self.density_kg_m3_range, "density_kg_m3_range")
        )
        object.__setattr__(
            self,
            "infill_fraction_range",
            _ball_tray_interval(self.infill_fraction_range, "infill_fraction_range", allow_zero=True),
        )
        if self.infill_fraction_range[1] > 1:
            raise ValueError("infill_fraction_range must be within [0, 1].")

    @classmethod
    def from_value(cls, value: Any) -> BallTrayPrintRequest:
        if isinstance(value, cls):
            return value
        if not isinstance(value, dict):
            raise TypeError("Tray print must be a dict or BallTrayPrintRequest.")
        unknown = set(value) - {field.name for field in _fields(cls)}
        if unknown:
            raise ValueError(f"Unknown BallTrayPrintRequest fields: {sorted(unknown, key=str)}")
        return cls(**value)


@dataclass(frozen=True)
class BallTrayMixtureRequest:
    """Fixed 40/40/20 focus mixture with independent shell-ball mass bounds.

    Friction is a user-provided generic PLA estimate, not pair-calibrated.
    The single sliding coefficient does not model separate static/dynamic friction.
    """

    pingpong_diameter_m_range: tuple[float, float] = (0.04000, 0.04060)
    pingpong_mass_kg_range: tuple[float, float] = (0.00267, 0.00277)
    pickleball_diameter_m_range: tuple[float, float] = (0.0730, 0.0754888)
    pickleball_mass_kg_range: tuple[float, float] = (0.0221, 0.0265)
    varied_diameter_m_range: tuple[float, float] = (0.040, 0.120)
    varied_mass_kg_range: tuple[float, float] = (0.00267, 0.0265)
    inertia_ratio_range: tuple[float, float] = (0.60, 2 / 3)
    lower_probability: float = 0.2
    main_sliding_friction_range: tuple[float, float] = (0.2, 0.3)
    lower_sliding_friction_range: tuple[float, float] = (0.05, 0.2)
    revision: Literal["focused_40_40_20_v1", "focused_ball_profiles_v2"] = "focused_40_40_20_v1"
    tray_print: BallTrayPrintRequest | None = None

    def __post_init__(self) -> None:
        if type(self.revision) is not str or self.revision not in (
            "focused_40_40_20_v1",
            "focused_ball_profiles_v2",
        ):
            raise ValueError("Unknown ball-tray mixture revision.")
        if (
            type(self.lower_probability) not in (int, float)
            or not math.isfinite(self.lower_probability)
            or not 0 <= self.lower_probability <= 1
        ):
            raise ValueError("lower_probability must be a finite number in [0, 1].")
        for field in _fields(self):
            if field.name not in ("revision", "lower_probability", "tray_print"):
                object.__setattr__(self, field.name, _ball_tray_interval(getattr(self, field.name), field.name))
        if self.tray_print is not None:
            object.__setattr__(self, "tray_print", BallTrayPrintRequest.from_value(self.tray_print))
        if not 0.60 <= self.inertia_ratio_range[0] <= self.inertia_ratio_range[1] <= 2 / 3:
            raise ValueError("Mixture shell inertia_ratio_range must be within [0.60, 2/3].")

    def physics_for(self, cohort: str, friction_cohort: str = "main") -> BallTrayPhysicsRequest:
        if cohort not in ("pingpong", "pickleball", "varied"):
            raise ValueError(f"Unknown ball-tray mixture cohort: {cohort!r}.")
        if friction_cohort not in ("main", "lower"):
            raise ValueError(f"Unknown ball-tray friction cohort: {friction_cohort!r}.")
        return BallTrayPhysicsRequest(
            getattr(self, f"{cohort}_mass_kg_range"),
            getattr(self, f"{friction_cohort}_sliding_friction_range"),
            self.inertia_ratio_range,
            "uniform",
        )

    @classmethod
    def from_value(cls, value: Any) -> BallTrayMixtureRequest:
        if isinstance(value, cls):
            return value
        if not isinstance(value, dict):
            raise TypeError("Ball tray mixture must be a dict or BallTrayMixtureRequest.")
        unknown = set(value) - {field.name for field in _fields(cls)}
        if unknown:
            raise ValueError(f"Unknown BallTrayMixtureRequest fields: {sorted(unknown, key=str)}")
        return cls(**value)


@dataclass(frozen=True)
class BallTrayResetRequest:
    """Choose one size sampler, appearance, and optional independent ball physics."""

    large_ball_probability: float | None = 0.25
    ball_color_mode: str = "legacy"
    ball_scale_range: tuple[float, float] | None = None
    physics: BallTrayPhysicsRequest | None = None
    mixture: BallTrayMixtureRequest | None = None

    def __post_init__(self) -> None:
        probability = self.large_ball_probability
        if sum(value is not None for value in (probability, self.ball_scale_range, self.mixture)) != 1:
            raise ValueError("Exactly one of large_ball_probability, ball_scale_range and mixture must be specified.")
        if self.mixture is not None:
            object.__setattr__(self, "mixture", BallTrayMixtureRequest.from_value(self.mixture))
            if self.physics is not None or self.ball_color_mode != "legacy":
                raise ValueError("Mixture owns physics and colors; omit physics and leave ball_color_mode='legacy'.")
        if probability is not None and (
            type(probability) not in (int, float) or not 0 <= probability <= 1 or not math.isfinite(probability)
        ):
            raise ValueError("large_ball_probability must be a finite number in [0, 1].")
        if self.ball_scale_range is not None:
            object.__setattr__(self, "ball_scale_range", _ball_tray_interval(self.ball_scale_range, "ball_scale_range"))
        if self.physics is not None:
            object.__setattr__(self, "physics", BallTrayPhysicsRequest.from_value(self.physics))
        if type(self.ball_color_mode) is not str or self.ball_color_mode not in (
            "legacy",
            "varied",
        ):
            raise ValueError("ball_color_mode must be 'legacy' or 'varied'.")

    @classmethod
    def from_value(cls, value: Any | None) -> BallTrayResetRequest:
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if not isinstance(value, dict):
            raise TypeError("Ball tray reset request must be a dict or BallTrayResetRequest.")
        unknown = set(value) - {field.name for field in _fields(cls)}
        if unknown:
            raise ValueError(f"Unknown BallTrayResetRequest fields: {sorted(unknown, key=str)}")
        return cls(**value)


@dataclass(frozen=True)
class DishRackResetRequest:
    """Optional reset controls for the dishrack randomizer."""

    plate_variant: str | None = None
    plate_count: int | None = None
    dish_rack_variant: str | None = None
    cycle_plate: int = 0
    cycle_dish_rack: int = 0
    randomize_variants: bool | None = None
    randomize_scales: bool | None = None

    @classmethod
    def from_value(cls, value: Any | None) -> "DishRackResetRequest":
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if not isinstance(value, dict):
            raise TypeError(
                f"DishRack reset request must be a dict or DishRackResetRequest, got {type(value).__name__}"
            )

        def _optional_str(key: str) -> str | None:
            raw = value.get(key)
            if raw is None:
                return None
            return str(raw)

        def _int_value(key: str) -> int:
            raw = value.get(key, 0)
            if raw is None:
                return 0
            return int(raw)

        randomize_variants = value.get("randomize_variants")
        if randomize_variants is not None:
            randomize_variants = bool(randomize_variants)

        randomize_scales = value.get("randomize_scales")
        if randomize_scales is not None:
            randomize_scales = bool(randomize_scales)

        return cls(
            plate_variant=_optional_str("plate_variant"),
            plate_count=value.get("plate_count"),
            dish_rack_variant=_optional_str("dish_rack_variant"),
            cycle_plate=_int_value("cycle_plate"),
            cycle_dish_rack=_int_value("cycle_dish_rack"),
            randomize_variants=randomize_variants,
            randomize_scales=randomize_scales,
        )


@dataclass(frozen=True)
class MugResetRequest:
    """Optional reset controls for mug asset randomization tasks."""

    mug_variant: str | None = None
    mug_variants: tuple[str, ...] | None = None
    mug_variant_pool: tuple[str, ...] | None = None
    mug_variant_combos: tuple[tuple[str, ...], ...] | None = None
    mug_count: int | None = None
    cycle_mug: int = 0
    randomize_variants: bool | None = None
    randomize_scales: bool | None = None

    @classmethod
    def from_value(cls, value: Any | None) -> "MugResetRequest":
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if not isinstance(value, dict):
            raise TypeError(f"Mug reset request must be a dict or MugResetRequest, got {type(value).__name__}")

        raw_variant = value.get("mug_variant")
        raw_variants = value.get("mug_variants")
        if raw_variants is None:
            mug_variants = None
        elif isinstance(raw_variants, str):
            mug_variants = (raw_variants,)
        else:
            mug_variants = tuple(str(variant) for variant in raw_variants)

        raw_variant_pool = value.get("mug_variant_pool")
        if raw_variant_pool is None:
            mug_variant_pool = None
        elif isinstance(raw_variant_pool, str):
            mug_variant_pool = tuple(item.strip() for item in raw_variant_pool.split(",") if item.strip())
        else:
            mug_variant_pool = tuple(str(variant) for variant in raw_variant_pool)

        raw_variant_combos = value.get("mug_variant_combos")
        if raw_variant_combos is None:
            mug_variant_combos = None
        elif isinstance(raw_variant_combos, str):
            mug_variant_combos = tuple(
                tuple(item.strip() for item in combo.split(",") if item.strip())
                for combo in raw_variant_combos.split(";")
                if combo.strip()
            )
        else:
            combos: list[tuple[str, ...]] = []
            for raw_combo in raw_variant_combos:
                if isinstance(raw_combo, str):
                    combo = tuple(item.strip() for item in raw_combo.split(",") if item.strip())
                else:
                    combo = tuple(str(variant) for variant in raw_combo)
                combos.append(combo)
            mug_variant_combos = tuple(combos)

        raw_count = value.get("mug_count")
        raw_cycle = value.get("cycle_mug", 0)
        randomize_variants = value.get("randomize_variants")
        if randomize_variants is not None:
            randomize_variants = bool(randomize_variants)

        randomize_scales = value.get("randomize_scales")
        if randomize_scales is not None:
            randomize_scales = bool(randomize_scales)

        return cls(
            mug_variant=None if raw_variant is None else str(raw_variant),
            mug_variants=mug_variants,
            mug_variant_pool=mug_variant_pool,
            mug_variant_combos=mug_variant_combos,
            mug_count=None if raw_count is None else int(raw_count),
            cycle_mug=0 if raw_cycle is None else int(raw_cycle),
            randomize_variants=randomize_variants,
            randomize_scales=randomize_scales,
        )


@dataclass(frozen=True)
class WaterBottleResetRequest:
    """Optional reset controls for the RoboCasa water-bottle randomizer."""

    bottle_variant: str | None = None
    bottle_variants: tuple[str, ...] | None = None
    bottle_count: int | None = None
    cycle_bottle: int = 0
    randomize_variants: bool | None = None
    randomize_scales: bool | None = None

    @classmethod
    def from_value(cls, value: Any | None) -> "WaterBottleResetRequest":
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if not isinstance(value, dict):
            raise TypeError(
                f"WaterBottle reset request must be a dict or WaterBottleResetRequest, got {type(value).__name__}"
            )

        raw_variant = value.get("bottle_variant")
        raw_variants = value.get("bottle_variants")
        if raw_variants is None:
            bottle_variants = None
        elif isinstance(raw_variants, str):
            bottle_variants = (raw_variants,)
        else:
            bottle_variants = tuple(str(variant) for variant in raw_variants)

        randomize_variants = value.get("randomize_variants")
        if randomize_variants is not None:
            randomize_variants = bool(randomize_variants)

        randomize_scales = value.get("randomize_scales")
        if randomize_scales is not None:
            randomize_scales = bool(randomize_scales)

        raw_count = value.get("bottle_count")
        raw_cycle = value.get("cycle_bottle", 0)
        return cls(
            bottle_variant=None if raw_variant is None else str(raw_variant),
            bottle_variants=bottle_variants,
            bottle_count=None if raw_count is None else int(raw_count),
            cycle_bottle=0 if raw_cycle is None else int(raw_cycle),
            randomize_variants=randomize_variants,
            randomize_scales=randomize_scales,
        )


@dataclass(frozen=True)
class ChessResetRequest:
    """Optional reset controls for the chess setup randomizer."""

    scenario: str | None = None
    target_count: int | None = None
    color_mode: str | None = None
    tin_variant: str | None = None
    cycle_scenario: int = 0
    cycle_color_mode: int = 0
    cycle_tin: int = 0
    randomize_variants: bool | None = None
    randomize_scales: bool | None = None

    @classmethod
    def from_value(cls, value: Any | None) -> "ChessResetRequest":
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if not isinstance(value, dict):
            raise TypeError(f"Chess reset request must be a dict or ChessResetRequest, got {type(value).__name__}")

        scenario = value.get("scenario")
        color_mode = value.get("color_mode")
        tin_variant = value.get("tin_variant")
        target_count = value.get("target_count")
        raw_cycle_scenario = value.get("cycle_scenario", 0)
        raw_cycle_color_mode = value.get("cycle_color_mode", 0)
        raw_cycle_tin = value.get("cycle_tin", 0)
        randomize_variants = value.get("randomize_variants")
        if randomize_variants is not None:
            randomize_variants = bool(randomize_variants)
        randomize_scales = value.get("randomize_scales")
        if randomize_scales is not None:
            randomize_scales = bool(randomize_scales)

        return cls(
            scenario=None if scenario is None else str(scenario),
            target_count=None if target_count is None else int(target_count),
            color_mode=None if color_mode is None else str(color_mode),
            tin_variant=None if tin_variant is None else str(tin_variant),
            cycle_scenario=0 if raw_cycle_scenario is None else int(raw_cycle_scenario),
            cycle_color_mode=0 if raw_cycle_color_mode is None else int(raw_cycle_color_mode),
            cycle_tin=0 if raw_cycle_tin is None else int(raw_cycle_tin),
            randomize_variants=randomize_variants,
            randomize_scales=randomize_scales,
        )


@dataclass(frozen=True)
class SweepResetRequest:
    """Optional reset controls for the sweep randomizer."""

    trash_count: int | None = None
    randomize_scales: bool | None = None

    @classmethod
    def from_value(cls, value: Any | None) -> "SweepResetRequest":
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if not isinstance(value, dict):
            raise TypeError(f"Sweep reset request must be a dict or SweepResetRequest, got {type(value).__name__}")
        raw_trash_count = value.get("trash_count")
        randomize_scales = value.get("randomize_scales")
        if randomize_scales is not None:
            randomize_scales = bool(randomize_scales)
        return cls(
            trash_count=None if raw_trash_count is None else int(raw_trash_count),
            randomize_scales=randomize_scales,
        )


@dataclass(frozen=True)
class ConveyorPickResetRequest:
    """Optional reset controls for the conveyor randomizer: belt speed bounds in m/s."""

    belt_speed_min_m_s: float | None = None
    belt_speed_max_m_s: float | None = None

    @classmethod
    def from_value(cls, value: Any | None) -> "ConveyorPickResetRequest":
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if not isinstance(value, dict):
            raise TypeError(
                f"Conveyor reset request must be a dict or ConveyorPickResetRequest, got {type(value).__name__}"
            )
        unknown = set(value) - {"belt_speed_min_m_s", "belt_speed_max_m_s"}
        if unknown:
            raise ValueError(f"Conveyor reset request has unknown keys: {sorted(unknown)}")

        def _optional_float(key: str) -> float | None:
            raw = value.get(key)
            return None if raw is None else float(raw)

        return cls(
            belt_speed_min_m_s=_optional_float("belt_speed_min_m_s"),
            belt_speed_max_m_s=_optional_float("belt_speed_max_m_s"),
        )


@dataclass(frozen=True)
class SortingResetRequest:
    """Scene-style controls shared by the variable-count sorting randomizers."""

    bin_visual_style: str | None = None
    park_inactive: bool = False
    randomize_scales: bool = True

    @classmethod
    def from_value(cls, value: Any | None) -> "SortingResetRequest":
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if not isinstance(value, dict):
            raise TypeError(f"Sorting reset request must be a dict or {cls.__name__}.")
        unknown = set(value) - {field.name for field in _fields(cls)}
        if unknown:
            raise ValueError(f"Unknown {cls.__name__} fields: {sorted(unknown)}")
        return cls(**value)


@dataclass(frozen=True)
class NutsBoltsResetRequest(SortingResetRequest):
    """Optional exact active counts, bounded by the existing physical objects."""

    nut_count: int | None = None
    bolt_count: int | None = None

    def __post_init__(self) -> None:
        for name in ("nut_count", "bolt_count"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or not 1 <= value <= _NUTS_BOLTS_MAX_OBJECTS_PER_TYPE):
                raise ValueError(f"{name} must be an integer between 1 and {_NUTS_BOLTS_MAX_OBJECTS_PER_TYPE}.")


@dataclass(frozen=True)
class LegoBlocksResetRequest(SortingResetRequest):
    """Optional exact active count in each of the three existing LEGO colors."""

    blocks_per_color: int | None = None

    def __post_init__(self) -> None:
        value = self.blocks_per_color
        if value is not None and (type(value) is not int or not 1 <= value <= _LEGO_MAX_BLOCKS_PER_COLOR):
            raise ValueError(f"blocks_per_color must be an integer between 1 and {_LEGO_MAX_BLOCKS_PER_COLOR}.")


@dataclass(frozen=True)
class MultiDrawerSearchResetRequest:
    """Optional exact target count for the drawer search sequence."""

    target_count: int | None = None

    def __post_init__(self) -> None:
        if self.target_count is not None and (type(self.target_count) is not int or not 1 <= self.target_count <= 4):
            raise ValueError("target_count must be an integer between 1 and 4.")

    @classmethod
    def from_value(cls, value: Any | None) -> MultiDrawerSearchResetRequest:
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if not isinstance(value, dict):
            raise TypeError("Drawer reset request must be a dict or MultiDrawerSearchResetRequest.")
        return cls(**value)


class _SweepPlacementFailure(RuntimeError):
    """Internal signal that one sweep placement attempt should be retried."""


class _WaterBottlePlacementFailure(RuntimeError):
    """Internal signal that one water-bottle placement attempt should be retried."""


class _ChessPlacementFailure(RuntimeError):
    """Internal signal that one chess placement attempt should be retried."""


__all__ = [name for name in globals() if not name.startswith("__")]

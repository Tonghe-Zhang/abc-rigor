"""Versioned drawer material and slide presets for seeded resets and replay."""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass
from typing import Any
from weakref import WeakKeyDictionary

import mujoco
import numpy as np

from abc_sim.physics import PhysicsProfile, apply_physics_profile

REVISION = "drawer-properties-v1"

# These are calibration starting points, not measured material coefficients.
DRAWER_MATERIALS = {
    "wood": {
        "mass_scale": 1.0,
        "friction": 0.8,
        "rgba": [1.0, 1.0, 1.0, 1.0],
        "specular": 0.12,
        "shininess": 0.18,
        "textured": True,
    },
    "plastic": {
        "mass_scale": 0.7,
        "friction": 0.6,
        "rgba": [0.83, 0.85, 0.79, 1.0],
        "specular": 0.25,
        "shininess": 0.35,
        "textured": False,
    },
    "painted_metal": {
        "mass_scale": 1.5,
        "friction": 0.5,
        "rgba": [0.25, 0.38, 0.48, 1.0],
        "specular": 0.4,
        "shininess": 0.55,
        "textured": False,
    },
}
HANDLE_MATERIALS = {
    "wood": {
        "friction": 0.8,
        "rgba": [0.40, 0.25, 0.12, 1.0],
        "specular": 0.12,
        "shininess": 0.18,
    },
    "metal": {
        "friction": 0.5,
        "rgba": [0.7, 0.72, 0.75, 1.0],
        "specular": 0.8,
        "shininess": 0.8,
    },
    "rubber": {
        "friction": 1.2,
        "rgba": [0.08, 0.09, 0.10, 1.0],
        "specular": 0.05,
        "shininess": 0.05,
    },
}
SLIDE_PROFILES = {
    "light": {"frictionloss_N": 0.25, "damping_Ns_per_m": 2.0},
    "medium": {"frictionloss_N": 0.5, "damping_Ns_per_m": 3.5},
    "firm": {"frictionloss_N": 1.0, "damping_Ns_per_m": 5.0},
}


@dataclass(frozen=True)
class DrawerPropertiesCfg:
    """Select fixed presets or independent seeded draws.

    Attributes:
        drawer_material: Native, wood, plastic, painted_metal, or random.
        handle_material: Native, wood, metal, rubber, or random.
        slide_profile: Native, light, medium, firm, or random.
    """

    drawer_material: str = "native"
    handle_material: str = "native"
    slide_profile: str = "native"

    def __post_init__(self) -> None:
        for name, choices in (
            ("drawer_material", DRAWER_MATERIALS),
            ("handle_material", HANDLE_MATERIALS),
            ("slide_profile", SLIDE_PROFILES),
        ):
            value = getattr(self, name)
            if type(value) is not str or value not in ("native", "random", *choices):
                raise ValueError(f"Invalid drawer property {name}: {value!r}.")

    @classmethod
    def from_value(cls, value: Any) -> DrawerPropertiesCfg:
        if isinstance(value, cls):
            return value
        if not isinstance(value, dict):
            raise TypeError("drawer_properties must be a dict or DrawerPropertiesCfg.")
        return cls(**value)

    def sample(self, seed: int) -> dict[str, Any]:
        """Draw on a separate stream without changing objects, goals, or layout."""
        if type(seed) is not int or seed < 0:
            raise ValueError("Drawer properties require a nonnegative integer seed.")
        rng = np.random.default_rng(np.random.SeedSequence([seed, 0x44524157]))
        choices = {}
        for name, presets in (
            ("drawer_material", DRAWER_MATERIALS),
            ("handle_material", HANDLE_MATERIALS),
            ("slide_profile", SLIDE_PROFILES),
        ):
            selected = getattr(self, name)
            if selected == "random":
                selected = str(rng.choice(tuple(presets)))
            choices[name] = selected
        return _record(DrawerPropertiesCfg(**choices))


def _record(cfg: DrawerPropertiesCfg) -> dict[str, Any]:
    return copy.deepcopy(
        {
            "revision": REVISION,
            **asdict(cfg),
            "drawer_parameters": dict(DRAWER_MATERIALS[cfg.drawer_material])
            if cfg.drawer_material != "native"
            else None,
            "handle_parameters": dict(HANDLE_MATERIALS[cfg.handle_material])
            if cfg.handle_material != "native"
            else None,
            "slide_parameters": dict(SLIDE_PROFILES[cfg.slide_profile])
            if cfg.slide_profile != "native"
            else None,
        }
    )


def validate_properties(record: dict[str, Any]) -> DrawerPropertiesCfg:
    """Reject missing, edited, or unsupported physical replay settings."""
    cfg = DrawerPropertiesCfg(
        **{
            key: record[key]
            for key in ("drawer_material", "handle_material", "slide_profile")
        }
    )
    if "random" in asdict(cfg).values() or json.dumps(
        record, sort_keys=True, allow_nan=False
    ) != json.dumps(_record(cfg), sort_keys=True, allow_nan=False):
        raise ValueError(
            "Drawer property replay must contain resolved, unchanged v1 presets."
        )
    return cfg


class _NativeProperties:
    """Snapshot only owned model arrays before the first reset changes them."""

    def __init__(self, model: mujoco.MjModel, joint_names: tuple[str, ...]) -> None:
        joints = np.array([model.joint(name).id for name in joint_names])
        self.bodies = model.jnt_bodyid[joints].copy()
        self.dofs = model.jnt_dofadr[joints].copy()
        geoms = [
            index
            for index in range(model.ngeom)
            if (model.geom(index).name or "").startswith("drawer_stack_")
            and (model.geom_contype[index] or model.geom_conaffinity[index])
        ]
        self.handles = np.array(
            [index for index in geoms if "_handle_" in model.geom(index).name],
            dtype=int,
        )
        self.surfaces = np.array(
            [index for index in geoms if "_handle_" not in model.geom(index).name],
            dtype=int,
        )
        self.materials = np.array(
            [
                index
                for index in range(model.nmat)
                if model.material(index).name
                in ("short_cabinet_wood", "short_cabinet_handle")
            ],
            dtype=int,
        )
        self.arrays = {}
        for indices, fields in (
            (self.bodies, ("body_mass", "body_inertia")),
            (self.dofs, ("dof_damping", "dof_frictionloss")),
            (np.array(geoms, dtype=int), ("geom_friction", "geom_priority")),
            (
                self.materials,
                (
                    "mat_rgba",
                    "mat_texid",
                    "mat_specular",
                    "mat_shininess",
                    "mat_reflectance",
                ),
            ),
        ):
            for field in fields:
                self.arrays[field] = (
                    indices.copy(),
                    getattr(model, field)[indices].copy(),
                )

    def restore(self, model: mujoco.MjModel) -> None:
        for field, (indices, values) in self.arrays.items():
            getattr(model, field)[indices] = values


# Values hold array copies only; they must never retain the weak model key.
# A newly bound replay randomizer shares the same model's original parameters.
_NATIVE_PROPERTIES: WeakKeyDictionary = WeakKeyDictionary()


def bind_properties(model: mujoco.MjModel, joint_names: tuple[str, ...]) -> None:
    """Capture this compiled model's native values once, before any variants."""
    if model not in _NATIVE_PROPERTIES:
        _NATIVE_PROPERTIES[model] = _NativeProperties(model, joint_names)


def validate_model_properties(
    model: mujoco.MjModel, record: dict[str, Any] | None
) -> DrawerPropertiesCfg:
    """Check the selected assets and record before changing model or data."""
    cfg = DrawerPropertiesCfg() if record is None else validate_properties(record)
    baseline = _NATIVE_PROPERTIES[model]
    for selected, material, geoms in (
        (cfg.drawer_material, "short_cabinet_wood", baseline.surfaces),
        (cfg.handle_material, "short_cabinet_handle", baseline.handles),
    ):
        if selected != "native":
            model.material(material)
            if len(geoms) == 0:
                raise ValueError(
                    f"Material {material!r} requires matching collision geometry."
                )
    return cfg


def apply_properties(
    model: mujoco.MjModel,
    record: dict[str, Any] | None,
    profile: PhysicsProfile | None,
) -> None:
    """Restore native values, apply one resolved preset, then enforce the profile.

    An absent record explicitly denotes legacy native materials and joints.
    Drawer mass and diagonal inertia scale together; handle swaps change rigid
    surface appearance and grip, not separate handle mass or compliance.
    """
    cfg = validate_model_properties(model, record)
    baseline = _NATIVE_PROPERTIES[model]
    before_mass = model.body_mass[baseline.bodies].copy()
    baseline.restore(model)
    if cfg.drawer_material != "native":
        values = DRAWER_MATERIALS[cfg.drawer_material]
        model.body_mass[baseline.bodies] *= values["mass_scale"]
        model.body_inertia[baseline.bodies] *= values["mass_scale"]
        _material(model, "short_cabinet_wood", values)
        _contact(model, baseline.surfaces, values["friction"], priority=3)
    if cfg.handle_material != "native":
        values = HANDLE_MATERIALS[cfg.handle_material]
        _material(model, "short_cabinet_handle", values)
        _contact(model, baseline.handles, values["friction"], priority=4)
    if cfg.slide_profile != "native":
        values = SLIDE_PROFILES[cfg.slide_profile]
        model.dof_frictionloss[baseline.dofs] = values["frictionloss_N"]
        model.dof_damping[baseline.dofs] = values["damping_Ns_per_m"]
    apply_physics_profile(model, profile)
    if not np.array_equal(before_mass, model.body_mass[baseline.bodies]):
        # Use scratch data so recomputing derived inertia never moves the robot.
        mujoco.mj_setConst(model, mujoco.MjData(model))


def _material(model: mujoco.MjModel, name: str, values: dict[str, Any]) -> None:
    material = model.material(name).id
    model.mat_rgba[material] = values["rgba"]
    model.mat_specular[material] = values["specular"]
    model.mat_shininess[material] = values["shininess"]
    model.mat_reflectance[material] = 0
    if not values.get("textured", False):
        model.mat_texid[material] = -1


def _contact(
    model: mujoco.MjModel, geoms: np.ndarray, friction: float, priority: int
) -> None:
    if len(geoms) == 0:
        raise ValueError(
            "The selected drawer material requires matching collision geometry."
        )
    # The material's effective contact coefficient must win over robot defaults.
    model.geom_friction[geoms, 0] = friction
    model.geom_priority[geoms] = priority

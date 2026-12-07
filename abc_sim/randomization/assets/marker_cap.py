"""Procedural marker and hollow cap with a load-bearing shoulder stop."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from math import cos, pi, sin
from pathlib import Path

import mujoco
import numpy as np


@dataclass(frozen=True)
class MarkerCapDesign:
    """Compatible product dimensions in metres and masses in kilograms."""

    marker_length: float = 0.160
    barrel_radius: float = 0.011
    nose_radius: float = 0.006
    nib_radius: float = 0.0025
    insertion_depth: float = 0.026
    radial_clearance: float = 0.0012
    cap_length: float = 0.044
    wall_thickness: float = 0.003
    chamfer_depth: float = 0.0025
    chamfer_width: float = 0.001
    marker_mass: float = 0.032
    cap_mass: float = 0.010
    friction: float = 0.7
    barrel_sides: int = 0
    marker_color: tuple[float, float, float] = (0.10, 0.35, 0.68)
    cap_color: tuple[float, float, float] = (0.16, 0.18, 0.22)
    label_color: tuple[float, float, float] = (0.91, 0.90, 0.84)
    label_style: str = "checker"
    label_repeat: int = 7
    surface_finish: str = "satin"

    @property
    def bore_radius(self) -> float:
        return self.nose_radius + self.radial_clearance

    @property
    def cavity_depth(self) -> float:
        return self.cap_length - self.wall_thickness

    @property
    def cap_outer_radius(self) -> float:
        return self.bore_radius + self.chamfer_width + self.wall_thickness

    @property
    def nib_end_clearance(self) -> float:
        return self.cavity_depth - self.insertion_depth

    def validate(self) -> None:
        scalars = [
            self.marker_length,
            self.barrel_radius,
            self.nose_radius,
            self.nib_radius,
            self.insertion_depth,
            self.radial_clearance,
            self.cap_length,
            self.wall_thickness,
            self.chamfer_depth,
            self.chamfer_width,
            self.marker_mass,
            self.cap_mass,
            self.friction,
        ]
        if not np.isfinite(scalars).all() or min(scalars) <= 0:
            raise ValueError("Marker/cap dimensions, mass and friction must be finite and positive.")
        if not 0 < self.nib_radius < self.nose_radius < self.barrel_radius:
            raise ValueError("The rounded nib, collar and barrel must have increasing radii.")
        shoulder_radius = self.barrel_radius * (cos(pi / self.barrel_sides) if self.barrel_sides else 1)
        if shoulder_radius <= self.bore_radius + self.chamfer_width:
            raise ValueError("The shoulder must stop at the cap mouth before the nib reaches its end.")
        if self.nib_end_clearance < 0.005 or self.insertion_depth < 4 * self.nib_radius:
            raise ValueError("The seated nib needs positive blind-end clearance and a finite collar.")
        if self.marker_length <= 2 * self.insertion_depth:
            raise ValueError("The barrel must provide a graspable length behind the shoulder.")
        if self.chamfer_depth >= self.insertion_depth or self.barrel_sides not in (0, 6, 8):
            raise ValueError("Unsupported chamfer or barrel profile.")
        for color in (self.marker_color, self.cap_color, self.label_color):
            if len(color) != 3 or not np.isfinite(color).all() or not all(0 <= x <= 1 for x in color):
                raise ValueError("Product colors must be finite RGB triples in [0, 1].")
        if self.label_style not in ("plain", "stripe", "checker"):
            raise ValueError("Unknown marker label style.")
        if type(self.label_repeat) is not int or not 2 <= self.label_repeat <= 10:
            raise ValueError("Marker label repeat must be an integer from two through ten.")
        if self.surface_finish not in ("matte", "satin", "gloss"):
            raise ValueError("Unknown plastic surface finish.")

    def metadata(self) -> dict:
        return {
            **asdict(self),
            "bore_radius": self.bore_radius,
            "cavity_depth": self.cavity_depth,
            "cap_outer_radius": self.cap_outer_radius,
            "nib_end_clearance": self.nib_end_clearance,
            "axis": [0, 0, 1],
            "marker_body": "marker_body",
            "cap_body": "marker_cap",
            "shoulder_site": "marker_shoulder",
            "mouth_site": "cap_mouth",
        }


def sample_design(seed: int | None) -> MarkerCapDesign:
    """Sample one coherent, replayable marker/cap product family."""
    rng = np.random.default_rng(seed)
    radius = float(rng.uniform(0.010, 0.013))
    nose = radius * float(rng.uniform(0.48, 0.56))
    depth = float(rng.uniform(0.022, 0.032))
    wall = float(rng.uniform(0.0025, 0.0035))
    cap_length = float(max(rng.uniform(0.038, 0.055), depth + wall + 0.006))
    length = float(rng.uniform(0.140, 0.180))
    design = MarkerCapDesign(
        marker_length=length,
        barrel_radius=radius,
        nose_radius=nose,
        nib_radius=float(rng.uniform(0.002, 0.003)),
        insertion_depth=depth,
        radial_clearance=float(rng.uniform(0.0008, 0.0015)),
        cap_length=cap_length,
        wall_thickness=wall,
        marker_mass=float(0.032 * (radius / 0.011) ** 2 * length / 0.160 * rng.uniform(0.85, 1.15)),
        cap_mass=float(0.010 * cap_length / 0.044 * wall / 0.003 * rng.uniform(0.85, 1.15)),
        friction=float(rng.uniform(0.45, 0.95)),
        barrel_sides=int(rng.choice([0, 6, 8])),
        marker_color=tuple(float(x) for x in rng.uniform(0.08, 0.85, 3)),
        cap_color=tuple(float(x) for x in rng.uniform(0.08, 0.85, 3)),
        label_color=tuple(float(x) for x in rng.uniform(0.70, 0.95, 3)),
        label_style=str(rng.choice(("plain", "stripe", "checker"))),
        label_repeat=int(rng.integers(2, 11)),
        surface_finish=str(rng.choice(("matte", "satin", "gloss"))),
    )
    design.validate()
    return design


def design_from_metadata(values: dict) -> MarkerCapDesign:
    """Read the exact constructor fields from a recorded product definition."""
    names = set(MarkerCapDesign.__dataclass_fields__)
    if set(values) != names:
        raise ValueError("A marker-cap replay must contain exactly the product constructor fields.")
    design = MarkerCapDesign(**values)
    design.validate()
    return design


def _numbers(values) -> str:
    return " ".join(f"{float(value):.12g}" for value in values)


def _sector_vertices(design: MarkerCapDesign, index: int, count: int) -> list[tuple]:
    # Inner planar faces have the requested bore radius as their apothem.
    angles = [2 * pi * (index + j) / count for j in (0, 1)]
    correction = cos(pi / count)
    vertices = []
    for z, inner in [
        (0.0, design.bore_radius + design.chamfer_width),
        (design.chamfer_depth, design.bore_radius),
        (design.cavity_depth, design.bore_radius),
    ]:
        for radius in (inner / correction, design.cap_outer_radius / correction):
            vertices.extend((radius * cos(angle), radius * sin(angle), z) for angle in angles)
    return vertices


def build_marker_cap(design: MarkerCapDesign) -> tuple[list[ET.Element], list[ET.Element]]:
    """Return self-contained materials, convex collision meshes and free bodies."""
    design.validate()
    assets: list[ET.Element] = []
    shininess, specular = {"matte": (0.05, 0.10), "satin": (0.25, 0.30), "gloss": (0.70, 0.65)}[design.surface_finish]
    for name, color in [("marker_barrel", design.marker_color), ("marker_cap", design.cap_color)]:
        assets.append(
            ET.Element(
                "material", name=name, rgba=_numbers((*color, 1)), shininess=str(shininess), specular=str(specular)
            )
        )
    assets.append(
        ET.Element(
            "texture",
            name="marker_label_texture",
            type="2d",
            builtin="flat" if design.label_style == "plain" else "checker",
            width="64",
            height="1" if design.label_style == "stripe" else "64",
            rgb1=_numbers(design.label_color),
            rgb2="0.18 0.19 0.20",
        )
    )
    assets.append(
        ET.Element(
            "material",
            name="marker_label_material",
            texture="marker_label_texture",
            texrepeat=f"{design.label_repeat} 1",
            rgba="1 1 1 1",
            shininess=str(shininess),
            specular=str(specular),
        )
    )
    marker = ET.Element("body", name="marker_body", pos="0.60 -0.13 0.764", quat="0.707106781187 0 0.707106781187 0")
    cap = ET.Element("body", name="marker_cap", pos="0.56 0.13 0.766", quat="0.707106781187 0 0.707106781187 0")
    ET.SubElement(marker, "freejoint", name="marker_joint")
    ET.SubElement(cap, "freejoint", name="cap_joint")
    common = {
        "group": "3",
        "contype": "1",
        "conaffinity": "1",
        "condim": "4",
        "friction": _numbers((design.friction, 0.005, 0.0001)),
        "solref": "0.004 1",
        "solimp": "0.95 0.99 0.0005",
    }
    barrel_length = design.marker_length - design.insertion_depth
    collar_length = design.insertion_depth - 2 * design.nib_radius
    barrel_volume = pi * design.barrel_radius**2 * barrel_length
    collar_volume = pi * design.nose_radius**2 * collar_length
    nib_volume = 7 * pi * design.nib_radius**3 / 3
    volume = barrel_volume + collar_volume + nib_volume
    barrel = dict(
        name="marker_barrel_collision",
        pos=_numbers((0, 0, -barrel_length / 2)),
        material="marker_barrel",
        mass=str(design.marker_mass * barrel_volume / volume),
        **common,
    )
    if design.barrel_sides:
        vertices = [
            (
                design.barrel_radius * cos(2 * pi * i / design.barrel_sides),
                design.barrel_radius * sin(2 * pi * i / design.barrel_sides),
                z,
            )
            for z in (-barrel_length / 2, barrel_length / 2)
            for i in range(design.barrel_sides)
        ]
        assets.append(
            ET.Element("mesh", name="marker_barrel_mesh", vertex=_numbers(x for vertex in vertices for x in vertex))
        )
        ET.SubElement(marker, "geom", type="mesh", mesh="marker_barrel_mesh", **barrel)
    else:
        ET.SubElement(
            marker, "geom", type="cylinder", size=_numbers((design.barrel_radius, barrel_length / 2)), **barrel
        )
    ET.SubElement(
        marker,
        "geom",
        name="marker_collar_collision",
        type="cylinder",
        pos=_numbers((0, 0, collar_length / 2)),
        size=_numbers((design.nose_radius, collar_length / 2)),
        mass=str(design.marker_mass * collar_volume / volume),
        rgba="0.20 0.21 0.22 1",
        **common,
    )
    ET.SubElement(
        marker,
        "geom",
        name="marker_nib_collision",
        type="capsule",
        fromto=_numbers((0, 0, collar_length, 0, 0, design.insertion_depth - design.nib_radius)),
        size=str(design.nib_radius),
        mass=str(design.marker_mass * nib_volume / volume),
        rgba="0.05 0.05 0.06 1",
        **common,
    )
    ET.SubElement(
        marker,
        "geom",
        name="marker_label_visual",
        type="cylinder",
        pos=_numbers((0, 0, -barrel_length * 0.58)),
        size=_numbers((design.barrel_radius * 1.003, barrel_length * 0.18)),
        contype="0",
        conaffinity="0",
        mass="0",
        group="2",
        material="marker_label_material",
    )
    for name, z in [("marker_tip", design.insertion_depth), ("marker_shoulder", 0), ("marker_rear", -barrel_length)]:
        ET.SubElement(marker, "site", name=name, pos=_numbers((0, 0, z)), size="0.0006", rgba="0 0 0 0", group="5")
    count = 24
    for i in range(count):
        name = f"cap_wall_{i:02d}"
        vertices = _sector_vertices(design, i, count)
        assets.append(ET.Element("mesh", name=name, vertex=_numbers(x for vertex in vertices for x in vertex)))
        ET.SubElement(
            cap,
            "geom",
            name=name,
            type="mesh",
            mesh=name,
            mass=str(design.cap_mass * 0.85 / count),
            material="marker_cap",
            **common,
        )
    ET.SubElement(
        cap,
        "geom",
        name="cap_blind_end",
        type="cylinder",
        size=_numbers((design.cap_outer_radius / cos(pi / count), design.wall_thickness / 2)),
        pos=_numbers((0, 0, design.cavity_depth + design.wall_thickness / 2)),
        mass=str(design.cap_mass * 0.15),
        material="marker_cap",
        **common,
    )
    for name, z, size in [
        ("cap_mouth", 0, design.bore_radius),
        ("cap_inner_end", design.cavity_depth, 0.0006),
        ("cap_outer_end", design.cap_length, 0.0006),
    ]:
        ET.SubElement(cap, "site", name=name, pos=_numbers((0, 0, z)), size=str(size), rgba="0 0 0 0", group="5")
    for body in (marker, cap):
        for collider in list(body.findall("geom")):
            if collider.get("group") == "3":
                visual = ET.SubElement(body, "geom", **dict(collider.attrib))
                visual.set("name", collider.get("name") + "_visual")
                visual.set("group", "2")
                visual.set("contype", "0")
                visual.set("conaffinity", "0")
                visual.set("mass", "0")
    ET.SubElement(
        marker,
        "geom",
        name="marker_rear_plug_visual",
        type="cylinder",
        pos=_numbers((0, 0, -barrel_length + 0.002)),
        size=_numbers((design.barrel_radius * 1.005, 0.002)),
        contype="0",
        conaffinity="0",
        mass="0",
        group="2",
        rgba="0.08 0.08 0.09 1",
    )
    ET.SubElement(
        cap,
        "geom",
        name="cap_clip_visual",
        type="capsule",
        fromto=_numbers(
            (
                design.cap_outer_radius + 0.001,
                0,
                design.cap_length * 0.25,
                design.cap_outer_radius + 0.001,
                0,
                design.cap_length * 0.85,
            )
        ),
        size="0.0009",
        contype="0",
        conaffinity="0",
        mass="0",
        group="2",
        material="marker_cap",
    )
    return assets, [marker, cap]


def make_object_model_xml(design: MarkerCapDesign | None = None, timestep: float = 0.001) -> str:
    """Build a CPU contact-test scene without robot meshes or a renderer."""
    design = MarkerCapDesign() if design is None else design
    design.validate()
    root = ET.Element("mujoco", model="marker_cap_objects")
    ET.SubElement(root, "compiler", angle="radian")
    ET.SubElement(
        root, "option", timestep=str(timestep), integrator="implicitfast", iterations="100", tolerance="1e-10"
    )
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="1280", offheight="960")
    asset = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0.4 -0.4 1.5", dir="0 0 -1")
    ET.SubElement(
        world,
        "geom",
        name="table_plane",
        type="plane",
        pos="0 0 0.75",
        size="1 1 0.05",
        friction="0.7 0.005 0.0001",
        rgba="0.72 0.68 0.60 1",
    )
    assets, bodies = build_marker_cap(design)
    asset.extend(assets)
    world.extend(bodies)
    actuator = ET.SubElement(root, "actuator")
    for side, y in [("left", -0.5), ("right", 0.5)]:
        arm = ET.SubElement(world, "body", name=f"{side}_arm", mocap="true", pos=f"0 {y} 1.2")
        for finger, sign in [("left", -1), ("right", 1)]:
            body = ET.SubElement(arm, "body", name=f"{side}_link_{finger}_finger", pos=f"0 {sign * 0.03} 0")
            joint = f"{side}_{finger}_finger"
            ET.SubElement(
                body,
                "joint",
                name=joint,
                type="slide",
                axis=f"0 {-sign} 0",
                range="0 0.03",
                damping="5",
                armature="0.01",
            )
            ET.SubElement(
                body,
                "geom",
                name=f"{joint}_pad",
                type="box",
                size="0.012 0.004 0.012",
                mass="0.02",
                friction="1.2 0.005 0.0001",
                solref="0.004 1",
                rgba="0.25 0.25 0.25 1",
            )
            ET.SubElement(
                actuator, "position", name=joint, joint=joint, kp="400", ctrlrange="0 0.03", forcerange="-8 8"
            )
    return ET.tostring(root, encoding="unicode")


def scene_xml(design: MarkerCapDesign | None = None) -> str:
    """Generate the YAM scene while preserving the compiled station dynamics."""
    from ..core import _resolve_scene_xml_paths

    design = MarkerCapDesign() if design is None else design
    models = Path(__file__).resolve().parents[2] / "models"
    root = ET.parse(models / "yam_bimanual_empty.xml").getroot()
    station = mujoco.MjModel.from_xml_string(_resolve_scene_xml_paths(ET.tostring(root, encoding="unicode"), models))
    for body in root.findall(".//body"):
        body_id = station.body(body.attrib["name"]).id
        inertial = body.find("inertial")
        if inertial is not None:
            body.remove(inertial)
        ET.SubElement(
            body,
            "inertial",
            pos=_numbers(station.body_ipos[body_id]),
            quat=_numbers(station.body_iquat[body_id]),
            mass=str(station.body_mass[body_id]),
            diaginertia=_numbers(station.body_inertia[body_id]),
        )
    root.find("compiler").set("boundinertia", "0")
    root.set("model", "yam_marker_cap")
    assets, bodies = build_marker_cap(design)
    root.find("asset").extend(assets)
    root.find("worldbody").extend(bodies)
    root.find("./keyframe/key[@name='home']").attrib.pop("qpos", None)
    ET.indent(root)
    return ET.tostring(root, encoding="unicode") + "\n"

"""Structured commands and reproducible scenes for active note reading.

The plan is verifier-private. Only ``prompt`` and rendered pixels are policy
inputs. Camera/readability thresholds are provisional until render qualification.
"""

from __future__ import annotations

import copy
import itertools
from dataclasses import asdict, dataclass

import numpy as np

TABLE_Z = 0.75
NOTE_HALF = (0.050, 0.035)
TEXTURE_SHAPE = (256, 512)
NOTE_FONT_SIZE = 30
NOTE_GLYPH_HEIGHT = 20
NOTE_COLORS = ("blue", "yellow", "pink")
RGB = {
    "red": (0.85, 0.12, 0.10),
    "blue": (0.35, 0.65, 0.95),
    "green": (0.15, 0.65, 0.25),
    "yellow": (0.98, 0.88, 0.25),
    "pink": (0.98, 0.55, 0.75),
    "orange": (0.95, 0.50, 0.10),
    "purple": (0.55, 0.30, 0.80),
    "cyan": (0.15, 0.80, 0.85),
    "white": (0.92, 0.92, 0.92),
    "black": (0.12, 0.12, 0.12),
}
OBJECTS = ("red cube", "blue cylinder", "green ball", "yellow cube")
PAD_COLORS = ("orange", "purple", "cyan")
BIN_COLORS = ("white", "black")
REFERENCES = ("orange block", "white post")
# Native put-relative convention: front points toward the robot.
AXES = {"left": (0, 1), "right": (0, -1), "front": (-1, 0), "behind": (1, 0)}
RELATION_TEXT = {"left": "to the left of", "right": "to the right of", "front": "in front of", "behind": "behind"}
OBJECT_HALF_HEIGHT = 0.018


@dataclass(frozen=True)
class Command:
    """One physical goal shared by the printed sentence and verifier."""

    kind: str
    mover: int
    target: int
    relation: str = ""

    def __post_init__(self):
        if (
            self.kind not in ("bin", "pad", "relative")
            or type(self.mover) is not int
            or not 0 <= self.mover < len(OBJECTS)
        ):
            raise ValueError("Unknown sticky-note command or mover.")
        count = {"bin": len(BIN_COLORS), "pad": len(PAD_COLORS), "relative": len(REFERENCES)}[self.kind]
        if type(self.target) is not int or not 0 <= self.target < count:
            raise ValueError("Unknown sticky-note destination.")
        if (self.kind == "relative" and self.relation not in AXES) or (self.kind != "relative" and self.relation):
            raise ValueError("Relation must match the command family.")

    @property
    def text(self) -> str:
        mover = OBJECTS[self.mover]
        if self.kind == "bin":
            return f"Put the {mover} in the {BIN_COLORS[self.target]} bin."
        if self.kind == "pad":
            return f"Put the {mover} on the {PAD_COLORS[self.target]} pad."
        return f"Put the {mover} {RELATION_TEXT[self.relation]} the {REFERENCES[self.target]}."


def command_catalog() -> tuple[Command, ...]:
    return tuple(
        Command(kind, mover, target, relation)
        for mover in range(len(OBJECTS))
        for kind, count in (("bin", len(BIN_COLORS)), ("pad", len(PAD_COLORS)), ("relative", len(REFERENCES)))
        for target in range(count)
        for relation in (tuple(AXES) if kind == "relative" else ("",))
    )


def compositional_split(command: Command) -> str:
    """Reserve whole mover/destination/relation combinations, not paraphrases."""
    local_index = command_catalog().index(command) % 13
    heldout = {(command.mover * 3 + offset) % 13 for offset in (0, 5, 10)}
    return "heldout" if local_index in heldout else "train"


def goal_xy(command: Command, position: np.ndarray, plan: dict) -> bool:
    if command.kind in ("pad", "bin"):
        center = np.asarray(plan[f"{command.kind}_positions"][command.target])[:2]
        half = 0.038 if command.kind == "pad" else 0.046
        return bool(np.all(np.abs(position[:2] - center) <= half - 0.018))
    delta = position[:2] - np.asarray(plan["reference_positions"][command.target])[:2]
    axis = np.asarray(AXES[command.relation])
    along = float(delta @ axis)
    across = abs(float(delta @ np.array((-axis[1], axis[0]))))
    return 0.065 <= along <= 0.135 and across <= 0.030


def sample_plan(seed: int, request: dict | None = None) -> dict:
    """Sample geometry independently from selected color and command bindings."""
    options = dict(request or {})
    if set(options) - {"surface", "split", "commands", "selected_color"}:
        raise ValueError("Unknown sticky-note reset option.")
    geometry_rng, command_rng, binding_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    surface = options.get("surface", str(geometry_rng.choice(("table", "board"))))
    split = options.get("split", "train")
    if surface not in ("table", "board") or split not in ("train", "heldout"):
        raise ValueError("Unknown note surface or compositional split.")
    note_order = binding_rng.permutation(3).tolist()
    selected = options.get("selected_color", str(binding_rng.choice(NOTE_COLORS)))
    if selected not in NOTE_COLORS:
        raise ValueError("Selected color must identify one of the three notes.")
    plan = {
        "version": 1,
        "surface": surface,
        "split": split,
        "selected_color": selected,
        "note_colors": [NOTE_COLORS[i] for i in note_order],
        "object_positions": [
            [float(geometry_rng.uniform(0.405, 0.445)), y + float(geometry_rng.uniform(-0.018, 0.018)), TABLE_Z + 0.020]
            for y in (-0.30, -0.10, 0.10, 0.30)
        ],
        "pad_positions": [[0.64, y, TABLE_Z + 0.002] for y in (-0.35, 0, 0.35)],
        "bin_positions": [[0.75, y, TABLE_Z] for y in (-0.43, 0.43)],
        "reference_positions": [[0.68, y, TABLE_Z] for y in (-0.16, 0.16)],
        "note_positions": [],
    }
    x = float(geometry_rng.uniform(0.36, 0.40) if surface == "table" else geometry_rng.uniform(0.62, 0.65))
    z = TABLE_Z + 0.004 if surface == "table" else float(geometry_rng.uniform(0.96, 1.00))
    angle = float(geometry_rng.uniform(-0.12, 0.12))
    # Local +Z faces up on the table, or toward the robot on the board.
    pitch = 0.0 if surface == "table" else -np.pi / 2 + float(geometry_rng.uniform(-0.10, 0.10))
    plan["note_quaternion"] = [
        float(np.cos(angle / 2) * np.cos(pitch / 2)),
        float(-np.sin(angle / 2) * np.sin(pitch / 2)),
        float(np.cos(angle / 2) * np.sin(pitch / 2)),
        float(np.sin(angle / 2) * np.cos(pitch / 2)),
    ]
    # Text runs left-to-right from the robot's side of either reading surface.
    w, i, j, k = plan["note_quaternion"]
    half = 2**-0.5
    plan["note_quaternion"] = [(w + k) * half, (i - j) * half, (j + i) * half, (k - w) * half]
    spacing = 0.21 if surface == "table" else 0.14
    offsets = [y + float(geometry_rng.uniform(-0.01, 0.01)) for y in (-spacing, 0, spacing)]
    if surface == "board":
        # The centers share the board plane when its yaw changes.
        plan["note_positions"] = [[x - float(np.sin(angle)) * y, float(np.cos(angle)) * y, z] for y in offsets]
    else:
        plan["note_positions"] = [[x, y, z] for y in offsets]
    candidates = [
        c
        for c in command_catalog()
        if compositional_split(c) == split and not goal_xy(c, np.asarray(plan["object_positions"][c.mover]), plan)
    ]
    if "commands" in options:
        commands = [Command(**c) for c in options["commands"]]
        if any(compositional_split(c) != split for c in commands):
            raise ValueError("Explicit command crosses the declared compositional split.")
    else:
        # All three notes refer to the same mover with conflicting destinations.
        # Executing every command cannot leave all three goals satisfied.
        triples = [
            triple
            for mover in range(len(OBJECTS))
            for triple in itertools.combinations([c for c in candidates if c.mover == mover], 3)
            if len({(c.kind, c.target) for c in triple}) == 3
        ]
        chosen = triples[int(command_rng.integers(len(triples)))]
        commands = [chosen[int(i)] for i in command_rng.permutation(3)]
    if len(commands) != 3 or len(set(commands)) != 3:
        raise ValueError("Exactly three distinct printed commands are required.")
    if any(goal_xy(c, np.asarray(plan["object_positions"][c.mover]), plan) for c in commands):
        raise ValueError("A printed command is already satisfied at reset.")
    plan["commands"] = [asdict(c) for c in commands]
    return validate_plan(plan)


def validate_plan(plan: dict) -> dict:
    if plan["version"] != 1 or plan["surface"] not in ("table", "board"):
        raise ValueError("Unknown sticky-note episode contract.")
    if sorted(plan["note_colors"]) != sorted(NOTE_COLORS) or plan["selected_color"] not in NOTE_COLORS:
        raise ValueError("A scene must contain exactly three distinct note colors.")
    commands = [Command(**c) for c in plan["commands"]]
    if len(commands) != 3 or len(set(commands)) != 3:
        raise ValueError("A scene must contain three distinct commands.")
    if plan["split"] not in ("train", "heldout") or any(compositional_split(c) != plan["split"] for c in commands):
        raise ValueError("Recorded commands cross the declared compositional split.")
    for key, count in (
        ("object_positions", 4),
        ("pad_positions", 3),
        ("bin_positions", 2),
        ("reference_positions", 2),
        ("note_positions", 3),
    ):
        values = np.asarray(plan[key], dtype=float)
        if values.shape != (count, 3) or not np.isfinite(values).all():
            raise ValueError(f"Invalid {key}.")
    quaternion = np.asarray(plan["note_quaternion"], dtype=float)
    if quaternion.shape != (4,) or not np.isfinite(quaternion).all() or not np.isclose(np.linalg.norm(quaternion), 1):
        raise ValueError("Invalid note orientation.")
    if any(goal_xy(c, np.asarray(plan["object_positions"][c.mover]), plan) for c in commands):
        raise ValueError("Recorded command was already satisfied at reset.")
    return copy.deepcopy(plan)


def public_prompt(plan: dict) -> str:
    return f"Read the {plan['selected_color']} sticky note and follow its instruction."


def note_pixels(color: str, command: Command) -> np.ndarray:
    """Render clear bounded text using Pillow's bundled font, without filesystem IO."""
    from PIL import Image, ImageDraw, ImageFont

    background = tuple(round(255 * c) for c in RGB[color])
    image = Image.new("RGB", (TEXTURE_SHAPE[1], TEXTURE_SHAPE[0]), background)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=NOTE_FONT_SIZE)
    lines = [""]
    for word in command.text.split():
        candidate = f"{lines[-1]} {word}".strip()
        if font.getlength(candidate) <= TEXTURE_SHAPE[1] - 48:
            lines[-1] = candidate
        else:
            lines.append(word)
    text = "\n".join(lines)
    bounds = draw.multiline_textbbox((0, 0), text, font=font, spacing=10)
    width, height = bounds[2] - bounds[0], bounds[3] - bounds[1]
    if width > TEXTURE_SHAPE[1] - 48 or height > TEXTURE_SHAPE[0] - 48:
        raise ValueError("Printed instruction exceeds the reserved note text area.")
    origin = ((TEXTURE_SHAPE[1] - width) // 2 - bounds[0], (TEXTURE_SHAPE[0] - height) // 2 - bounds[1])
    draw.multiline_text(origin, text, font=font, fill=(12, 12, 12), spacing=10)
    return np.asarray(image)


def apply_plan(model, data, plan: dict) -> None:
    """Restore fixed scene geometry and write rendered note pixels before camera reset."""
    import mujoco

    for prefix, key in (
        ("note", "note_positions"),
        ("pad", "pad_positions"),
        ("bin", "bin_positions"),
        ("reference", "reference_positions"),
    ):
        for index, position in enumerate(plan[key]):
            model.body(f"sticky_{prefix}_{index}").pos[:] = position
    board = model.body("sticky_whiteboard")
    board.quat[:] = plan["note_quaternion"]
    if plan["surface"] == "board":
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, np.asarray(plan["note_quaternion"]))
        board.pos[:] = np.mean(plan["note_positions"], axis=0) - rotation.reshape(3, 3)[:, 2] * 0.006
    else:
        board.pos[:] = (-2, 0, 0.2)
    for index, command in enumerate(plan["commands"]):
        model.body(f"sticky_note_{index}").quat[:] = plan["note_quaternion"]
        texture = model.texture(f"sticky_note_texture_{index}").id
        address = int(model.tex_adr[texture])
        pixels = note_pixels(plan["note_colors"][index], Command(**command))
        if (int(model.tex_height[texture]), int(model.tex_width[texture]), int(model.tex_nchannel[texture])) != (
            *TEXTURE_SHAPE,
            3,
        ):
            raise ValueError("Sticky-note texture shape differs from its rendering contract.")
        model.tex_data[address : address + pixels.size] = pixels.reshape(-1)
    mujoco.mj_forward(model, data)

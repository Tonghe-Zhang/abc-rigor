"""Generate the primitive-geometry sticky-note scene; no simulation or asset downloads."""

import xml.etree.ElementTree as ET
from pathlib import Path

from abc_sim.sticky_note import BIN_COLORS, NOTE_HALF, OBJECTS, PAD_COLORS, RGB, TABLE_Z


def build_scene(source: str) -> str:
    root = ET.fromstring(source)
    root.set("model", "yam_sticky_note_instruction")
    asset, world = root.find("asset"), root.find("worldbody")
    for index in range(3):
        ET.SubElement(
            asset,
            "texture",
            name=f"sticky_note_texture_{index}",
            type="2d",
            builtin="flat",
            width="512",
            height="256",
            rgb1=".9 .9 .3",
        )
        ET.SubElement(
            asset,
            "material",
            name=f"sticky_note_material_{index}",
            texture=f"sticky_note_texture_{index}",
            texrepeat="1 1",
            texuniform="false",
            specular="0",
            shininess="0",
        )
    x, y = NOTE_HALF
    ET.SubElement(
        asset,
        "mesh",
        name="sticky_note_mesh",
        inertia="shell",
        vertex=f"{-x} {-y} 0 {x} {-y} 0 {x} {y} 0 {-x} {y} 0",
        face="0 1 2 0 2 3",
        texcoord="0 1 1 1 1 0 0 0",
    )
    for index in range(3):
        body = ET.SubElement(world, "body", name=f"sticky_note_{index}", pos=f".38 {(index - 1) * 0.21} .754")
        ET.SubElement(
            body,
            "geom",
            name=f"sticky_note_back_{index}",
            type="box",
            size=f"{x} {y} .0005",
            rgba=".95 .95 .95 1",
            contype="0",
            conaffinity="0",
        )
        ET.SubElement(
            body,
            "geom",
            name=f"sticky_note_face_{index}",
            type="mesh",
            mesh="sticky_note_mesh",
            material=f"sticky_note_material_{index}",
            pos="0 0 .0012",
            contype="0",
            conaffinity="0",
            mass="0",
            group="2",
        )
    board = ET.SubElement(world, "body", name="sticky_whiteboard", pos="-2 0 .2")
    ET.SubElement(board, "geom", name="sticky_whiteboard_geom", type="box", size=".285 .065 .004", rgba=".97 .97 .97 1")
    for index, name in enumerate(OBJECTS):
        body = ET.SubElement(world, "body", name=f"sticky_object_{index}", pos=f".425 {-0.3 + 0.2 * index} .770")
        ET.SubElement(body, "freejoint", name=f"sticky_object_{index}_joint")
        kind = "sphere" if "ball" in name else ("cylinder" if "cylinder" in name else "box")
        size = {"sphere": ".018", "cylinder": ".018 .018", "box": ".018 .018 .018"}[kind]
        ET.SubElement(
            body,
            "geom",
            name=f"sticky_object_geom_{index}",
            type=kind,
            size=size,
            rgba=" ".join(map(str, (*RGB[name.split()[0]], 1))),
            mass=".035",
            condim="4",
            friction="1.1 .01 .001",
        )
    for index, color in enumerate(PAD_COLORS):
        body = ET.SubElement(world, "body", name=f"sticky_pad_{index}", pos=f".64 {-0.35 + 0.35 * index} .752")
        ET.SubElement(
            body,
            "geom",
            name=f"sticky_pad_geom_{index}",
            type="box",
            size=".038 .038 .002",
            rgba=" ".join(map(str, (*RGB[color], 1))),
        )
    for index, color in enumerate(BIN_COLORS):
        body = ET.SubElement(world, "body", name=f"sticky_bin_{index}", pos=f".75 {-0.43 + 0.86 * index} .75")
        rgba = " ".join(map(str, (*RGB[color], 1)))
        ET.SubElement(
            body, "geom", name=f"sticky_bin_floor_{index}", type="box", pos="0 0 .004", size=".05 .05 .004", rgba=rgba
        )
        for axis in range(2):
            for side in (-1, 1):
                pos = [0, 0, 0.04]
                pos[axis] = side * 0.052
                size = [0.056, 0.056, 0.04]
                size[axis] = 0.004
                ET.SubElement(
                    body, "geom", type="box", pos=" ".join(map(str, pos)), size=" ".join(map(str, size)), rgba=rgba
                )
    for index, color in enumerate(("orange", "white")):
        body = ET.SubElement(world, "body", name=f"sticky_reference_{index}", pos=f".68 {-0.16 + 0.32 * index} .75")
        kind, size = ("box", ".023 .023 .025") if index == 0 else ("cylinder", ".023 .025")
        ET.SubElement(
            body,
            "geom",
            name=f"sticky_reference_geom_{index}",
            type=kind,
            size=size,
            pos="0 0 .025",
            rgba=" ".join(map(str, (*RGB[color], 1))),
        )
    key = root.find("./keyframe/key[@name='home']")
    key.set("qpos", key.get("qpos") + "".join(f" .425 {-0.3 + 0.2 * i} {TABLE_Z + 0.02} 1 0 0 0" for i in range(4)))
    ET.indent(root)
    return ET.tostring(root, encoding="unicode")


def main():
    models = Path(__file__).resolve().parents[1] / "abc_sim/models"
    (models / "yam_sticky_note_instruction_scene.xml").write_text(
        build_scene((models / "yam_bimanual_empty.xml").read_text())
    )


if __name__ == "__main__":
    main()

"""Regenerate abc_sim/models/yam_shell_game_scene.xml: the empty station plus five cups and a hidden cube.

Primitive geoms only, so the task needs no asset pack beyond the robot.
Run from the repo root: python -m scripts.build_shell_game_scene
"""

import math
from pathlib import Path

from abc_sim.shell_game import CUP_HEIGHT, CUP_RADIUS, MAX_CUPS, OBJECT_HALF, TABLE_Z

MODELS = Path(__file__).resolve().parents[1] / "abc_sim" / "models"
WALL, SEGMENTS, MASS = 0.004, 16, 0.04
SOLVER = 'condim="4" friction="1.2 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001"'


def cup(k: int) -> str:
    name, r = f"shell_cup_{k}", CUP_RADIUS - WALL / 2
    geoms = [
        f'<geom name="{name}_visual" type="cylinder" size="{CUP_RADIUS} {CUP_HEIGHT / 2}" pos="0 0 {CUP_HEIGHT / 2}" '
        'rgba="0.85 0.12 0.1 1" contype="0" conaffinity="0" group="2" mass="0"/>'
    ]
    for s in range(SEGMENTS):  # open-bottom shell: a ring of wall slabs and a lid
        a = 2 * math.pi * (s + 0.5) / SEGMENTS
        geoms.append(
            f'<geom name="{name}_wall{s}" type="box" '
            f'size="{WALL / 2} {math.pi * r / SEGMENTS * 1.05:.5f} {CUP_HEIGHT / 2}" '
            f'pos="{r * math.cos(a):.5f} {r * math.sin(a):.5f} {CUP_HEIGHT / 2}" euler="0 0 {a:.5f}" '
            f'rgba="0 0 0 0" group="3" mass="{MASS / (SEGMENTS + 2):.5f}" {SOLVER}/>'
        )
    geoms.append(
        f'<geom name="{name}_top" type="cylinder" size="{CUP_RADIUS - WALL} {WALL / 2}" '
        f'pos="0 0 {CUP_HEIGHT - WALL / 2}" '
        f'rgba="0 0 0 0" group="3" mass="{2 * MASS / (SEGMENTS + 2):.5f}" {SOLVER}/>'
    )
    body = "\n      ".join([f'<freejoint name="{name}_joint"/>', *geoms])
    return f'    <body name="{name}" pos="0.52 {0.24 - 0.12 * k:.2f} {TABLE_Z + 0.001}">\n      {body}\n    </body>'


def main() -> None:
    xml = (
        (MODELS / "yam_bimanual_empty.xml").read_text().replace('model="yam_bimanual_empty"', 'model="yam_shell_game"')
    )
    cube = (
        f'    <body name="shell_object" pos="0.42 0.24 {TABLE_Z + OBJECT_HALF}">\n'
        '      <freejoint name="shell_object_joint"/>\n'
        f'      <geom name="shell_object_geom" type="box" size="{OBJECT_HALF} {OBJECT_HALF} {OBJECT_HALF}" '
        'rgba="0.1 0.3 0.85 1" '
        f'mass="0.01" {SOLVER}/>\n    </body>'
    )
    bodies = "\n    <!-- ==================== SHELL GAME ==================== -->\n" + "\n".join(
        [*map(cup, range(MAX_CUPS)), cube]
    )
    xml = xml.replace("  </worldbody>", bodies + "\n  </worldbody>")
    home = "0 1.047 1.047 0 0 0 0 0  0 1.047 1.047 0 0 0 0 0"
    free = (
        "".join(f"  0.52 {0.24 - 0.12 * k:.2f} {TABLE_Z + 0.001} 1 0 0 0" for k in range(MAX_CUPS))
        + f"  0.42 0.24 {TABLE_Z + OBJECT_HALF} 1 0 0 0"
    )
    assert xml.count(f'qpos="{home}"') == 1
    (MODELS / "yam_shell_game_scene.xml").write_text(xml.replace(f'qpos="{home}"', f'qpos="{home}{free}"'))


if __name__ == "__main__":
    main()

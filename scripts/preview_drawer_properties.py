"""Render drawer materials with CPU software EGL and record compiled physics."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from OpenGL import GL
from PIL import Image, ImageDraw, ImageFont

import abc_sim


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    variants = (("wood", "wood"), ("plastic", "metal"), ("painted_metal", "rubber"))
    sheet = Image.new("RGB", (1800, 760), "#f0f2f5")
    draw = ImageDraw.Draw(sheet)
    title = ImageFont.load_default(size=23)
    small = ImageFont.load_default(size=17)
    draw.text(
        (24, 16),
        "Actual MuJoCo materials: medium slide resistance",
        fill="#17202a",
        font=title,
    )
    draw.text(
        (24, 51),
        "All drawers: 0.50 N dry friction + 3.50 N·s/m damping. Illustrative presets, not hardware calibration.",
        fill="#343d49",
        font=small,
    )
    receipts = []
    env = abc_sim.make_env("multi_drawer_search_2_shaped", render_cameras=False)
    try:
        for column, (drawer, handle) in enumerate(variants):
            _, info = env.reset(
                seed=args.seed,
                options={
                    "randomization": {
                        "drawer_properties": {
                            "drawer_material": drawer,
                            "handle_material": handle,
                            "slide_profile": "medium",
                        }
                    }
                },
            )
            metadata = info["randomization"].metadata
            env.model.vis.headlight.active = 1
            env.model.vis.headlight.ambient[:] = 0.4
            env.model.vis.headlight.diffuse[:] = 0.7
            renderer = mujoco.Renderer(env.model, height=600, width=600)
            try:
                gl_renderer = GL.glGetString(GL.GL_RENDERER).decode()
                if not any(
                    name in gl_renderer.lower() for name in ("llvmpipe", "softpipe")
                ):
                    raise RuntimeError(
                        f"Preview requires CPU software rendering: {gl_renderer}"
                    )
                stack = metadata["active_stack_ids"][0]
                camera = mujoco.MjvCamera()
                camera.lookat[:] = np.array(metadata["stack_poses"][stack]["pos"]) + (
                    -0.08,
                    0,
                    0.20,
                )
                camera.distance = 0.65
                camera.azimuth = -25
                camera.elevation = -10
                options = mujoco.MjvOption()
                options.geomgroup[3:] = 0
                options.sitegroup[:] = 0
                renderer.update_scene(env.data, camera=camera, scene_option=options)
                image = Image.fromarray(renderer.render())
                image.save(args.output_dir / f"{drawer}-{handle}.png")
                sheet.paste(image, (column * 600, 112))
                joints = [env.model.joint(name) for name in metadata["drawer_joints"]]
                masses = [
                    float(env.model.body_mass[env.model.jnt_bodyid[joint.id]])
                    for joint in joints
                ]
                draw.text(
                    (column * 600 + 18, 86),
                    f"{drawer.replace('_', ' ')} drawer / {handle} handle",
                    fill="#17202a",
                    font=title,
                )
                draw.text(
                    (column * 600 + 18, 727),
                    f"Drawer assembly mass: {masses[0]:.3f} kg",
                    fill="#17202a",
                    font=small,
                )
                receipts.append(
                    {
                        "properties": metadata["drawer_properties"],
                        "seed": args.seed,
                        "gl_renderer": gl_renderer,
                        "drawer_masses_kg": masses,
                        "drawer_inertias_kg_m2": [
                            env.model.body_inertia[
                                env.model.jnt_bodyid[joint.id]
                            ].tolist()
                            for joint in joints
                        ],
                        "joint_frictionloss_N": [
                            float(env.model.dof_frictionloss[joint.dofadr[0]])
                            for joint in joints
                        ],
                        "joint_damping_Ns_per_m": [
                            float(env.model.dof_damping[joint.dofadr[0]])
                            for joint in joints
                        ],
                    }
                )
            finally:
                renderer.close()
    finally:
        env.close()
    sheet.save(args.output_dir / "material-variants.png")
    (args.output_dir / "receipt.json").write_text(json.dumps(receipts, indent=2) + "\n")
    print(args.output_dir / "material-variants.png")


if __name__ == "__main__":
    main()

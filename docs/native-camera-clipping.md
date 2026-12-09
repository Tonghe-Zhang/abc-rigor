# Native camera near clipping

Native MuJoCo camera creation caps the physical near plane at 2 mm. MuJoCo
multiplies `vis.map.znear` by the final compiled `stat.extent`, so a scene with
extent 4.385 m and the default factor 0.01 otherwise clips its first 43.85 mm.
`configure_native_near_clip` applies the cap after assembly and preserves an
existing smaller near distance. Model replacement through the ABC environment
applies the same policy when constructing its renderer.

The policy changes only `vis.map.znear`. It does not move the optical center,
change intrinsics, modify the far plane or depth units, or change geometry,
contacts, dynamics, rewards or task state. Native RGB, depth and object-ID
rendering use the same projection. Recorded video and the MJWarp, Madrona and
Blender backends retain their own rendering paths.

A controlled wall 3 mm in front of a camera disappears with 40 mm and 5 mm near
planes and reappears in RGB, metric depth and segmentation with 2 mm or 1 mm.
Moving that surface behind the optical point still hides it: near clipping
cannot repair camera penetration, missing collision geometry or mesh sidedness.
This experiment establishes a clipping mechanism; it does not identify the
cause of an arbitrary previously recorded drawer frame.

Changing the projection can change depth-buffer ordering on coplanar surfaces.
The assembled drawer, marker-cap and clutter checks preserved physical and
camera parameters, but did not establish RGB or segmentation equality. At
diagnostic resolution, the largest same-geometry depth difference below 5 m
was 0.222 mm. Coplanar table and mount surfaces also exchanged some object IDs.
Applications that depend on exact rendered masks need separate qualification.

Run the focused CPU contracts and actual software-render regression with the
existing MuJoCo environment:

```bash
MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 \
MESA_LOADER_DRIVER_OVERRIDE=llvmpipe CUDA_VISIBLE_DEVICES='' \
PYTHONPATH=. python -m pytest tests/test_native_near_clip.py -q
```

Use serial renders and bounded CPU threads on shared hosts. Software EGL and
OSMesa context availability are separate from this model-level projection rule;
passing one backend does not establish pixel equality with another backend.

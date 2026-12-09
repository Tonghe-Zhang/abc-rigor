# Sticky-note instruction following

`sticky_note_instruction` presents exactly three blue, yellow and pink notes.
The public prompt identifies one color: “Read the yellow sticky note and follow
its instruction.” The selected command is available through rendered pixels.
Randomization metadata retains the private episode definition for replay and
verification; it must not be added to policy messages.

The sentence names a red cube, blue cylinder, green ball or yellow cube and
asks for placement in one of two bins, on one of three pads, or left/right/in
front of/behind one of two fixed references. Every candidate object and
destination is present in every scene. There are 52 structured combinations.
Three whole combinations per mover are reserved for `split="heldout"` by
rotating local catalog indices `(0, 5, 10)` by `3 × mover_index` modulo 13.
The remaining 40 combinations form `split="train"`.

Geometry, note-color binding and command sampling use independent seeded
streams. Three conflicting destinations for the same mover prevent a final
state from satisfying every printed note. The selected color and note position
are sampled independently. The surface is sampled equally between the tabletop
and a fixed raised whiteboard. Reset options can pin `surface`, `split`,
`selected_color` and three explicit structured `commands` for paired evaluation.

## Reward and delivery contract

The bounded score is:

- `0.04 × approach_quality`, measured from an unoccluded selected-note wrist view.
- `0.16 × readability_quality`, measured after the actual capture crop and resize.
- `0.80 × execution_success`, requiring a completed read and subsequent
  manipulation of the named object.

The 100 × 70 mm notes use 30-pixel font sizing with a measured 20-pixel capital
height in the 512 × 256 texture. Word wrapping uses measured text width, and the
text block is centered with at least 24 pixels of margin. Text runs horizontally
from the robot's side of both reading surfaces.
Table notes occupy the near table strip at world x = 0.36–0.40 m, entirely
within the tabletop. Board notes occupy x = 0.62–0.65 m and z = 0.96–1.00 m,
with horizontal centers near −0.14, 0 and +0.14 m along the board's own
horizontal axis. Their centers remain coplanar as board yaw changes, and every
printed face sits in front of the supporting board. The initial geometric
proxy accepts a wrist distance of 7–40 cm, frontal cosine
above 0.65, a fully framed note with a five-pixel margin, and up to 64 unobstructed
rays sampled from the actual printed ink. Rays use the renderer's default
visible geometry groups; invisible collision proxies do not block reading.
Readability increases from zero at five projected pixels per capital letter to
one at eight pixels and frontal cosine of at least 0.85. These are **provisional
geometric thresholds**, not an OCR accuracy claim. `readability_calibrated` stays
false until a separately reviewed qualification establishes actual model reading.
Text and texture visibility are identical for every camera. Top-view instruction
unreadability is a separate measured qualification requirement, not achieved by
excluding the top camera from reward.

Capture creates opaque evidence. Credit is admitted only when that observation
is selected for policy delivery. The first full-quality admitted view completes
the read milestone. Observation generation and capture sequence bind the next
action to that view; an older frame captured at the same simulation time cannot
unlock manipulation. Duplicate or forged evidence does not add credit. The
top camera cannot establish the reading milestone.

Execution requires named-object gripper contact after reading and after an
action conditioned on the admitted observation, at least 2.5 cm displacement
from its position at reading, the correct goal region, support by the intended
surface, release from the gripper, and 0.25 s of low linear/angular velocity.
An object already in its goal when reading must leave the goal before it can
complete. Fixed reference objects cannot be swept to solve a relative relation.
Wrong-object contacts are counted diagnostically. Reward does not accumulate
across repeated reads or repeated scorer calls.
The first stable completion is latched and reports `task_terminated`, preserving
the terminal result until the next observation/control boundary.

The runtime requires native chronological physics and the generic
`capture_reading_evidence`/`admit_reading_evidence`/`begin_observed_action`
delivery hooks. A qpos-only batch scorer is unsupported. Crop geometry includes
the raw capture size, pixel crop and delivered output size. Task textures are
uploaded after reset through `TaskTextureRuntime.changed_texture_ids`; CPU MuJoCo
and MJWarp texture upload paths are implemented. Other live camera backends fail
explicitly for this capability. MJWarp end-to-end qualification remains pending.

## CPU checks and render qualification

Generate the scene without simulation:

```bash
PYTHONPATH=. python -m scripts.build_sticky_note_scene
```

Run focused tests using the existing environment:

```bash
PYTHONPATH=. python -m pytest tests/test_sticky_note.py -q
```

For the actual pixel-upload regression on a host with Mesa software EGL:

```bash
MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 \
MESA_LOADER_DRIVER_OVERRIDE=llvmpipe CUDA_VISIBLE_DEVICES='' \
PYTHONPATH=. python -m pytest tests/test_sticky_note.py -q
```

Use the team's CPU lock and scratch directory when required by the host.
The rendering test uses primitive fixtures and requires no downloaded assets.
Full robot scenes additionally need the existing YAM assets resolved by the
normal ABC asset configuration.

Before enrolling the task, render the actual station camera intrinsics,
crop/token profiles and final model preprocessing for both surfaces and all
selected note positions. Keep raw and delivered pixels, complete episode plans,
joint positions, contacts, source hashes and image hashes. Static joint-limit
IK alone does not establish a collision-free motion path.

Qualification must include same-scene/same-public-prompt text swaps, selected
versus nonselected notes, top-only and masked-text controls, replay, and held-out
object/destination/relation combinations. Measure exact sentence reading and
correct action selection, including across all three colors. Do not infer
reading accuracy solely from camera distance or a geometric score.

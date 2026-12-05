# External abc_sim task plugins

Registered through `ABC_SIM_PLUGINS=abc_tongs_tasks:register,abc_cap_tasks:register` with `plugins/` on `PYTHONPATH`.
Assets are not in git: they are downloaded on demand from `ABC_SIM_ASSET_SOURCE` (a dir or an S3 prefix) into
`ABC_SIM_CACHE_DIR`.

| task | package |
|---|---|
| `tongs_pick_place` | use the tongs to move 1-3 target objects into a receptacle (details below) |
| `open_cap` | unscrew the caps of 1 or 2 named containers (jars / bottles / tethered caps; details below) |

`abc_hw.py` puts every plugin scene on the standard abc_sim station, read at runtime from task `drawer` (`abc_hw.CAMERA_REFERENCE_TASK`):
the top / wrist camera bodies are grafted from it, the table box and the photo walls / planes are fitted to its
`play_table` footprint and `abc_sim.background._SCENE`, and the arm mounts, joint ranges, arm actuator gains and the
gripper gravity compensation are copied from it. Then one-model's `YamVariant(variant).compose(spec)` applies, so
all 5 one-model hardware variants (abc_crank, yam_cell_d405, yam_cell_zed, abc_box_d405, molmoact2) randomize
plugin tasks the same way as built-in tasks. A policy camera that is missing raises an error; there is no fallback.

Known differences from the standard station: the plugin grippers keep their own calibrated fingers (tongs:
linear fingers, ctrl 0-0.0475; open_cap: ctrl 0-0.0475, vs the standard crank kp 400 / kv 14, 0-0.0495), and a warning
is logged when a variant asks for another gripper. All plugin grippers use the fleet-identified servo (`abc_hw.GRIP_*`):
kp 5000 N/m, kv 50 N s/m, a 40 N cap, and a 2-frame (66.7 ms) command delay. On 60 fleet tasks the free-air width RMSE
p50 is 0.50 mm (stock abc 400/14: 0.76 mm; 5000/50/40 without the delay: 1.88 mm). Overrides go in task_kwargs:
grip_kp / grip_kv / grip_force / grip_delay_s. This is the ONE gripper setup for every plugin task (open_cap's former
per-episode 14841 / 74 / 30 N servo was removed: replaying the recorded 019cd8ca episode gives the same outcome).
`e2e/grip_delay.py` checks
the delay. open_cap keeps its portable's solver options (Euler / elliptic /
impratio 10).

`tongs_pick_place` initializes its arms from `get_i2rt_sim_config()` and opens
both grippers before the scene's settling steps. Replay resets preserve this
prepared home pose. `plugins/e2e/tongs_open_reset.py` checks the arm pose,
open grippers, delayed closing command, and replay reset with the published
asset packs. `open_cap` also initializes at the standard ABC home pose with open
grippers; `plugins/e2e/cap_home_reset.py` checks home, hold, and replay reset.

### Suggestion: use this real-data-fitted gripper for ALL abc-rigor tasks

The stock abc-rigor linear gripper (one-model `YamGripperCfg`: kp 400 / kv 14, no force cap, no delay) has never
been checked against real data. We recommend that every abc-rigor linear-gripper task use the setup the plugins use
here (`abc_hw.GRIP_*`: kp 5000 N/m, kv 50 N s/m, 40 N force cap, 2-frame / 66.7 ms command delay). It is not
switched on globally in this PR, because doing so changes every existing task. The follow-up is to change the
`YamGripperCfg` defaults (or pass `gripper_cfg` through `environment_factory`), and to add the command delay in
`abc_sim/env.py` `_step_single`, before the physics substeps, reusing `abc_hw.GripperDelay` and
`abc_hw.set_gripper_servo`.

How the values were fitted:
- **Data.** 240 real fleet episodes covering 60 different tasks (YAM bimanual, xdof embodiment-aligned set). That is
  464 gripper tracks: 228 left, 236 right. A track is one arm's gripper over one episode; arms whose command never
  moves are skipped.
- **Scenario: free space only.** An isolated copy of the abc linear finger model is driven with the recorded leader
  command (30 Hz zero-order hold, ctrl = cmd x 0.0475, dt 0.002). Its finger position is compared with the recorded
  follower width. Holding frames are excluded: a frame counts as holding when the command is >= 2.4 mm more closed
  than the measured jaw and the jaw is not moving, and a 15-frame margin is added after each such stretch. Only
  frames where the jaw moves are scored.
- **Delay.** Shifting the command to best match the measured jaw gives 2 frames on 347 tracks, 1 frame on 117 and
  0 on none. Hence the 2-frame delay.
- **Free-space width error.** Median over the 464 tracks:

  | gripper setup | width error |
  |---|---|
  | **5000 / 50 / 40 N + 2-frame delay (ours)** | **0.52 mm** |
  | per-episode portable servo 14841 / 74 / 30 N + delay | 0.61 mm |
  | stock abc 400 / 14 | 0.81 mm |
  | ours without the delay | 1.95 mm |
  | 100 / 10 (old package) | 2.53 mm |

  Ours is also the best setup on 60/60 tasks by per-task median (0.50 mm vs 0.76 mm stock).
- **Holding: not identifiable from free-space data.** Squeeze force can't be read from free-space proprio. While
  holding, the real command closes about 4.7 mm (median) past the measured width. The kp 5000 servo with the 40 N cap
  comes from replaying the real bread-and-tongs episodes, where the gripper holds the tongs: this servo keeps the tongs
  in hand and the stock 400/14 drops them (cd198 replay A/B). For open_cap, replaying the recorded 019cd8ca jar
  episode with this servo vs the portable's own one gives the same arm error (0.0088 rad), the same width error and
  the same lid outcome.
- **Refit when the controller changes.** Real deployment will move to a compliant controller with a force upper bound
  and a visible gap between commanded and measured width. Refit kp / force cap / delay the same way from that
  controller's command-vs-state logs (free-space frames for kp and delay; holding frames for the force cap). Then
  change `abc_hw.GRIP_*` in one place, and every plugin task picks the new values up.

`tongs_pick_place` (`abc_tongs_tasks/recep.py`: `TongPickPlaceEnv`, `TongPPEval`, `TongPickPlaceTask`) is the one
tongs task. Each seed draws:
- a destination: a real2sim paper bag (p 0.5; rigid box in the default fast mode, deformable flex with `fast=False`),
  a tray (p 0.25) or a scanned bowl (p 0.25);
- 1, 2 or 3 targets with equal probability. Each target is a rigid catalogue object of a class no other target
  uses. Deformable library breads and catalogue bread objects are excluded;
- 2-4 distractors (lego, markers, screws, nuts, ...), each of a class no target uses, so the prompt never has to tell
  two same-class objects apart.

The prompts are compositional, for example "Grab the tongs and use them to move the orange and the red block into
the bowl". Each target's first genuine tongs lift earns a retained 0.5/N, and its current valid placement earns
0.5/N. Direct-hand transport cannot earn target credit. Wrong picks and drops are recoverable incidents with no
penalty or early termination.
task_kwargs `dest` ("bag" / "tray" / "bowl"; `preset` is an alias) and `n_targets` (1-3) pin the draw. `tongs_bread_bag` has been removed:
it is the bag / bread case of this task.

### Fast mode (`fast`, ON by default for `tongs_pick_place`)

The pack's calibrated tongs tip heads are silicone tet-flex bodies (441 vertices each), and the real2sim bag is a
shell flex. The historical measurements below motivated the fast-mode default: roughly 50x faster physics with
weaker holds in the recorded replay. Those performance and replay measurements predate the reconstructed scalloped
steel heads in `abc_tongs_tasks/steel.py`; they do not establish speed or replay fidelity for the current steel heads.
`tongs_pick_place` therefore builds in fast mode by default:
- `fast=True` (default): silicone heads use one rigid mesh per head. Narrow steel heads use scalloped,
  cupped visuals and 48 convex collision tiles per head (`abc_tongs_tasks/steel.py`). Head total mass and
  copied contact parameters are retained. The flex bag becomes the pack's rigid box bag.
- `fast="heads"`: rigid heads only; the flex bag is kept.
- `fast=False`: the pack's calibrated flex heads and flex bag.
- The same switch works from the env `ABC_TONGS_FAST` (`1` / `heads` / `0`), so deploy-anything, sky yamls and any
  CLI can change it without task_kwargs plumbing. Order: task_kwargs `fast`, then the env, then the default. The
  replay-layout mode (`replay_layout`, recorded-episode scenes) stays flex by default.

Historical measurements before the reconstructed scalloped steel heads (CPU, 1 env, mujoco 4.0.1, `e2e/fast.py`):
stock abc-rigor tasks took 0.1-0.3 ms per physics step in this comparison.

| config | ms per env step | build + reset | nv |
|---|---|---|---|
| `fast=False` (flex heads + flex bag) | 34-53 | ~60 s | ~3000 |
| `fast="heads"`, bag | 13-18 | 11-25 s | ~720 |
| `fast=True` (default), bag / tray / bowl | 0.4-1.1 | 5-10 s | 54-78 |

Historical replay before the reconstructed scalloped steel heads (real bread episode cd198, only the heads
swapped): the tongs in-hand pose is
unchanged (tongs angle p50 57.0 vs 57.1 deg, roll within 0.6 deg). Both runs bag bread 3. Bread 4 hangs 15-25 mm lower
in the rigid tongs (start grip force 2.3 vs 8.2 N), catches the bag rim and is not bagged: 0/2 runs rigid, 3/3 flex.
Softer rigid-head contact (solref 0.01-0.04) didn't help, and grasps were lost at 0.02 and above, so the fitted
contact is kept. The rigid box bag also doesn't crumple or drag.

**The default `fast=True` is meant for RL training and quick iteration; report final evaluation numbers with
`fast=False` (or `ABC_TONGS_FAST=0`).**
The current steel heads need fresh performance and replay measurements before assigning them the historical
speedup or replay outcomes above.
Video: `/k8s-nfs/personal/guanyas/tonghez/evals_aligned_20261127/fast_mode/cd198_rigidheads_FAST1.mp4` (on the LL NFS).

`e2e/policy_eval.py` runs a policy server against a task and writes `episodes.jsonl` and H.264 videos.

### open_cap targets

k = 1 or 2 named targets with equal probability (`K_CHOICES`). The prompt names each one unambiguously
(colour / cap, plus left / right / middle when two look alike), e.g. "Open the teal paint jar" or "Unscrew the red paint
jar on the right and the white bottle with the white cap and lift their tops off"; either order counts. Reward: the mean
of the per-target scores (1 once that lid has landed on the table, otherwise pinch 0.05 + hold 0.05 + unscrew 0.6 x twist
progress + unmount 0.2); success (1.0, terminate) = every target landed. Unmounting a non-target is -0.5; a target
knocked over or a lid off the table is 0. task_kwargs `k`, `k_choices`, `target` (k = 1) or `targets=[i, j]` pin the
draw. Metrics: `targets`, `n_landed`, `per_target`. e2e `plugins/e2e/cap_k2.py`.

### Env surface notes (all plugin tasks)

- `env.step` / `apply_action(a, physics_steps=1)` advance native 2 ms physics steps (stock tasks step 17 substeps
  per `env.step`). `make_env(..., max_episode_steps=N)` therefore means N x 2 ms; pass `max_seconds` to set the
  episode length directly.
- `reset(seed=s)` builds scene `s`; `reset()` (no seed) draws a fresh scene seed from the env's own generator, as
  the stock env does; `reset(randomize=False)` restarts the current scene.
- A multi-step `apply_action` stops early only when the env terminates under its `terminate_on_success` /
  `terminate_on_failure` settings.
- one-model hardware randomization reaches the plugin scenes: `variant_cfg=`, `hardware_variant=` and
  `environment_factory=partial(..., variant_cfg=...)` are all forwarded by `make_env`.
- `ABC_TONGS_FAST` accepts 1/true/yes/on, heads, 0/false/no/off; any other value raises.

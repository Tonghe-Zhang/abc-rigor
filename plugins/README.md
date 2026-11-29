# External abc_sim task plugins

Registered through `ABC_SIM_PLUGINS=abc_tongs_tasks:register,abc_cap_tasks:register` with `plugins/` on `PYTHONPATH`.
Assets are not in git: they are downloaded on demand from `ABC_SIM_ASSET_SOURCE` (a dir or an S3 prefix) into
`ABC_SIM_CACHE_DIR`.

| task | package |
|---|---|
| `tongs_pick_place` | use the tongs to move 1-3 target objects into a receptacle (details below) |
| `open_cap` | unscrew the caps of 1 or 2 named containers (jars / bottles / tethered caps; details below) |

`abc_hw.py` puts every plugin scene on the standard abc_sim station, read at runtime from task `empty`:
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

`tongs_pick_place` (`abc_tongs_tasks/recep.py`: `TongPickPlaceEnv`, `TongPPEval`, `TongPickPlaceTask`) is the one
tongs task. Each seed draws:
- a destination: a deformable real2sim paper bag (flex, p 0.5), a tray (p 0.25) or a scanned bowl (p 0.25);
- 1, 2 or 3 targets with equal probability. Each target is a real2sim bread (p 0.75 with a bag, 0.5 otherwise) or a
  catalogue object of a class no other target uses;
- 2-4 distractors (lego, markers, screws, nuts, ...), each of a class no target uses, so the prompt never has to tell
  two same-class objects apart.

Bread into a bag is the most likely scene. The prompts are compositional, for example "Grab the tongs and use them to
move the bagel and the red block into the bowl". Reward: targets inside the receptacle. Lifting a distractor with the
tongs is a failure (`distractor*_picked_wrong_object`, -0.5), and so is any robot touch, as in the bag task.
task_kwargs `dest` ("bag" / "tray" / "bowl") and `n_targets` pin the draw. `tongs_bread_bag` has been removed:
it is the bag / bread case of this task.

`e2e/policy_eval.py` runs a policy server against a task and writes `episodes.jsonl` and H.264 videos.

### open_cap targets

k = 1 or 2 named targets with equal probability (`K_CHOICES`). The prompt names each one unambiguously
(colour / cap, plus left / right / middle when two look alike), e.g. "Open the teal paint jar" or "Unscrew the red paint
jar on the right and the white bottle with the white cap and lift their tops off"; either order counts. Reward: the mean
of the per-target scores (1 once that lid has landed on the table, otherwise pinch 0.05 + hold 0.05 + unscrew 0.6 x twist
progress + unmount 0.2); success (1.0, terminate) = every target landed. Unmounting a non-target is -0.5; a target
knocked over or a lid off the table is 0. task_kwargs `k`, `k_choices`, `target` (k = 1) or `targets=[i, j]` pin the
draw. Metrics: `targets`, `n_landed`, `per_target`. e2e `plugins/e2e/cap_k2.py`.

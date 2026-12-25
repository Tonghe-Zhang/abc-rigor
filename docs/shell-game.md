# Shell game

`shell_game` is a visual-memory task. A cube is shown next to a row of 3-5 identical cups, one cup hops onto it,
and the cups are swapped 2-8 times. The policy then has to lift the cup that hides the cube.

```python
import abc_sim
from abc_sim.shell_game import watch

env = abc_sim.make_env("shell_game", terminate_on_success=True)
obs, info = env.reset(seed=0)
frames = watch(env)                      # optional: step through the shuffle and collect its observations
while True:
    obs, reward, terminated, truncated, info = env.step(policy(obs))
    if terminated or truncated:
        break
print(info["task_success"], info["task_eval"]["chosen_slot"], info["task_eval"]["target_slot"])
```

```bash
uv run prepare.py --sim-task shell_game            # robot meshes only; the scene is primitive geoms
uv run eval_policy.py --task shell_game --checkpoint <ckpt> --num-worlds 50 --save-video
uv run eval_policy.py --task shell_game --checkpoint <ckpt> --randomization '{"n_cups": 3, "n_swaps": [2, 3]}'
```

## Episode

| phase | what happens | prompt |
|---|---|---|
| watch (6-28 s, median 15 s) | Cups and cube follow the sampled plan. The arms hold their reset pose and **actions are ignored**. | `watch the shell game` |
| act | Cups and cube are ordinary free bodies. | `lift the cup that hides the <colour> cube` |

The watch phase is part of the episode: `env.step` advances it like any other step, so a policy sees the shuffle
through its normal observations (30 Hz) and must carry it in its own memory or video context. `watch(env)` is a
convenience that runs the phase and returns the observation list. `env.task_runtime_debug_state()` reports `phase`,
`watch_seconds` and the ground truth (`start_slot`, `pairs`, `final_slot`). Slots are numbered 1..n from left to
right in the `top` camera image.

Batched MJWarp eval (`--parallel-worlds`) is not available, as for every task with a Python runtime.

## Reset options

Pass them as `options={"randomization": {...}}` or `--randomization` JSON. A list means "sample from".

| key | default | meaning |
|---|---|---|
| `n_cups` | `[3, 4, 5]` | number of cups (2-5) |
| `n_swaps` | `[2, ..., 8]` | number of swaps; each swaps two distinct random slots |
| `start_slot`, `pairs` | sampled | fix the game, e.g. `{"n_cups": 3, "start_slot": 1, "pairs": [[1, 2], [2, 3]]}` |
| `swap_s` | `[0.8, 2.0]` | range of the per-episode neighbour-swap time in seconds (far swaps take longer) |
| `stall_s` | `[0.0, 1.0]` | range of the pause before each swap |
| `cup_color`, `object_color` | sampled | one of red, blue, green, yellow, orange, purple, white, black |

The plan is stored in `info["randomization"].metadata["shell_game"]`, so a recorded episode replays exactly.

## Scoring

- **Success** (`reward` 1.0): the hiding cup no longer covers the cube (raised clear of it or moved off it), the
  cube is still on the table, and no other cup was lifted or toppled before. `ever_success` latches it.
- **Failure** (`ever_failed`, ends the episode by default): any other cup is raised 2 cm or tipped past ~37 degrees.
- Metrics: `chosen_slot` (first cup the robot lifted, -1 if none), `target_slot`, `revealed`, `object_on_table`,
  `target_cup_upright`, `target_cup_set_down` (the cup stands on the table again, off the cube).

## Scene

`abc_sim/models/yam_shell_game_scene.xml` is the empty station plus five 68 x 90 mm cups (open-bottom collision
shells) and a 30 mm cube; unused cups are parked on the floor behind the station. Regenerate it with
`python -m scripts.build_shell_game_scene`. Unlike the shell-game training data, there are no hand occluders,
bowls or textured cups yet.

# Shell game

`shell_game` presents a visible cube, covers it with one cup, performs a complete
scripted shuffle, then asks the robot to lift the cup hiding that cube. The scene,
schedule and sampler derive from Tonghe PR 45 at commit
`653f8bd0a7f0a8b7d4cee5a673d9065be7d8982e`. The scene uses primitive cups and a cube,
plus the usual robot assets.

The default sampler uses three to five cups and two to eight swaps. Its maximum
watch duration is 37.5 seconds, with a minimum 0.6-second reveal and 0.8-second
swap. Reset overrides and replay recordings must preserve the bounded timing,
complete ordered stages, distinct colors and initial scene. Invalid recordings
fail before replay changes physics.

The runtime holds the robot's reset controls through watch and pins the final
scene once at handover. The public methods `watch_phase_active(data)` and
`watch_phase_remaining_s(data)` expose no target identity. Capture the initial
observation before stepping, the full watch timeline, and a fresh final anchor
before asking the policy to act. Only the declared camera pixels and public
prompt belong in policy input; debug state, sampled plans and reward metrics
contain hidden ground truth.

`abc_sim.shell_game.watch(env)` returns ordinary observations for local review.
It does not encode a video or attach temporal input to a policy. The rollout
adapter must explicitly admit the full watch clip, its timestamps and matching
learner replay. A final still or a saved MP4 alone does not meet that contract.

## Scoring

Scoring observes every native physics tick after handover. The selected target
must lift its lowest rim at least 35 mm while upright, with the cube on the table.
The first valid lift terminates successfully; no hold until the episode horizon
is required. Lateral movement alone cannot succeed.

Movement of any other cup by at least 20 mm horizontally, a lift of at least
20 mm, or tilt with world-up cosine below 0.8 is permanent failure. Wrong movement
wins over a simultaneous correct lift. Failure emits both `ever_failed` and
`task_terminated`, so it remains terminal even when the environment's optional
`terminate_on_failure` setting is false. Wrong-then-correct cannot recover reward.
The first terminal result is preserved if a caller continues stepping; a later
setdown or movement cannot reverse success or upgrade failure.

Incidental contact without sufficient displacement does not select a cup.
Displacement is measured from the final scripted arrangement, so small nudges
accumulate. The horizontal choice tolerance reuses the upstream 20 mm lift
tolerance; actual station/gripper qualification must establish that it admits
stable correct grasps. CPU reward tests establish predicate behavior, not that
physical calibration.

## Qualification

The focused asset-independent CPU suite is:

```bash
python -m pytest -q tests/test_shell_game.py
```

It uses the scene's actual primitive cup bodies with a tiny robot to test native
handover and per-tick observation. It also tests full sampled schedules, maximum
duration, replay validation, correct lift, all-cup sweeping, wrong selection,
simultaneous contacts/movement, and a wrong move between control boundaries.

Before training admission, qualify the actual production station and gripper
variants, physics profiles, and declared cameras. Render the initial reveal,
shortest swaps and longest complete watch; verify target visibility and full
clip input identity. Run physical correct/wrong grasps and all-cup sweeping,
then verify actor/learner video token, timestamp, pixel and likelihood parity.
No such rendered, hardware-profile or model-input qualification is implied by
the CPU suite.

The scene can be regenerated with `python -m scripts.build_shell_game_scene`.
Python task runtimes require native single-world stepping.

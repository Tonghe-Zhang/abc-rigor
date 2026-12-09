# Marker capping reward

`rl_cap_marker` uses reward version `marker-cap-broad-approach-max-v3`.
Its score is persistent progress within one episode:

| Component | Credit | Qualification |
| --- | ---: | --- |
| Grasp | 0.1 | Simultaneous opposed finger pinches on the two objects by different arms for 0.05 s |
| Capping | Up to 0.8 | Best jointly valid approach or insertion score; 0.8 requires confirmed seating |
| Placement | 0.1 | The presently capped pair rests on the table, with both objects released and settled, for 0.3 s |

Each earned component persists. Withdrawing or dropping the pen cannot remove
valid partial insertion progress. Repeating the same attempt cannot accumulate
additional credit. Completing placement latches success; partial progress and
confirmed seating alone do not indicate task completion.

## Current candidate and retained score

Let `p` be axial proximity to the mouth, `a` directed angular alignment,
`c` centering, and `d` the legal insertion depth divided by target depth,
bounded to `[0, 1]`. Each candidate uses these measurements from the same
physics tick:

```text
outside the mouth:  candidate = 0.8 × 0.195 × p × a × c
legal insertion:   candidate = 0.8 × (0.195 + d × (0.455 × a × c + 0.25))
confirmed and
currently seated:  candidate = 0.8
invalid geometry:  candidate = 0

retained_capping_credit = max(previous_retained_credit, candidate)
reward = grasp_credit + retained_capping_credit + placement_credit
```

Approach guidance is at most **0.156**. Any qualified positive insertion
exceeds that ceiling, and partial insertion is at most **0.72**. The remaining
gap to **0.8** requires the existing 0.3 s of valid seating with low relative
motion. The aligned, centered insertion curve gives 0.297 at one-quarter
depth, 0.438 at half depth, and 0.579 at three-quarter depth.

The approach candidate requires the writing end to face the mouth
(`axis_cosine > 0.1`), nonpositive tip depth, and bounded object penetration.
Outside-mouth proximity decays over **30 mm**, and approach angular alignment
uses a **45° Gaussian scale**. The radial guidance width is
`collar_clearance + 20 mm × (1 − exp(tip_depth / 5 mm))`, with nonpositive
`tip_depth` outside the mouth. It narrows to the actual collar clearance at
the mouth; the axial taper scale remains 5 mm. A centered, aligned tip 30 mm
outside earns about 0.0574; at the mouth the ceiling remains 0.156.
These are guidance scores; they do not establish insertion history.

The legal insertion candidate retains its **30° angular scoring scale**.
The broader approach does not alter the 20° directed insertion gate or any
physical fit, crossing, penetration or seating condition.

Insertion requires all of the following at the current physics tick:

- Correct directed orientation within 20° and the inserted tapered collar
  and rounded nib fitting the authored mouth, chamfer and bore.
- The tip below the blind-end bound, shoulder depth within tolerance, and
  solved object contact penetration within tolerance.
- A previously observed legal crossing of the mouth, with the nib inside
  the bore at the interpolated crossing.
- A valid directed pose before that crossing and no relative tip or shoulder
  jump larger than two nib radii during a physics tick.

Side entry, reversed insertion, crossing the wall or closed end, an assembled
reset pose, and a large pose jump cannot create insertion credit. Losing valid
unseated geometry clears entry history. Recentering while already inside does
not restore it; the pen must leave and cross the mouth again. These are
per-physics-tick checks with a bounded crossing test, not a continuous swept
collision proof.

The score retains a **whole jointly valid candidate**. It never combines the
best depth from one pose with the best alignment or centering from another.
Physics geometry, contact settings and seating tolerances are unchanged.

## Placement and diagnostics

Retained credit does not grant current placement eligibility. A previously
seated pen can keep 0.8 after uncapping, but cannot earn the final 0.1 until it
is physically capped again, supported, released and settled for the placement
dwell. Bounded soft-contact history after a confirmed seat does not admit a
new insertion candidate or count placement dwell while strict fit is absent.

`current_alignment_insertion_credit` reports the current candidate;
`best_alignment_insertion_credit` and `alignment_insertion_credit` report the
retained capping score. `approach_eligible`, `insertion_eligible`,
`insertion_fraction`, `entry_valid`, `currently_capped`, and `seated_once`
distinguish current geometry from earned history. Existing reward components
and milestone events retain their names and formats.

Reset clears all history and then observes the reset pose. A valid initial
approach can seed a small score, but cannot create grasp, entry, seating or
placement events. Repeated score reads do not advance time or earn reward.
An episode scorer reading the final task reward receives the retained score.
Earlier records with `marker-cap-chamfer-continuity-v1` keep their original
meaning: their partial approach and insertion component was instantaneous.
Records with `marker-cap-valid-progress-max-v2` retain the same joint maximum
semantics, with the earlier 15 mm axial decay, 30° approach angular scale and
12 mm added radial funnel width. Version 3 changes only those three approach
parameters. It retains the 20-second task duration, randomized yaw and spawn
clearance.

The CPU tests prescribe poses in the real MuJoCo geometry and contact solver,
exercise selected actual physics steps, and check native reward routing.
They do not establish policy success rates or production rollout outcomes.
The broader approach is a reward-shaping change; a learning benefit has not
been measured.

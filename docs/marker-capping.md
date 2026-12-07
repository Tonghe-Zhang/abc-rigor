# Marker capping

`rl_cap_marker` is a native MuJoCo prototype. It is registered for isolated
evaluation but has not been added to a training mixture. Dynamic contact
qualification is required before training admission.

The prompt asks the two arms to hold the marker and cap separately, cap the
writing end, and put the capped marker on the table. The two objects remain
independent free bodies. There is no attachment, attraction, pose snapping or
simulated click.

## Objects and randomization

Asset version 2 uses a visibly tapered nose: a 64-sided convex frustum shared
by the collision and visible geometry, ending in a finite, rounded felt nib.
Its base radius retains the sampled `nose_radius`; its tip radius is
`1.15 * nib_radius`, over `insertion_depth - 2 * nib_radius` length.
There is no enclosing cylindrical nose collider. A
shoulder stops insertion at the cap mouth, leaving at least 6 mm of clearance
between the nib and the closed end in sampled products. The nominal clearance
is 15 mm.

The cap retains 24 convex wall sectors, an entry chamfer and a solid closed
end. A 96-segment hollow visual shell smooths its appearance; the collision
view retains the explicit convex pieces. The visible outer shell follows the
sector circumradius, and its inner shell follows the inscribed bore. This
display approximation differs from the collision facets by at most the
24-gon's radial sagitta (under 0.12 mm for sampled products).
Small printed lettering, molded seam overlays, the rear plug and clip are
cosmetic, massless geometry. The clip has **no collider** and supplies no
physical anti-roll effect. Contact dimensionality remains four; the specified
rolling-friction coefficient is therefore inactive.
Cap seams are hollow annular bands with a 0.10 mm surface lift; no cosmetic
disk crosses the open bore.

| Property | Sampled range |
|---|---|
| Marker length | 140–180 mm |
| Barrel diameter | 20–26 mm |
| Barrel shape | Round, hexagonal or octagonal |
| Cap length | 38–55 mm, increased when needed for nib clearance |
| Insertion depth | 22–32 mm |
| Radial fit clearance | 0.8–1.5 mm |
| Wall thickness | 2.5–3.5 mm |
| Nib radius | 2–3 mm |
| Sliding friction input | 0.45–0.95 |
| Appearance | Independent colors, small plain/stripe/micro-grid print accents, matte/satin/gloss finishes |
| Initial layout | Either starting side, full-circle tabletop heading, bounded separated positions |

Dimensions are sampled together to keep each product physically compatible.
Marker and cap total masses, outer dimensions, shoulder position and seated
nib/end clearance are preserved across the version-2 change. The marker's
inertia and center of mass are recomputed from the new frustum and its
volume-proportional mass share; they are not pinned to the cylindrical asset.
Recompilation applies geometry, dynamics
and material changes; a JSON replay restores the exact sampled product and
poses. Robot and station inertias are preserved from the compiled base scene.
Effective pair friction also depends on the other contacting surface and the
selected physics profile.

Replay metadata requires `marker_cap_asset_version: 2`; version-1 episodes
fail explicitly instead of silently acquiring the new shape. The constructor
fields and seeded dimension sampling remain stable. Existing label-style
names select small print accents, never a large wrapped checker pattern.

## Reward

The reward is additive and bounded by 1:

| Component | Maximum | Earned by |
|---|---:|---|
| Dual grasp | 0.1 | Both objects simultaneously pinched by different arms for 0.05 s |
| Alignment and insertion | 0.8 | Directed approach, legal mouth entry, contained insertion and confirmed seating |
| Table placement | 0.1 | A currently capped assembly released and settled on the table for 0.3 s |

The dual-grasp credit remains earned after contact is lost. Grasp is not a hard
prerequisite for the other components: a valid table-assisted insertion can earn
0.8, and a completed placement without the grasp milestone can earn 0.9.

Before seating, let `I` be the fraction of valid insertion depth. Let `A` be a
directed angular Gaussian with a 30-degree scale, `C` be lateral centering, and
`G` be proximity to the open mouth. The approach corridor narrows as the tip
reaches the mouth. Then:

```
J = G * A * C * (0.30 + 0.70 * I)
insertion_credit = 0.8 * (0.65 * J + 0.25 * I)
```

After confirmed seating, insertion credit becomes 0.8 and remains earned even
if the cap subsequently slips off. Partial approach and insertion scores are
not accumulated across time. The last 0.1 requires the cap to be physically in
place during the placement event. Task completion requires that placement event.

Alignment is directed: reversing the cap or presenting the rear of the marker
does not give a correct-axis score. Positive insertion credit requires observed
outside-to-mouth entry and containment of the inserted tapered nose and nib, not just
the position of a tip point. Large unobserved jumps, side-wall passage, closed-end
approaches and withdrawal invalidate the current entry.

Seating requires a stable relative pose for 0.3 s, the shoulder at the mouth,
the writing end inside, and a directed angle within 5 degrees. The allowed
shoulder overlap and signed-contact penetration share the per-product bound
`min(wall_thickness / 4, radial_clearance / 2)`. The radial containment check is
separate and uses the inscribed bore.
The evaluator binds nose dimensions through named base/end sites and
interpolates the radius of inserted frustum cross sections. Reward weights,
entry chronology, dwell durations and penetration tolerances are unchanged.

## Simulation timing and validation

The evaluator observes every native physics tick. Geometry, contact force and
body-origin velocity are read from the same solved stage. Reading integrated
`qvel` alongside cached post-`mj_step` geometry would mix stages; the evaluator
instead uses read-only `mj_objectVelocity` with `mjOBJ_XBODY`. It does not call
`mj_forward` and overwrite the solved contact evidence.

The default scene uses a 2 ms physics step. A smaller step is a qualification
candidate, not an assumed remedy. The policy action clock remains independent.
Tests must distinguish:

- Prescribed-pose reward tests with real solved contacts.
- Dynamically simulated force fixtures without per-tick object pose rewriting.
- Physical finger rigs, reporting actual transmitted force and gripper slip.
- Full robot scene resets and eventual robot-controlled rollouts.

Check signed contact distances, geometric wall crossings, contact force spikes,
energy, relative motion and warnings. Finite state or the absence of MuJoCo
warnings alone is not evidence of stable physics. Stronger fixture constraints
are a different test condition, not a correction to an earlier failure.

No validation to date establishes reliable task completion by a learned policy.

Version-2 focused checks pass 57 reward cases, five scene/replay cases and 14
asset-fidelity cases. They include genuine cone contact, absence of the old
enclosing-cylinder contact, valid tapered insertion, illegal entry directions,
mass preservation, exact replay, explicit rejection of version-1 replay and
visual-only rays through the open bore to the inner end.
These CPU checks do not constitute sustained-load qualification of version 2.

The frustum-aware physics suite adds four checks that material probes lie within
the actual compiled nose mesh or rounded nib. Its first version-2 run had 26
passes, two expected failures and one strict unexpected pass: the 4 mm lateral
offset now met the existing finite-state, warning and penetration bounds. That
case is now an ordinary regression test. It does not establish successful
seating under lateral load. The 8-degree skew and configured 5 s, 20 N squeeze
still fail their existing bounds. Failure-onset times and overlap magnitudes
were not remeasured in this suite.

Next qualification work is ordered as follows:

1. Measure actual force transmitted by YAM's coupled gripper fingers; qualify
   controlled insertion at low load before stronger load and jam tests.
2. Separate finger/object, table/object and cap/marker contact compliance.
   Measure all three contact categories during insertion and slow set-down.
3. Test a real anti-roll clip or flat. The current decorative clip and inactive
   rolling-friction coefficient do not supply rolling resistance.
4. Repeat sustained loading, wrong-end and skew tests at 2/1/0.5 ms with equal
   physical duration, followed by release, randomized resets and actual YAM
   insertion-and-placement trajectories.

## Measured version-1 prototype limits

The 2026-12-07 native CPU study uses MuJoCo 4.0.1 and the
`round2_low_friction_v1` profile. It separates a compliant force fixture,
independent contact-driven fingers, and full YAM scene resets. These results
use the version-1 cylindrical nose and remain historical evidence; they do
not qualify version 2. Material probes now follow the actual frustum; the
historical solid-overlap measurements below have not been rerun.

| Case | Result |
|---|---|
| Aligned 5/10 N, 2 ms, configured 5 s hold | Bounded and seated for about 4.98 s actual loading; peak pair overlap 0.024 mm |
| Aligned 20 N, configured 5 s hold | Fails at 2/1/0.5 ms; peak pair overlap 6.426/5.291/1.069 mm |
| 8-degree skew, 10 N | 19.827 mm pair overlap |
| 4 mm lateral jam, 10 N | 3.530 mm pair overlap |
| Physical finger insertion | Genuine grasp and seating earn 0.9; pair overlap 0.00593 mm, but finger/cap overlap 2.293 mm |
| Extended physical grasp | Cap slips to 22.229 mm insertion depth; current fit and placement are false |
| Physical finger free-release stress | 6.131 mm marker/table overlap; no placement credit |
| 100 full-scene seeds, 2 s each | Finite, no warnings or earned milestones, bounded tabletop envelopes; 80 caps still rolling above 0.25 rad/s |

Short configured 0.4 s load holds pass some cases that fail during continued
pushing. At 20 N and 2 ms, the first penetration-limit violation occurs about
0.506 s after the measured sustained-load onset; the peak solved contact-force
sum reaches 35.686 kN. This is numerical instability, not a realistic force.
Neither finite state nor absent simulator warnings catches it.

The force fixture measures and applies control at each object's inertial center
of mass. Earlier fixtures with stale or noncollocated feedback are historical
confounded evidence. They must not be mixed with corrected measurements.
The physical-finger fixture is also distinct from YAM's single gripper actuator
and equality-coupled fingers; actual transmitted force is about 5.23 N in its
seated case.

Version-1 focused validation had 56 reward tests and four scene tests passing. Its
physics suite had 22 passes and three strict expected failures documenting skew,
lateral jamming and sustained 20 N loading. Version-2 results are recorded above.
The task is not admitted to a training mixture. Sustained/off-axis contacts,
finger/table compliance, cap rolling, actual YAM manipulation, and reliable
capped table placement remain qualification work.

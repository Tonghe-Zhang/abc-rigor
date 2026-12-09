# Functional acquisition rewards

These native single-world observers consume every solved physics tick. They add
retained acquisition milestones while preserving the existing task completion
and termination predicates. Reset clears all acquisition history. Re-reading a
score never advances its history.

## Tongs pick and place

Revision: `abc-tongs-pp-functional-acquisition-v1`.

For `N` requested targets:

`reward = 0.2 * acquisition_earned + 0.4 * carried_count / N + 0.4 * placed_count / N`.

The acquisition credit is earned once and retained after dropping the tool.
Genuine target lift credit remains retained; current valid placement credit
still requires the existing transport, support, release and resting conditions.
Direct robot contact cannot turn a fresh hand-carried target into a valid tool
lift without first returning it to support. Incidents remain recoverable and
nonterminal.

Acquisition requires:

- Opposed fingers of **one** robot gripper bearing on **different** handle halves.
  Each finger must contribute at least 0.02 N normal load. Contacts must lie on
  the outward handle web, within its central 80% longitudinal half-extent and
  full measured height (0.5 mm geometric tolerance), with at most 2 mm penetration.
- Contact normals directed inward on the two outer faces and opposed within
  60 degrees. The measured hinge axes and contact lever arms must produce
  closing head-gap torques.
- During that continuous pinch, ordinary gripper motion must change both the
  finger-body span and head-body separation by at least 0.5 mm in the same
  direction, with a head/span response ratio from 0.25 to 8. This does not
  require a reversal or an open-close routine. The evidence may be accumulated
  while the tool is still on the table, but acquisition credit cannot.
- A subsequent continuous 0.15-second hold at least 15 mm above the reset root
  height, supported by that gripper with at least half the tool's weight in
  upward contact force. Any external contact outside the qualified handle
  contacts disqualifies the hold, including table, another hand, hub or head
  contact. Tool self-contact is allowed.

The actuation evidence resets when the qualifying handle pair is lost. This
conservative check can miss a useful static hold if the observer never saw
enough ordinary closing motion. A one-half pickup, two separate hands, hub/head
clamping, bracing, and a momentary touch do not earn acquisition credit.

Telemetry preserves the pack's existing target and phase fields and adds:

| Field | Meaning |
|---|---|
| `functional_acquisition_earned` | Retained boolean milestone |
| `functional_acquisition_eligible` | Current qualifying hold |
| `functional_acquisition_holding_arm` | Left `0`, right `1`, or unqualified `-1` |
| `functional_acquisition_actuation_verified` | Current per-arm coupling evidence |
| `functional_acquisition_dwell_seconds` | Current per-arm unsupported hold duration |
| `reward_components` | Separate `acquisition`, `lift`, and `placement` values |

The old helper for a two-hand grasp is not used for this registered task.

## Mug hanging

Revision: `abc-mug-hanging-v3-sequential-grasps`; the public evaluator registration
remains `mug_on_rack_v2`.

The public task fixes three mugs:

`reward = 0.1 * distinct_grasps_earned + 0.7 * currently_hanging / 3`.

Each physical mug can earn one retained 0.1 bonus. After crediting mug A, the next
distinct mug can earn a bonus only after **A** satisfies the existing fully
threaded, rack-supported, released, stable 0.5-second hanging predicate. Another
mug's hang cannot unlock A's successor. There is no fixed ordering. Simultaneous
eligible candidates are resolved by mug index, one credit per physics tick.
A grasp that ended before unlocking is not credited retroactively; a grasp that
is still continuously eligible when the gate opens may qualify.

The useful grasp requires:

- Both fingers of one gripper, each carrying at least 0.02 N normal load, with
  opposed contact normals within 60 degrees and at most 2 mm penetration.
- At least 15 mm lift from the reset body height and upward gripper force of at
  least half the mug weight. Other support or another hand disqualifies it.
- Relative mug-to-wrist speed no greater than 0.03 m/s and 0.5 rad/s, sustained
  with the contact and visibility conditions for 0.2 seconds. Grasping across
  the rim or another useful part of the mug can qualify.
- The handle aperture faces the **holding arm's wrist camera** within
  60 degrees, lies 4–60 cm away, and fits within the central square of the
  vertical field of view with a 10% margin. Nine rays must reach the aperture
  plane, and at least three of four actual visual-material boundary samples
  must be visible. World-up orientation alone is not used as visibility proof.

The collision aperture is used for threading and safe opening samples. Material
visibility is measured on the **visual** meshes because collision decomposition
can narrow the visible opening. Ray tests use visible geometry groups 0–2;
invisible collision group 3 does not create a visual occluder.

Current hanging reward can be lost when a hang is disturbed; earned grasp
bonuses remain. Completion still means all three mugs are properly hung, even
if the grasp observer missed an earlier bonus. Internal one- or two-mug fixtures
retain 0.1 per grasp and normalize the 0.7 hanging allocation by their active
count; the public recipe does not allow those reduced counts.

| Field | Meaning |
|---|---|
| `mug_grasp_earned` | Retained per-mug boolean array, shape `[1, N]` |
| `num_mug_grasps_earned` | Retained count, shape `[1]` |
| `mug_grasp_eligible` | Current qualified per-mug grasp, shape `[1, N]` |
| `mug_grasp_lock_index` | Credited mug awaiting hanging, or `-1` |
| `mug_grasp_holding_arm` | Current arm per mug: left `0`, right `1`, none `-1` |
| `mug_handle_visible_to_holding_wrist` | Candidate-grasp visibility per mug/arm |
| `mug_grasp_dwell_seconds` | Current qualifying duration per mug/arm |
| `num_mugs_hanging`, `mug_qualified_pegs` | Existing authoritative hanging milestones |
| `reward_components` | Separate `grasp` and `hanging` values |

## Qualification boundaries

Focused tests cover ledger retention, identity-specific unlocks, reward bounds,
direct-hand anti-cheat behavior, false contact provenance, transient contact,
occlusion, frame orientation, and reset. Native contact fixtures exercise solved
loads and ordinary tong closing; controlled pose changes isolate unsupported
holds. These fixtures are not robot policy trajectories.

Two retained oval tong variants are additionally compiled from their own
parameter files and source modules with the existing rigid-head conversion.
Their wide-pad fixtures qualify ordinary closing and an unsupported hold, and
preserve credit after release. These asset-dependent tests skip when no local
pack is configured. They do not establish production narrow-family calibration
or a full randomized robot-servo rollout.

Owned mug assets are checked at both public scale limits, for every allowed
style and both wrist camera frames. Native software-rendered visibility views
can be inspected independently of the physical contact fixtures. Those pose
interventions establish visibility behavior, not that a policy can reach the
pose or acquire the mug there.

The acquisition predicates do not change physical gains, contacts, action
execution, reward coefficients elsewhere, or episode termination. A full
randomized task rollout with the final runtime remains separate qualification.

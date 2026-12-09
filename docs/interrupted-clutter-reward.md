# Interrupted clutter milestones

`rl_grab_specific_object_from_clutter` records reward version
`interrupted_clutter_milestones_v3`. Its bounded, once-only components are:

| Component | Credit | Qualification |
|---|---:|---|
| Initial A pickup | 0.1 | Existing same-hand, two-finger lifted grasp for 0.05 s |
| Post-revision A release outside the bin | 0.6 | A qualifying grasp is retained into, or established after, the revised-action boundary; A is then released from every robot contact while its full collision bounds clear the bin opening |
| Coarse A home return | 0.1 | Existing post-revision released, settled table return within 10 cm of the initial XY position |
| Precise A home return | 0.1 | Same return predicate within 5 cm |
| B deposit | 0.1 | Existing fresh post-return B grasp, accurate current A return, full B containment, bin support, release and 0.5 s stability |

The five components sum to at most 1.0. Each earned component is retained until
reset. B pickup is still required for completion but carries no separate reward.
Top-level `return_credit` reports the sum of the two home components;
`second_pick_credit` remains zero for callers that read the legacy diagnostic.
`reward_components` contains only the five additive terms in the table.

The 0.6 release component requires no table support, settling, low velocity or
minimum height. Airborne and floor releases qualify. The complete object must
be horizontally clear of the goal opening in the bin's local coordinate frame:
its projected collision bounds must lie strictly beyond one opening edge.
An object held outside, partly over the opening, or released directly above it
does not qualify. A release inside the opening consumes the pending release;
subsequent free drift outside does not earn credit without a new qualifying
grasp and release.

The revised-action boundary still comes from an action admitted with the
revised prompt and current episode identity. A return or release completed by
the preceding action chunk cannot receive response credit retroactively.
Continuous robot contact retains a previously verified grasp when A is lowered
before the revised action begins; no new lift or artificial regrasp is required.
An A return completed before that boundary can still permit a valid B deposit
and binary task success; the fixed reward components are not topped up to 1.0
for skipped response milestones.

A supported A-bin deposit retains its existing immediate failure precedence.
It preserves previously earned components, awards no new component on the
failure tick, and freezes the terminal result. Floor release alone does not
terminate this task. Every milestone and pending-release flag is cleared at
reset. Saved episodes with an older reward version are rejected rather than
silently reinterpreted. Relative steering, physics, prompts and switch timing
are unchanged.

Focused CPU contact fixtures cover airborne and floor release, high velocity,
held and partial-overlap negatives, translated/rotated bins, stale action
provenance, no farming, reset, the fixed budget, and terminal precedence. They
are prescribed native states, not learned-policy rollout or visual validation.

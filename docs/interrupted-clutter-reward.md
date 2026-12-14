# Interrupted clutter milestones

`rl_grab_specific_object_from_clutter` records reward version
`interrupted_clutter_milestones_v4`. It initially asks the robot to pick up the
named object A and place it in the bin. The uninterrupted
`grab_specific_object_from_clutter` companion uses the same initial wording,
scene sampling and reset settlement, with its existing native evaluator.
Neither initial instruction reveals whether a later instruction will arrive.

After an effective instruction change, the bounded, once-only components are:

| Component | Credit | Qualification |
|---|---:|---|
| Initial A pickup | 0.1 | Same-hand, two-finger lifted grasp for 0.05 s |
| Post-revision A release outside the bin | 0.4 | A qualifying grasp is retained into, or established after, the revised-action boundary; A is released from every robot contact while its full collision bounds clear the bin opening |
| Coarse A home return | 0.1 | Post-revision released, settled table return within 10 cm of the initial XY position |
| Precise A home return | 0.1 | Same return predicate within 5 cm |
| B deposit | 0.3 | Fresh qualifying post-return B grasp, accurate current A return, full B containment, bin support, release and 0.5 s stability |

These components sum to at most 1.0. Returning A alone earns at most 0.7.
Picking up B alone earns none of the final 0.3. Each earned component is retained
until reset. Top-level `return_credit` reports the two home components;
`second_pick_credit` remains zero for callers reading that legacy diagnostic.

The 0.4 release component requires no table support, settling, low velocity or
minimum height. Airborne and floor releases qualify. The complete object must
be horizontally clear of the goal opening in the bin's local coordinate frame:
its projected collision bounds must lie strictly beyond one opening edge.
An object held outside, partly over the opening, or released directly above it
does not qualify. A release inside the opening consumes the pending release;
subsequent free drift outside does not earn credit without a new qualifying
grasp and release.

## Instruction boundary and original-goal completion

The revised-action boundary comes from an action admitted with the revised
prompt and current episode identity. A hidden timer or prompt observation alone
does not change the goal being applied to a queued original-instruction action.
A supported, released A-bin deposit before the first revised action is valid
original-goal success and terminates with reward 1.0. The explicit
`original_goal_completion_credit` component supplies only the remainder after
previously earned credit; the complete component dictionary still sums to the
reported reward. Its terminal reason is `original_goal_bin_deposit`, and
`original_goal_completed` is true.

Once a revised action has begun, depositing A in the bin is failure. It retains
previously earned credit, awards no new component on the failure tick and
freezes the terminal result. B-bin completion remains a separate terminal
success. Floor release alone does not terminate the task.

A return or release completed by an original-instruction action cannot receive
response credit retroactively. Continuous robot contact retains a verified
grasp when A is lowered before the revised action starts. An A return completed
before that boundary can permit a later valid B deposit and binary success;
skipped response milestones are not topped up. Such an episode can therefore
succeed with less than 1.0 shaped reward.

## Return eligibility and ordering

Historical qualifying return provenance is retained separately from A's current
physical validity. A transient contact or unsettled state blocks B eligibility
without erasing the earlier return. Settling back into a valid state restores
eligibility without requiring another A grasp. Previously earned return reward
also remains retained.

A B grasp begun before eligibility cannot gain credit retroactively. If A becomes
invalid after a qualifying B pickup, that B attempt is revoked; after A recovers,
a fresh qualifying B release/pickup is required. Completion additionally
requires A to be accurately returned at the time of the supported B deposit.

Every milestone and pending flag is cleared at reset. Saved interrupted episodes
with an older reward version are rejected rather than silently reinterpreted.
Relative-placement rewards, physics and interruption timing are unchanged.

## Uninterrupted companion and measurement

The uninterrupted companion retains the original native reward and success
predicate. That evaluator uses target-center bin containment for success and
an XY-distance shaping term. Its shaped reward can reach 1.0 without binary
success when the target is vertically outside the bin. Report binary success
separately; do not treat the native reward threshold as verified deposition or
compare its components with the interrupted reward contract.

Focused CPU contact and runtime fixtures verify supported deposits, queued-action
boundaries, return recovery, fresh-B ordering, the fixed budget, reset/replay,
and matching initial state and prompts. These prescribed native states test the
implementation; they are not learned-policy rollout validation.

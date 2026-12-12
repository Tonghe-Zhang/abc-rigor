# Linear finger collision geometry

`linear_4310.json` reuses the 14 convex parts per finger from one-model's
`one_model/sim/abc/models/gripper_collisions/linear_4310.json`, pinned in its
`provenance` field. The source STL hashes are identical to the tongs asset
pack's linear fingers. The MIT license is retained here.

The four original `*_pad` names identify the distal pieces. The other pieces
are named `*_pad__<part>`, remain on their original fingertip bodies, and use
the original pad contact properties. All pieces receive explicit tong pairs.
Reward ownership is based on those fingertip bodies and is unchanged.

The original meshes, visual transforms, body inertias, joints, gains, spring,
and friction calibration are preserved. These are convex approximations of
individual solid sections, not exact triangle-mesh collision. They preserve
the opening filled by a single hull; they do not establish equivalent grasp
dynamics or recover historical rewards.

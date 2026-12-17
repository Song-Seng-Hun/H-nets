# Action contract

leGamer’s capture and live backends use Action with 112 physical keyboard and mouse channels. The leGamer and H-nets registries use the same channel asset and check its SHA-256 before accepting it. Channel IDs represent physical controls, including side-specific modifiers. A registry channel is available to an actuator only when the driver and the deployment contract support it.

## Recording and learning

`ActionState`, `ActionStep`, and `ActionChunk` carry the state, motion and commands used during execution. `MotionSpec` declares the units, limits and coordinate transform. `UI_PIXEL` uses physical client pixels. `GAME_RAW_COUNTS` uses relative input counts and requires a Raw Input observer during recording. Motion must be finite and within the declared range.

`ActionLabel` records a supervised observation with an explicit mask of observed channels. It has no execution lease or authority. The label compiler uses only causally available frames and events. Unknown input state, partial intervals and observation gaps are masked. Video-only capture uses the same dataset schema and leaves its action targets unsupervised.

Mixed datasets and offline RL check their action contract against the policy. AWR and clipped PPO score the first executable Action slot. Checkpoints store the policy updates separately from the frozen language model. Existing serialized format and registry IDs in the continuous recordings and checkpoints identify their on-disk schemas.

## Execution

The execution controller validates the target, focus, geometry, lease and capability mask before submitting input. It rounds to device units and commits its fractional carry after successful submission. Dropped or canceled steps do not consume carry. Cleanup releases only inputs owned by the execution path. An execution receipt records the submission result. The observed response is recorded separately when available.

An Action chunk can be serialized for transport between model and actuator processes. A recording label cannot be submitted as a plan. Foreign input and stops remain subject to the controller’s ownership and interrupt rules.

## Handover and model readout

Handover snapshots carry Action state. ActionHead and the hierarchical Action head use the same carrier and share the physical channel registry. Older discrete-head checkpoints require retraining.

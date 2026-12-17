# Action device contracts

`action-v3` keeps its existing112-channel KBM carrier. The desktop logical
profile `kbm_pen-v1` adds8 typed sidecar fields, rather than categorical keys.
Central Platon remains1024-wide. Default `pen_enabled=False` instantiates the
original `HierarchicalActionHead`; `with_pen_adapter(base)` returns that exact object,
without additional parameters, RNG draws or model kernels. Existing112-channel
datasets/checkpoints and the default CUDA Graph path retain their layout.

## Pen opt-in

Use `UnifiedPlatonModel(...,pen_enabled=True)` for separately trained pen data.
The wrapper adds a zero-init8-to-input projection and8-field readout. Pressure
and twist are normalized0..1, tiltX/Y -1..1, followed by contact, range,
barrel and eraser boolean flags. `PenValues.from_pointer` converts Windows
pressure0..1024, tilt-90..90 and rotation0..359; it rejects invalid raw values.
`NO_PEN` disables all8 fields; normalized input and loss contributions are0.
`PEN_ENABLED` enables all8. `pen_loss` uses masked continuous errors, cyclic
twist error and flag BCE. Contact output requires range; inactive ticks emit0.
This does not implement tablet capture or `InjectSyntheticPointerInput`.

leGamer `UnifiedPlatonPolicy(...,pen_enabled=True)` carries the same pen data
through real policy input, future forecast, loss, checkpoint metadata and
`PenActionChunk` prediction. Its optional dataset columns are:

| Column | Contract |
| --- | --- |
| pen_state_json | Complete `PenValues.to_dict()` JSON |
| pen_state_available_ns | Integer0..decision_ns; observation availability |
| pen_observation_mask | 8 booleans; false means unknown/ignored |
| pen_target_json | Complete target pen state for that tick |
| pen_label_mask | 8 booleans; combined with future-label validity |

Legacy rows omit these columns. Target columns are supervision only; future
targets are never fed as current observations. Native pen execution is refused
before arming because no verified PT_PEN driver exists. Mouse artifacts cannot
silently load pen weights or drop active pen labels. Pen artifacts require an
explicit pen-enabled receiver.

## Registry and host switching

`hnets.action_devices` is the canonical purePython contract. The identical
`legamer.core.action_devices` copy lets leGamer core stay independent of Torch
and H-nets installation. Change canonical bytes then sync; the parity test
guards drift. Cross-package artifacts cross as JSON via `DeviceArtifact`.

| Device | Schema | Driver scope |
| --- | --- | --- |
| desktop | kbm_pen-v1;112KBM+pen8 | leGamer SendInput for KBM; no PT_PEN |
| gamepad | xinput_analog-v1;4sticks+2triggers+14buttons | Typed non-live stub |
| vr_6dof | openvr_6dof-v1;3poses+8analogs+14buttons | Typed non-live stub |

VR poses use metres and unit XYZW quaternions in the declared local-stage frame.
`DeviceArtifact` fixes schema/hash, capability vector, central width and trained
status. A non-live stub cannot be armed for native execution. `trained` is a
host-validated attestation, not cryptographic provenance of arbitrary JSON.

`ActionSwitchCoordinator(factory,host_authority=object(),allowed_targets=...,
cooldown_ms=500,native=False,central_owner=...)` is an explicit single-owner
session API. In leGamer use `desktop_pair(policy,controller)` for the current
unified Platon action outer and `stub_pair('gamepad'/'vr_6dof')` for typed stubs.
The host retains the opaque authority object. Expose only the bound
`system2_switch(target,authority=...)` tool to host instruction handling.
System1 signals1/2/3 select desktop/gamepad/VR only after
`arm_system1(True,authority=...)`, and obey the same whitelist/cooldown.

Switching invalidates the old epoch, stops dispatch, releases outgoing owned
effects, validates a quiescent incoming pair, resets its Action outer and then
publishes the pair. Failed release, validation or reset leaves dispatch stopped.
Central state is never reset/copied/replaced. `decode(...,epoch=epoch)` and
`dispatch(command,epoch=epoch)` reject stale epochs; decode/execution errors
stop and clean up. Call through this owner rather than concurrently calling the
old policy or executor. This is not a distributed3-process IPC hot-swap protocol.

## Verification scope

CPU tests exercise pointer bounds, JSON/codec round-trip, mouse identity,
pen gradients/masks, the real Platon policy, artifact rejection, fake executor
cleanup and preserved central state. No live tablet/gamepad/VR input is tested.
The unchanged default112 carrier does not require a changed-wire GPU benchmark;
do not present CPU compatibility as a fresh50ms timing measurement.


Review limitations: the device pair/coordinator is an explicit library API with
no production async-runtime switch caller yet. No recorder writes pen columns;
tests supply typed optional columns. Pen policies can run through offline policy
APIs, but the async execution runtime refuses them at model startup in every
mode. The coordinator-owned OuterActionSession is the sole decode owner during
pair use; do not alternate it with direct policy.predict_chunk. Its state and
the policy bundle are not a shared continuous inference state; a production
caller must integrate one state owner before combining those entry points.

## Action-v3 wide motion

`HierarchicalActionConfig.motion_axis_range=(256.,256.)` and
`anchor_layout='uniform9'` preserve the81-anchor default,32px residual and legacy
state_dict keys/shapes. Per-axis normalization uses the declared range.
`anchor_layout='multiscale13'` uses169 anchors, with normalized knots
0, ±1/24, ±1/8, ±1/4, ±5/12, ±2/3, ±1. For range768 these are
0, ±32, ±96, ±192, ±320, ±512, ±768. Derived nonpersistent `anchor_half`
buffers bound residuals using the larger adjacent half-cell, rounded outward
for the nonuniform grid to avoid FP32 coverage gaps. Motion clamps per axis;
materialize requires an exact matching MotionSpec, including the state profile.
The pen wrapper exposes the same half-cell buffer for its shared mouse loss.
Wide-head weights have different shapes and need training; no silent migration.

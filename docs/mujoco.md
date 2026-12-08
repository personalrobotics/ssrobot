# MuJoCo runtime

`ssrobot.mujoco.MujocoRuntime` simulates a robot package in MuJoCo behind the
`Runtime` protocol ([contracts.md](contracts.md)).

`MujocoRuntime` is the execution mechanism, not the user session. An application binds
it to a `RobotDescription` through `RobotContext`, which owns lifecycle, validation,
command ownership, snapshots, and tracing.

Install it with the `mujoco` extra, which pins MuJoCo exactly:

```sh
uv add "ssrobot[mujoco]"
```

```python
import ssrobot
import ssrobot.demo
from ssrobot.mujoco import MujocoRuntime

# The example arm installed with ssrobot (examples/packages/mujoco_arm in a clone).
package = ssrobot.load_package(ssrobot.demo.example_files()[0])
runtime = MujocoRuntime(package)  # starts at the package's "home" keyframe
arm_q = ssrobot.ObservationRequest(channels=("arm_q",))
with ssrobot.RobotContext(package.description, runtime) as ctx:
    start = ctx.observe(arm_q).readings[0].value
    move = ssrobot.JointTrajectory(
        group="arm",
        joints=("shoulder", "elbow", "wrist"),
        time_from_start_ns=(0, 1_000_000_000),
        positions=(start, (1.0, -0.5, -0.5)),
    )
    status = ctx.run_until(ctx.submit(move), max_ticks=2_000)  # steps simulated time
runtime.mapping                 # how the package was resolved and bound, once opened
```

The wheel also carries a second example robot for grasping: `example_files("ur5_like")`
returns a six-joint arm with UR5's kinematics and a parallel gripper, and a table scene
with a 5 cm box on it (`examples/packages/ur5_like` and `examples/scenes/table.xml` in a
clone). The three-joint arm cannot move its hand in a straight line at a fixed
orientation; this one can, as ssgrasping's approach and lift need. It is built from
primitive shapes, and `scripts/derive_ur5_like_gains.py` derives its servo gains.

Without the extra, `import ssrobot.mujoco` fails with an `ImportError` that names it.
Core `ssrobot` never imports MuJoCo, and the dependency gate checks both rules.

## Status

Implemented:

- lifecycle, the mapping from the description to the compiled model, and the manual
  clock (#14);
- joint, trajectory, gripper, and chunk commands, and joint-state and gripper-opening
  channels (#15);
- joint effort, poses, wrenches, and RGB and depth images (#16);
- scene composition and declared attachments (#17);
- snapshots and planning scenes, built on sscbirrt's native MuJoCo scene (#18).

Still to come:

| Issue | Adds |
| --- | --- |
| #85 | Base twist commands, for Opendubs |
| #108 | A kinematic (no-dynamics) mode, where an attached object is carried by copying its pose |

Robot-neutral grasp and release decisions belong to
[ssgrasping](https://github.com/personalrobotics/ssgrasping), above this runtime.

There is no explicit reset: every `open` starts from the same state, so a new context
is a reset. The runtime never exposes MuJoCo's `MjModel` or `MjData`.

## Construction

`MujocoRuntime(package, *, substeps=1, keyframe=None, profile=None, goal_tolerance=0.01,
settle_ns=1_000_000_000, scene=None, scene_root=None, attach_tolerance_m=0.01,
attach_tolerance_rad=0.1, contacts=(), controller=None)`
only checks its arguments. It compiles nothing and starts no thread:

- `substeps` must be a positive integer (`invalid_substeps`).
- `goal_tolerance`, `attach_tolerance_m`, and `attach_tolerance_rad` must be finite and
  non-negative, and `settle_ns` a non-negative integer (`invalid_argument`). See
  *Trajectories* and *Scene and attachments*.
- `scene` is a path to an MJCF file of task objects, read at open with every file it
  depends on, under `scene_root` (the scene file's directory by default).
- `controller` is a `StepController`: an object with `begin_tick(model, data)`,
  `after_step1(model, data)` and `after_step2(model, data) -> bool`, or the argument is
  refused (`invalid_argument`). See *Execution*.

## Opening

`open(description)` fails, before the context accepts anything, with:

| Code | When |
| --- | --- |
| `unsupported_model_format` | The profile's `model` is not MJCF, or no model is named and the package has no MJCF model. URDF is never converted. See *Model*. |
| `ambiguous_model` | No model is named, the canonical model is not MJCF, and the package has several MJCF models. |
| `stale_description` | `description` is not the package's description. |
| `package_changed` | The package on disk is no longer the one that was loaded. The package is loaded again from its root under the same containment rules, and every recorded file is compared, by hash, with what the `RobotPackage` recorded. That covers the manifest, the model, includes, and assets, before and again after MuJoCo compiles. A changed, missing, or new file, or a path that now escapes the root, fails, naming the path. |
| `unsupported_backend_version` | The installed MuJoCo distribution, the loaded module, or the compiled library is not exactly `MUJOCO_VERSION` (4.0.1). This is the version sscbirrt's native adapter is built against. |
| `model_compile_failed` | MuJoCo cannot compile the model. |
| `invalid_scene` | The scene or a file it depends on cannot be read or compiled with the robot. Or it refers to a file by an absolute path, or through an element whose files the scene cannot resolve (see *Scene and attachments*). Or it has a top-level body that is unnamed, or a free joint anywhere but alone on a top-level body (see *Scene and attachments*). |
| `scene_escape` | A file the scene depends on resolves outside `scene_root`, by `..` or through a symlink. Nothing is compiled. |
| `scene_conflict` | A scene name repeats one of the robot model's. |
| `invalid_timestep` | The model's timestep is not a whole number of nanoseconds. |
| `model_mismatch` | MuJoCo's compiled model disagrees with the description (see *Mapping*), or the start keyframe disagrees with the named configuration of the same name (`configurations[<name>]`; see *Start keyframe*). The path names the entity. |
| `unknown_keyframe` | `keyframe` names no keyframe in the model. |
| `invalid_initial_state` | A joint starts more than `START_TOLERANCE` outside its limits, in the keyframe or in the model's default state. The path names the joint. |
| `unknown_profile`, `ambiguous_profile` | `profile` names no `mujoco` profile of the package, or none is named and the package has several. |
| `invalid_profile` | The profile is not valid TOML or not a valid `ssrobot.MujocoProfile`. It also fails if it names a model the package lacks, a gripper the description lacks, an actuator the model lacks, or a gripper actuator that is not a position servo, or if no opening in [0, 1] is within every actuator's control range. The path names the file and entry. |
| `actuator_alias` | An actuator would serve resources the context treats as separately owned, so two owners could write the same control. A gripper actuator must move only joints the gripper declares: through its joint, or every joint of its fixed tendon. Two confirmed capabilities with disjoint resources may never share an actuator. |

Any failure closes the runtime and leaves no mapping. Each open attempt discards the
previous session's mapping, and a closed session keeps its own, so `mapping` is always
the result of the latest successful open or unavailable (`not_open`).

On success the runtime starts in its start keyframe, if any (see *Start keyframe*), or
else the model's default state. Every
joint position servo is then set to hold its joint where it is, rather than drive it to
the position a control of 0 would give. A joint starting just past its stop, within
`START_TOLERANCE`, is observed where it is and held at the stop. The runtime reports this `RuntimeInfo`:

- runtime `mujoco`, with its version naming ssrobot and MuJoCo;
- clock mode `manual`, on clock `mujoco:<robot>`;
- the description's fingerprint;
- the declared commands and channels it confirms (see *Binding*);
- the scene's objects, fixtures, and articulated objects, if it has a scene;
- the trajectory contract: a fixed period of `substeps × timestep`, one step, with
  `linear` interpolation.
- guard support for every group it confirms for joint trajectories: every bound wrench
  channel, with tare, every confirmed gripper-opening channel, and every confirmed
  joint-effort channel, with tare, read from `qfrc_actuator` as the channel is, evaluated
  every control tick, with a stop latency of one control tick (none if the model has
  none of them).

## Model

The description always comes from the package's canonical model, which may be MJCF,
URDF, or ssrobot's own format. MuJoCo compiles one MJCF model of the package:

1. the profile's `model`, which must name an MJCF entry of the package;
2. otherwise the canonical model, if it is MJCF;
3. otherwise the package's only MJCF model.

A package can therefore keep URDF and SRDF as its source of semantics and give MuJoCo
its own MJCF artifact. That artifact is cross-checked against the canonical description
like any other (see *Mapping*), so a renamed joint, a different frame tree, a different
joint type, or different limits fail with `model_mismatch` before the runtime is ready.

**The cross-check does not cover joint axes or fixed transforms.** The description
holds topology and limits, not geometry. An artifact that differs from the canonical
model only in a joint's axis or a link's offset therefore opens, and planning from the
canonical model could disagree with what MuJoCo executes. Until #106 defines that
check, the package author is responsible for keeping the two artifacts kinematically
equal.

`runtime.mapping` records the compiled model's entry name, format, path, and signature.
The signature is a SHA-256 over every file the package recorded for that model: its own
file and each include, mesh, texture, height field, and skin, by role, package-relative
path, and hash. A change to any of them changes it, and moving the package does not.

## Start keyframe

The runtime opens in the `keyframe` argument if given, else the profile's `keyframe`,
else the model's default state. A model's default state is often not a valid start: for
example, arms passing through each other, or a joint outside its limits, which fails with
`invalid_initial_state`. A package should name its start keyframe in its profile.

When the description has a named configuration with the keyframe's name, such as
`home` or `ready`, the keyframe must put that configuration's group at its positions,
within `START_TOLERANCE`. The two describe one pose and may not drift apart.

## Scene and attachments

`scene` names an MJCF file that is application data, not part of the robot package. It
may include other MJCF files and reference meshes, textures, height fields, and skins.
At open, the runtime resolves the scene's whole dependency closure under `scene_root`,
which is the scene file's directory unless given:
- `<include file>`, nested to any depth;
- `file` and a cube texture's `file*` attributes on `<mesh>`, `<skin>`, `<hfield>`, and
  `<texture>`, below the compiler's `meshdir`, `texturedir`, or `assetdir`.

Paths are relative to the scene file's directory, as MuJoCo reads them. The checks:
- every file is resolved with symlinks followed and must stay inside `scene_root`
  (`scene_escape`);
- an absolute path, or a file reference on any other element, fails with
  `invalid_scene`, because MuJoCo would read it from the working directory, outside the
  identity.

Every file is read once, by its resolved path, and compiled from those bytes in memory.
So what was hashed is what was compiled, and a file edited later does not reach the
simulation. Spellings of one file (`mesh.stl`, `./mesh.stl`, or a symlink to it inside
the root) share one read and one recorded hash. An empty or whitespace-only reference,
including an `<include>` with no `file`, fails with `invalid_scene`. At open, it
composes the scene with the robot's model, attaching the scene's world body
to the robot's with no name prefix:
- **Objects** are the scene's top-level bodies with exactly one free joint, and no other
  joint on them or below them. They can be attached.
- **Fixtures** are top-level bodies with no joints on them or below them, such as a
  table. An attachment may allow contact with them.
- **Articulated objects** are top-level bodies with only slide and hinge joints on them
  or below them, at least one. A ball joint is refused (`invalid_scene`): its quaternion
  state is not yet validated. A block on slides
  along x, y and z and a hinge about z slides and turns on a table under gravity, but
  never tips. They are observed and collided with, and never attached: `attach` refuses
  one with `not_attachable` before anything changes.
- Any other top-level body, such as one with a free joint and another joint, or with a
  free joint below it, fails at open with `invalid_scene`, naming it.
- World geoms come along too, but are none of these.
- Where the two files set the same simulation option, the robot model's wins.

The robot's keyframes know nothing of the scene: MuJoCo pads them with zeros, which
would put every object at the world origin. The start state therefore takes robot joints
from the keyframe and leaves every object and articulated object where the scene puts it,
at rest.

**Attaching never changes physics.** There is no weld, no pose write, and no change to
contact filtering. Friction and contact alone decide whether the object comes along, as
they would on hardware. `attach` (see contracts.md, *Scene*) works as follows:
- It reads the object's pose in the end effector's frame.
- With no transform given, that pose becomes the transform.
- A given transform more than `attach_tolerance_m` or `attach_tolerance_rad` from it
  is refused with `attachment_mismatch`.

With registered object poses (contracts.md, *Registered objects*) the context declares
the transform from registration, and asks the runtime to resolve its own: the runtime
then tracks the object's actual transform, and the context traces the two side by side.

After every step, each held attachment is measured against the transform the runtime
tracks. The first time either tolerance is exceeded, the runtime reports one
`AttachmentViolation` with both errors. The allow set is recorded for planners and is not applied to MuJoCo's
contacts, since excluding finger contacts would remove the grip itself.

`runtime.mapping` records the scene path as given, `scene_files` (every file of the
closure by its path relative to `scene_root`, and its SHA-256), and `scene_identity`, a
SHA-256 over those paths and hashes. Moving the whole tree keeps the identity, and
changing any file changes it. It also records the objects, fixtures, and articulated
objects.

A friction grasp in MuJoCo creeps under soft contacts. The example arm therefore uses
elliptic friction cones with `impratio="10"`, as MuJoCo recommends for grasping. That
keeps the carried box within about 3 mm of its grasp over the whole evidence scenario.

## Scene channels

With a scene, the runtime declares a privileged channel per object, `<object>.pose`:
its world pose, from its free joint, at the same instant as the joints, as a snapshot
reads it. It declares one per articulated object too: its top-level body's world pose,
position then unit wxyz, by forward kinematics of the current `qpos`, at the same
instant. `contacts=[(first, second), ...]` asks for a privileged contact channel per
pair, `contact.<first>.<second>`. Each name is a scene object, a fixture, an articulated
object, or a robot frame, and stands for exactly that one MuJoCo body, not the bodies below it, so naming
the robot's base does not mean its whole arm. An unknown name fails at open with
`unknown_reference`, a pair of one body with itself with `invalid_argument`, and a
scene channel named like a description channel with `duplicate_name`. A contact
channel the description declares between two frames is bound the same way.

Contacts, like every reading, are of the state after the last step; see *Observation
instant*.

## Observation instant

Every reading in an observation describes one instant: the state after the last step,
under the controls in effect over that step. A step's own pose and sensor values are
from before its integration, so the runtime recomputes them (`mj_forward`) once after
each step, when first read, and before any reading of an observation: joint positions
and velocities, joint efforts and unprofiled gripper openings (from actuator forces and
lengths), body, site, and camera poses, camera images, contacts, and force-torque
sensors all agree, whichever channels are asked for and in whatever order. A `wrench` reading is
the sensor evaluated at that state, reflecting the motion those controls produced, not a
command sent since. A guard and the attachment monitor read the same instant, so a guard's last reading is the one an observation after that step returns.
Recomputing writes nothing a step reads, so observing never changes the simulation.

## Faults and conformance

`inject_fault(code, message, components)` faults the runtime as a hardware controller
would: the executions touching `components` (every one, if empty) stop, a `faulted`
`RuntimeHealth` arrives at the next poll, and commands are rejected (`faulted`) until
`recover()`. Physics goes on, and the stopped joints' actuators keep their last
setpoints, so an application can rehearse its fault handling in simulation. A
`controller` that stops the robot faults the runtime in the same way, with code
`controller_stop` and a message naming the physics step. The controller is not called
again until `recover()`; resetting its own state is its owner's job.
`backend_versions()` reports the MuJoCo version required, installed, loaded, and
compiled, and whether sscbirrt's native MuJoCo adapter is usable.

`python -m ssrobot.mujoco.conformance` runs the shared conformance scenario on the MuJoCo
conformance robot beside the core runtimes, adding its own `backend_versions` check;
see *ReplayRuntime and conformance* in `docs/contracts.md`. MujocoRuntime passes every
check but `external_clock`.

## Planning scenes

`snapshot()` reads every description joint's position, every object's pose, and every
articulated object's joint positions, all from `qpos` after the last step: an object's
free joint hangs from the world, so it holds the object's world pose at the same instant
as the joints. An articulated object's positions are the `qpos` of every joint on its
top-level body and below it, in MuJoCo's joint order: one per slide or hinge. Its
`model` identity, also returned by `world()`, is the model signature and the scene's
`scene_identity`, computed without MuJoCo by the same code run bundles use. A snapshot
from a different model or scene therefore fails to materialize, or
to be submitted with, with `incompatible_snapshot`. A name the planning model cannot
resolve fails with `invalid_snapshot` rather than indexing another entity.

`planning_scene(snapshot, group, *, clearance_m=0.0)` is built on sscbirrt's native
MuJoCo scene, which the `mujoco` extra installs. sscbirrt is imported only then, so
opening a runtime never loads it.
1. **The planning model.** The runtime's model is rebuilt from the same sources (the
   package's model and the scene bytes it compiled), with every description collision
   allowance added as an `<exclude>` pair, and compiled with MuJoCo's `discardvisual`:
   geoms that collide with nothing (zero `contype` and `conaffinity`, in no `<pair>`) and
   the meshes only they use are left out, after their mass is counted, and so is every
   material and texture. This overrides a package's own `discardvisual`. Every contact,
   frame and joint is the runtime's; Geodude's model shrinks from 103 MB to 11 MB, which
   every native scene exports and hashes. Those allowances never change, and a held object's
   allowances belong to the snapshot (step 4), so a runtime compiles one planning model,
   at its first planning scene. As at opening, the package is checked for changes before
   and after that compile. Nothing writes to the planning model. A file changed after it
   was compiled is not noticed by later planning scenes.
2. **The native scene.** `NativeScene.from_model(model, group joints)`, made once per
   group and shared, immutably, between planning scenes, whatever their clearance.
3. **The snapshot.** An `MjData` with the snapshot's joints, object poses, and
   articulated objects' joint positions becomes sscbirrt's `Snapshot.from_state`, so an
   articulated object is collision geometry at its snapshot configuration. A removed object is placed four times the runtime
   model's extent (`stat.extent`) below its centre (`stat.center`), not the planning
   model's, whose statistics can differ without visual geometry: the world lies within one
   extent of that centre, so nothing the robot reaches can touch it. `mapping.apply`
   (see *Materializing a recorded world*) shares this rule. An unknown object
   has no pose to place, and fails with `unknown_object_pose`.
4. **Lowering attachments.** Each attachment whose end effector moves with the group is
   lowered to sscbirrt's public `Attachment`:
   - the object's body;
   - the end effector's body;
   - the object's transform in that body (the end effector frame's offset composed
     with the declared transform);
   - its allowed bodies: each allowed name's exact MuJoCo body, a robot frame's whether
     or not the group moves it, or a scene fixture's.

   sscbirrt honours an attachment's allowed bodies against the arm and the environment
   alike, and nothing else: the arm's own contacts with those bodies are still checked,
   as are contacts between two held objects. Each allowance set is its own snapshot,
   over the same native scene. An attachment on an end effector the group does not move
   stays environment, at its snapshot pose, and its allowances do not apply.
5. **The checker.** Each planning scene owns a `NativeCollisionChecker`, with its own
   validator and `MjData`, at the scene's clearance (`clearance=`, sscbirrt#256). The
   validator keeps its own margins in its own view of the model, so neither the planning
   model nor the runtime's model is written. `native()` returns that checker, for a planner adapter.

Forward kinematics uses the planning scene's own `MjData`. Contacts name the nearest
description frame, object, fixture, or articulated object of each body, and `world` for world geoms. A
planning scene answers state queries only: whether a motion is valid is the planner's
validator's answer (see *Motion validation* in [contracts.md](contracts.md)).

Attachments and snapshots are built with sscbirrt's public `Attachment` and
`Snapshot.from_state` (personalrobotics/sscbirrt#206), with each attachment's own
allowed bodies rather than sscbirrt's default gripper rule. The extra requires
`sscbirrt[mujoco]>=3.11,<4`: 3.11 is the first release with that constructor and with
allowances honoured against the environment (personalrobotics/sscbirrt#247).

## Mapping

MuJoCo's compiler is independent of ssrobot's MJCF loader ([packages.md](packages.md)),
so opening checks the loader against it. `model_mismatch` is raised unless each of
these holds:

- **Frames.** Each frame names exactly one MuJoCo body, site, or camera. Its parent is
  the nearest named body above it; unnamed bodies, which the loader merges, are
  skipped. `world` is body 0.
- **Joints.** Each joint exists and is a hinge (revolute or continuous) or a slide
  (prismatic). It moves the body named by its `child`. MuJoCo limits it exactly when
  the description does, to the same range within 1e-9, scaled by the bound's magnitude
  when that exceeds 1.

Groups, manipulators, grippers, end effectors, and sensors name only frames and joints,
so they resolve once those do. `runtime.mapping` is a `MujocoMapping` that holds:

- the MuJoCo version, fingerprint, model path, timestep, substeps, and keyframe;
- for each frame, its object, id, carrying body, and collision-enabled geoms;
- for each joint, its id and its `qpos` and `qvel` addresses;
- every actuator, with its transmission type, the joint, tendon, or site it drives, and
  its kind (see *Binding*);
- every collision allowance, with the MuJoCo bodies of its two frames, for planners
  (the runtime does not change MuJoCo's contact filtering for them);
- the scene, its files and identity, objects, fixtures, and articulated objects, if any;
- every declared command capability and channel, with its actuators, or why it is not
  confirmed.

Everything is in description order, and actuators are in id order. The same package
gives the same mapping.

## Binding

An actuator's kind comes from its parameters, never its name. MuJoCo's actuator force is
`gain·ctrl + b0 + b1·L + b2·L̇`, where `L = gear·q` for a joint transmission. With a
fixed gain above 0 and no activation dynamics:

| Kind | Bias | Control for a target |
| --- | --- | --- |
| `position` (a servo) | affine, `b1 < 0` | `ctrl = (−b1·gear·q* − b0) / gain` |
| `velocity` | affine, `b1 = 0`, `b2 < 0` | `ctrl = (−b2·gear·q̇* − b0) / gain` |
| `motor` | none | `ctrl = τ / (gain·gear)` |

Anything else is `other` and executes nothing. That includes an actuator with a zero
gear, which cannot move its joint. An unconfirmed capability's diagnostic names each
joint's actuators, with their kinds and gears.

The runtime confirms a declared capability only when it can execute it. The mapping
records every unconfirmed one with a diagnostic, and the context refuses it
(`unavailable_command`). Each capability needs:

| Capability | Requires | Otherwise |
| --- | --- | --- |
| `joint`, mode *m*, on a group | every joint has exactly one joint-transmission actuator of the kind for *m*: `position`, `velocity`, or `motor` for effort | `no_<m>_actuators`, `several_actuators` |
| `joint_trajectory` on a group | a `position` actuator for every joint, as above | the same |
| `gripper` | the profile maps the gripper | `no_gripper_profile` |
| `base_twist` | arrives with #85 | `unsupported_command` |

Channels are confirmed the same way:

- `joint_position` and `joint_velocity` read `qpos` and `qvel` at the group's joints.
- `gripper_opening` needs the profile. With the gripper's `opening` declared, it is
  that joint's calibrated position, `(q − q_closed) / (q_open − q_closed)`, clipped to
  [0, 1]. Otherwise it inverts the profile's map from the actuators' lengths,
  `(L − L_closed) / (L_open − L_closed)`, clipped to [0, 1] and averaged over the
  gripper's actuators.
- `joint_effort` reads `qfrc_actuator` at the group's joints: the force the actuators
  apply to each joint.
- `pose` reports `source` in `frame`, from the two frames' world poses. A body's pose is
  its frame, a site's its own, and a camera's its optical frame (below).
- `wrench` needs the sensor's frame to be a MuJoCo site with exactly one `force` and one
  `torque` sensor. It reads them in the site frame, which is the contract's sign
  convention (otherwise `not_a_mujoco_site`, `no_force_torque_sensors`).
- `rgb_image` and `depth_image` need the sensor's frame to be a MuJoCo camera
  (`not_a_mujoco_camera`), and the channel's height and width to fit the model's
  offscreen buffer (`image_too_large`). They render through one `mujoco.Renderer` per
  size, created at open and freed at close. Where no OpenGL context can be made, they
  stay unconfirmed (`rendering_unavailable`) instead of failing open. On Linux without
  a display, MuJoCo's default GLFW backend would abort the process, so the runtime does
  not try it: set `MUJOCO_GL=egl` or `MUJOCO_GL=osmesa` to render headless.

MuJoCo's own camera frame looks along −z with y up. The runtime reports a camera's frame
as the contract's optical frame instead (x right, y down, z forward): MuJoCo's frame
turned a half-turn about x. Its `pose` readings, images, and depth therefore agree, and
a consumer back-projects depth from the camera's pose with no MuJoCo-specific step. RGB
is uint8. Depth is float32 metres along the optical z axis.

**Sampling.** `observe` reads the state at the current tick: every reading, images
included, is stamped `now` and reflects the same state. A stepped simulation therefore
observes deterministically on one platform. Rendered pixels may differ between GL
backends and platforms, so only their geometry, not their bytes, is portable.

## Profile

A `mujoco` profile is a `[[profiles]]` entry of the package naming a TOML file with an
`ssrobot.MujocoProfile`. It declares what MuJoCo needs that a model doesn't say: which
model to compile, where to start, how open each gripper is, when a gripper's motion
has ended, and when the robot's joint readings this simulation produces count as at
rest.

```toml
schema = "ssrobot.MujocoProfile"
version = 2
model = "mujoco"      # optional: the package model MuJoCo compiles (see Model)
keyframe = "home"     # optional: the start keyframe (see Start keyframe)

[[rest]]              # optional, one per channel
channel = "arm_q"
criteria = { max_gap_ns = 2_000_000, dwell_ns = 70_000_000, variation = [4.79e-05, 4.79e-05, 4.79e-05], source = "..." }

[[grippers]]
gripper = "gripper"
actuators = [
  { actuator = "left_finger", closed = 0.0, open = 0.04 },
  { actuator = "right_finger", closed = 0.0, open = 0.04 },
]
opening = { joint = "left_finger_joint", closed = 0.0, open = 0.04 }  # optional
completion = { goal_tolerance = 0.02, stall_delta = 0.0039, stall_dwell_ns = 100_000_000 }
```

Each gripper actuator must be a position servo that moves only joints the gripper
declares, and `closed` and `open` are its controls for openings 0 and 1. Either may be
the larger. The opening command interpolates between them. At open, the runtime
computes the openings every actuator's control range allows, and fails if there are
none. The runtime uses the profile named by `profile`, or the package's only `mujoco` profile, or
none. The profile is one of the package's hashed files, so `package_changed` covers it.

A gripper's optional `opening` names the joint whose position measures how open it is,
calibrated: `closed` is its position when the fingers close on nothing, and `open` its
position when they are open. Declare it for a gripper whose actuated joints travel
their full range whether or not the fingers are blocked, as in a compliant linkage.
There, actuator lengths read "closed" with an object between the fingers, and the
opening could not tell a held object from a missed one. The joint must be one of the
gripper's own hinge or slide joints (`invalid_profile`), and `closed` and `open` must be
finite and differ. Commands still drive the actuators by their map.

A gripper's `completion` declares how the runtime decides that a gripper command's
motion has ended (see *Gripper commands* in contracts.md). A simulated hand has no
controller to report it, so the runtime infers it from the opening, as a gripper's own
firmware would: `goal_tolerance` is how close to the target counts as reached,
`stall_delta` how much a still opening may vary, and `stall_dwell_ns` how long it must
stay still. These describe the hand being simulated, not the simulator, so each value
belongs to the package and should say where it came from: a datasheet, the real
driver's defaults, or a measurement in MuJoCo. The tolerances must be in (0, 1) and the
dwell positive (`invalid_profile`). A gripper without one cannot take a gripper command
(`no_gripper_completion`), though an action chunk may still set its opening.

The `[[rest]]` tables declare when this simulation's readings of the robot count as at
rest (see *Rest watches* in contracts.md). Each names one of the description's
`joint_position` or `pose` channels and gives its `RestCriteria`, and the runtime reports
them in `RuntimeInfo.rest` for the channels it confirms. A channel the description does
not declare, criteria of the wrong kind for the channel, or a channel listed twice is
refused (`invalid_profile`), as is a `variation` whose length differs from the channel's
shape. A channel not listed has no criteria from this source. Scene objects' poses have
none: a watch on one carries its own criteria. Every value needs its `source`.

These values belong to the simulated source, not to the robot. The physical robot's
drivers declare their own, and until they are measured a watch on hardware is refused
(`no_rest_criteria`). Readings are reported exactly as MuJoCo computes them; declaring
rest criteria changes no observation.

A held simulated joint converges to its setpoint until the constraint solver's tolerance
or float64 stops it, so its readings have no sensor chatter to set a bound by. The
`variation` is therefore declared: the bound on what counts as still, with its reason in
the `source`. The `dwell_ns` is measured against it: just longer than the longest
interval in which the readings stay within that variation and then move beyond it
again, after a commanded motion ends, over isolated traces of the motions the stack
commands (`scripts/calibrate_rest.py`). Where the arm can carry the reference scenario's
object, it also measures loaded trials, after a planned lift of the held object, as a
separate set: the dwell covers both. `max_gap_ns` is the control tick. The evidence
belongs with the profile that declares the values, cited from it with its command and
commits.

## Execution

Executions follow `ReplayRuntime` wherever they overlap. On each `step()` at time *t*,
the runtime:

1. writes each running execution's due commands to the actuator controls. A control
   outside its `ctrlrange` is clipped, with a `clipped` `Modification`. Each emits an
   `AppliedCommand` stamped *t*, in the command's own units after clipping;
2. runs `substeps` MuJoCo steps. With a `controller`, and while the runtime is not
   faulted, it first calls `begin_tick`, after the controls are written, and then runs
   each physics step as `mj_step1`, `after_step1`, `mj_step2`, `after_step2`, as a
   robot's own controller runs inside its control loop. A controller that writes
   nothing leaves the physics bit for bit as `mj_step` would. When `after_step2` returns
   True, the robot has stopped at that physics step, as on a collision reflex. The
   step's remaining physics steps run without the controller, and the runtime faults
   with `controller_stop` at the end of the step (*Faults and conformance*);
3. reports completions at the new time.

| Command | Runs |
| --- | --- |
| `JointCommand` | Applied on the next step, then `succeeded`. A setpoint stays in force until something replaces it. |
| `GripperCommand` | Refused with `no_gripper_completion` if the gripper's profile declares no `completion`. Otherwise applied on the next step: the opening is clipped once, to the openings every one of its actuators can reach, and that one opening is sent to all of them and reported as applied. After every step's physics, the opening is read and the profile's detector updated, and the execution succeeds with its `GripperResult` once the motion has ended. The target stays applied afterwards, until something replaces it. |
| `JointTrajectory` | Rejected with `start_mismatch` if its first waypoint is more than `START_TOLERANCE` (1e-3) from the current positions. Otherwise `active` from the next step, sampled by linear interpolation at runtime time. A setpoint past a joint's limits, which only a start from a joint resting on its stop produces, is clamped to the limit with a `clipped` modification. Waypoint velocities are accepted but not used. See *Trajectories*. |
| `GuardedJointTrajectory` | Its trajectory runs exactly as a `JointTrajectory`. After each step's physics, the guard's channel is read, the same reading an observation gives: a wrench from the force and torque sensors' `sensordata`, an opening from the gripper's measure, a group's joint efforts from `qfrc_actuator`. The measure is compared with the guard's bound; with `tare`, a wrench or the efforts against the reading taken before the first step. When it triggers, the group's position servos are set to the joints' current positions, recorded as an `applied` joint command, and the execution succeeds with a `guard_triggered` outcome; the following step already holds. Otherwise it succeeds with `trajectory_completed` once it settles. See *Guarded trajectories* in contracts.md. |
| `ActionChunk` | Applies its latest due step on every step from its start, and succeeds after the final step. A period shorter than a tick skips steps. The context already refuses stale chunks, chunks on another clock, and steps whose commands overlap. |

When an execution is canceled, superseded, or times out (the context owns deadlines),
the runtime stops applying it at once. Its actuators hold their last setpoint.

## Trajectories

After applying its last waypoint, a trajectory holds it. It succeeds at the first step
where every joint is within `goal_tolerance` (joint units, default 0.01) of that
waypoint. If that hasn't happened `settle_ns` (default 1 s) after the last waypoint was
applied, it fails with `goal_not_reached`, with the remaining error.

## Time

The runtime clock starts at 0 at `open`. One `step()` runs `substeps` MuJoCo steps,
and time is `ticks × substeps × timestep`, an exact integer of nanoseconds. A real-time
loop is an application that calls `step()`; it is not a different runtime mode.

## Viewers

A viewer is application code: ssrobot creates no viewer, thread, or synchronization loop.
`ssrobot.mujoco.render_handle(ctx)` gives one viewer a `RenderHandle` over a context's
`MujocoRuntime`:
- `model`, the handle's own copy of the compiled `MjModel`;
- `data`, its own `MjData` of that copy;
- `world`, the model and scene identity, as `world()` and snapshots name it.

`capture()` copies the runtime's current state into `data`, and returns the
`RenderFrame` it now shows: the context's runtime `time`, scene `revision`, and `world`.
Capture when you choose, typically after `step()`. For example, mj_viser's `LiveView`
takes the handle: `view = LiveView(render_handle(ctx))`, `view.open()`, then
`view.refresh()` after each `step()`. Each refresh captures and renders, at most
`max_rate_hz` times a second, and after the runtime reopens the view goes stale
instead of raising.

Each handle owns its copies, so a viewer may change anything it holds:
- nothing reaches the runtime, whose next observation and command result are the same;
- nothing reaches another viewer, whose handle has its own model.

A capture overwrites the handle's data with the runtime's state, but a change a viewer
made to its own model stays in it. After the runtime reopens, `capture()` fails with
`stale_render`, since the handle's model would no longer describe it; make a new handle.
A context over any other runtime fails with `render_unavailable`.

## Materializing a recorded world

A recorded world can be rebuilt and shown without opening a runtime:
- `materialize_world(bundle)` builds the world a verified run bundle (`open_bundle`)
  recorded, from its bundled files;
- `materialize_world_from(package, world=, scene=, scene_root=, profile=)` builds the
  world of a package and scene, its model chosen as `MujocoRuntime` chooses it.

Both select, compose, and compile with the same code `MujocoRuntime` and its planning
scenes use, and require the same MuJoCo version. Each recomputes the world identity
from the files it compiled, and refuses (`world_mismatch`) any world but the expected
one, the bundle's or `world=`, before returning anything. A bundled file changed after
`open_bundle` verified it is therefore still refused.

The result is a `MaterializedWorld`, all the caller's own:
- `model`, a new `MjModel`, and `data()`, a new `MjData` for it;
- `world` and `description`, the identities its snapshots must name;
- `mapping`, a `SnapshotMapping`: each description joint's qpos address, each scene
  object's free joint's, and each articulated object's joints' addresses.

`mapping.apply(snapshot, data)` writes a snapshot's joint positions, object poses
(position, then wxyz), and articulated objects' joint positions into `data.qpos`, and nothing else, from the snapshot alone: a
removed object is placed out of the world exactly as planning places it, and an unknown
one is refused with `unknown_object_pose`, leaving `data` unchanged; run `mujoco.mj_kinematics`
for body poses. A snapshot of another description or world, or with other joints,
objects, or articulated objects, fails with `incompatible_snapshot`. Nothing else is created: no context, clock,
controller, actuator binding, renderer, or thread, and physics never steps. Changing
the returned model or data reaches no other materialization and no runtime.

## Evidence

| Artifact | Shows |
| --- | --- |
| `artifacts/test_mujoco_runtime_resolves_and_steps_the_package/mapping.json`, `lifecycle.json` | The `mujoco_arm` example's full mapping and bindings. Position, trajectory, and gripper commands and three channels confirmed; the velocity command not, as `no_velocity_actuators`, and refused. Exact time over four ticks of five substeps, identical across two opens. Close is idempotent. One runtime, reused: a failed reopen leaves no mapping, and a successful one gives the same mapping again. |
| `artifacts/test_mujoco_executes_trajectories_chunks_and_grippers/<scenario>/trace.jsonl`, `final-state.json` | Nine scenarios, each from the `home` keyframe. Trajectory: succeeds within `goal_tolerance`. Chunk: an arm and gripper command per step, one application per tick of the latest due step. Gripper: closes to at most 0.05 and opens to at least 0.95. Range-limited gripper (left finger's control range halved): opening 1 is applied as 0.5, `clipped`, and the hand settles within 0.05 of 0.5. Reversed profile: 0.25 applied and reached. Stop and back: the elbow, driven onto its lower stop, rests 0.43 mrad past it, and a trajectory starting there succeeds, with only its first setpoint clamped. The changed packages are under `packages/`. Cancel: nothing applied after it, and the arm holds within 0.02 of its last setpoint. Timeout: `timed_out`. Zero tolerance and settle time: `goal_not_reached`. A second run gives byte-identical files. |
| `artifacts/test_mujoco_observes_robot_state_sensors_and_cameras/observations.json`, `trace.jsonl`, `assets/` | Every robot channel, at open and after settling, with its binding. They are checked against an independently compiled model: the `tcp` pose in `base` within 1e-9; the centre depth pixel within 2 mm of a ray cast along the camera's optical axis; the wrist force, in world, equal to the hand's weight within 2%; and each joint's effort equal to its gravity torque. The RGB image is not one flat colour. A second run gives byte-identical files and image assets. |
| `artifacts/test_mujoco_leaves_unbacked_channels_unconfirmed/unconfirmed.json` | A wrench channel whose site has no MuJoCo force and torque sensors: unconfirmed (`no_force_torque_sensors`), and observing it is refused. |
| `artifacts/test_a_gripper_command_ends_when_its_fingers_stop/gripper_completion.json`, `<scenario>.trace.jsonl` | Gripper commands on the example arm (#219), with the portable opening observed every tick. An empty close and open reach their targets, and an opening already within tolerance ends at once, since reaching takes precedence. The pedestal's box stops a close short, at 0.37, and afterwards the controls stay closed and the fingers never relax open. Two fixed walls stop an open short, at 0.62. Each command ends at the first tick from which the contract's rule holds on the observed openings, with the profile's declared values. The runtime's contacts are never read while it decides. Without a declared detector, MuJoCo and `ReplayRuntime` each refuse the command (`no_gripper_completion`). A second run is byte-identical. |
| `artifacts/test_joints_and_objects_come_to_rest/rest.json` | Rest watches on the example arm (#221, #224), judged by its profile's `[[rest]]` and, for the ball, the test's own criteria, with the watched channel recorded by the test every tick. After a trajectory, and after an out-and-back move through zero velocity, the arm comes to rest only once the commanded motion has ended, never at the turnaround. Chatter of 0.8 of the declared variation still comes to rest; chatter of 1.5 times it ends at the deadline. A reading that stops advancing, and a channel that stops answering, end `unavailable`. A ball dropped on a ramp lands, rolls into a wall, and only then comes to rest on its privileged pose, and stays at rest by the same rule for the 200 ticks after. Each result is checked against the recorded readings: its window is a run of them, with no gap, spanning the dwell within the bounds, and the reading before it breaks the bound. Fifty watches in one context leave none of their results alive once the caller lets go. Watches without a confirmed channel, without criteria (`ReplayRuntime`, or a scene object's pose), or with the wrong kind of criteria or a variation that is not one per channel element are refused. A second run is byte-identical. |
| `artifacts/test_mujoco_rejects_unexecutable_commands/rejections.json` | `start_mismatch`, an unconfirmed velocity command, a chunk commanding the arm and the overlapping `wrist_only` group, and each profile failure, with its code and path. That covers a gripper profile naming the arm's actuator (`actuator_alias`) and no reachable opening. A zero-gear wrist opens with the arm's and wrist's position commands unconfirmed and their reasons recorded. |
| `artifacts/test_mujoco_compiles_the_profiles_model_against_the_canonical_description/multi-artifact.json` | The `urdf_arm` fixture, whose canonical model is URDF and SRDF, opened through the MJCF its profile names, with no `keyframe` argument. It records the compiled entry, format, path, and signature, and the URDF's description fingerprint. It starts at the profile's `home`, equal to the SRDF state of that name, and a trajectory succeeds. |
| `artifacts/test_mujoco_model_signature_covers_every_file_the_model_brings_in/{original,moved,edited}-mapping.json` | Three copies of the example: unchanged, moved to another directory, and with one gain changed in the included `actuators.xml`. The edited copy has the same root-file hash but a different model signature, and the moved copy's mapping is identical to the original's. |
| `artifacts/test_mujoco_runtime_refuses_mismatches_before_commands/startup-failures.json` | Each code in *Opening*, plus `invalid_substeps`, with its path and message, including a keyframe with the elbow outside its range (`invalid_initial_state`). Model selection fails four ways: a profile naming a missing model (`invalid_profile`) or the URDF (`unsupported_model_format`); two MJCF models and no choice (`ambiguous_model`); and an MJCF artifact with a renamed joint (`model_mismatch` at `joints[j3]`). An artifact edited after loading fails with `package_changed`, and a keyframe disagreeing with its configuration with `model_mismatch` at `configurations[home]`. A keyframe with the wrist 0.5 mrad past its stop opens, is first observed at 3.0005, and settles back to its stop. For `package_changed`: the canonical MJCF edited after loading, an included file edited, and an include replaced by a symlink out of the package. None of them opened or left a mapping. |
| `artifacts/test_grasp_carry_release_and_drop_are_traced/{carry,drop}/trace.jsonl`, `summary.json` | The example arm with `examples/scenes/pedestal.xml`. **Carry:** the box starts on the pedestal and the hand closes on it. `attach("box", "hand")` resolves the transform and allows `gripper`, `left_finger`, `right_finger`, and `tcp`. Friction alone lifts the box, swings it 0.6 rad aside and back, and releases it just above the pedestal, where it lands within 1 cm of its start. There is no violation, and detach empties the scene. **Drop:** the hand opens after lifting without detaching. One `violation` is traced, the attachment turns `held: false` and stays, and closing detaches it. `scene` records run at revisions 0 to 2 (carry) and 0 to 3 (drop). A second run gives byte-identical files. |
| `artifacts/test_invalid_attachments_and_scenes_change_nothing/refusals.json` | Each refused `attach` and `detach`, with its code, leaving the scene unchanged: an unknown object, a fixture as object, an unknown end effector or allow name, a repeated allow name, a non-pose transform, a transform far from the box (`attachment_mismatch`), a stale revision (`StaleRevisionError`), a boolean or float revision (`wrong_type`) and a negative one (`out_of_limits`), already attached, and not attached. A fixture may be allowed. Scenes that reuse a robot name (`scene_conflict`), have an unnamed body, a free body with a hinged child, or a free joint below a top-level body, or include or reference a file that does not exist (`invalid_scene`) fail at open. |
| `artifacts/test_articulated_scene_objects_slide_and_turn_but_never_tip/articulated_scene.json` | The example arm's level hand sweeps through a T on slides along x, y and z and a hinge about z, resting on a fixed table: an articulated object, listed apart from objects and fixtures. Every tick its pose channel equals, exactly, the forward kinematics of its joints in the current `qpos`, computed without MuJoCo, while it moves up to 0.57 mm a tick; it never tilts and stays on the table, pushed 3.5 cm and turned 0.39 rad. At rest the T-table contact carries its weight within 2%, and the finger contacts turn on only during the push. `attach` refuses it with `not_attachable`, in the context and in the runtime, and the scene is unchanged; `predict` and `project` refuse with `prediction_unsupported`. A snapshot records its joints exactly as `qpos` holds them, decodes equal, and materializes a world whose T is exactly where the pose channel reads it. Planning scenes of the snapshots before and after the push find the hand touching the T at the same shoulder angles as MuJoCo's own collision detection in each materialized world, and the two differ. Run with `uv run pytest tests/test_articulated_scene.py`. A second run is byte-identical. |
| `artifacts/test_scenes_include_files_and_assets_under_one_identity/scene_assets.json` | A scene that sets `meshdir`, includes a table fixture with a mesh visual, and has a free cylinder, opened with the example arm. The mapping lists `meshes/leg.stl`, `parts/table.xml`, and `scene.xml` with their hashes. A moved copy keeps the identity; editing the include or the mesh changes it. A declared `scene_root` lets the scene use a sibling directory's mesh, which it otherwise cannot reach (`scene_escape`). `..`, a symlink out of the root (`scene_escape`), an absolute path, and a `<model file>` reference (`invalid_scene`) are refused. A mesh rewritten after the closure was read does not reach the compiled model. A planning scene builds on the composed world. Two runs are byte-identical. |
| `artifacts/test_registered_object_poses_hold_until_registered_again/registered_scene.json` | The example arm and the pedestal's box with registered object poses (#230). Unknown before registration, the box refuses planning. Registered where it is, the right finger's contact at `INTO` agrees with a live context; removed, `INTO` is valid and planned to though MuJoCo still has the box there; registered where `ASIDE` would reach it, `ASIDE` is in contact and infeasible and `INTO` plans. Pushed off the pedestal, the box moves 3.6 m in its pose channel and not in the snapshot, at the same revision, until registered again. Registered 1 cm off and attached with no transform, the declared transform comes from the registration and the `attached` record holds it 1 cm from MuJoCo's; lifted, the snapshot carries the box by the declared transform, about 9 mm from MuJoCo's; pulled out, the violation is traced and the scene still holds it; detached, it is unknown and refuses planning. A continuation predicted with the box in `removals` is accepted after release, detach and removal; one predicted with it only in `releases` is refused (`unpredicted_scene_change`, `object_state box`). Released as predicted but left unknown, the box leaves nothing to validate the continuation around (`continuation_invalid`). A live context refuses `register` and `remove` (`registration_unavailable`), and an object in two states is invalid (`inconsistent_scene`). A second run is byte-identical. |
| `artifacts/test_an_attachments_allow_set_changes_in_place/allowances.json` | `set_attachment_allowances` (#233) in both pose modes. The box grasped on the pedestal is in contact with it, with the hand 2 cm lower, until the pedestal is allowed too: a new scene revision, so an older snapshot is stale (`stale_snapshot`), with the end effector, transform, held state and the runtime's tracked reference kept. In a live context the box is first pulled sideways out of the hand: the monitor reports it, the attachment stays not held, and the allow set changes all the same, nothing asked of the runtime. Run twice, byte-identical. |
| `artifacts/test_planning_scenes_are_isolated_and_agree/isolation.json`, `trace.jsonl` | After the grasp, with the pedestal allowed, one snapshot and two planning scenes.<br>**Isolation:** the scenes start with equal answers (validity, contacts, `tcp` pose). Each is then queried at configurations the other never sees, and afterwards both answer exactly as before, while the snapshot's fingerprint and the live arm are unchanged.<br>**Accuracy:** forward kinematics matches an independently compiled model exactly.<br>**Semantics:** the grasp configuration is valid, raised and swung aside are valid, and the lift and the carry edges are valid. Swinging down puts the held box and the fingers into the floor, and driving the fingers into the pedestal names it; both are invalid.<br>**Round trip:** a snapshot decoded from JSON answers identically.<br>A second run is byte-identical. |
| `artifacts/test_planning_keeps_the_requested_clearance/clearance.json` | Clearance 0 and 5 mm on the example arm (#182), from `tests/test_planning_clearance.py`.<br>**Lid:** a fixture lid placed 4 mm, then 6 mm, above the level fingertips (the gap measured independently with `mj_geomDistance`). At 4 mm the arm is valid at 0, invalid at 5 mm (the fingers against `lid`), and valid at 0 again; at 6 mm it is valid at both.<br>**Self-collision:** with the package's `link1`/`link3` allowance removed, the elbow swept through the two links meeting. The self-collision contacts are identical at 0 and 5 mm, including at 4.45 mm and 3.99 mm apart.<br>**Support:** the box held on the pedestal it is allowed to touch is valid at 5 mm. A lift is planned, prepared, and executed at 5 mm. Every report is bound to the 5 mm `constraints_identity` by one validator. The same evidence offered at 0 (relabelled, prepared in a 0 scene, or validated there) is `validation_mismatch`.<br>**Cache:** one compile, the package checked twice, and one native scene per group, whatever the clearance: through 20 requests at 5 mm, 10 alternating 0 and 5 mm, a plan and execution, and five more clearances. A second group adds one native scene. The runtime's model hashes the same before and after.<br>A second run is byte-identical. |
| `artifacts/test_an_allowed_static_robot_frame_is_honoured/static_frame_allowance.json` | A puck resting on the example arm's fixed `base`, declared held by the hand. With only the hand's frames allowed, the planning scene refuses the state and names the `base`/`puck` contact; with `base` allowed too, the state is valid with no contact. Within one runtime, hand only, then with `base`, then hand only again answer exactly as those separate runtimes do, so a planning model and native scene shared between snapshots never carry one snapshot's allowances into another. |
| `artifacts/test_a_planning_scene_leaves_out_only_what_cannot_collide/collidable_only.json` | The colliding conformance arms with a visual mesh on every link, swept through 400 seeded configurations of `both_arms` under a shelf with visual trim (#251). The planning scene's contacts equal those of the same scene on the full model at every configuration: the same pairs and distances, with 89 configurations in contact, all with the shelf. The planning model keeps 6 of 12 geoms, no meshes, materials or textures, and is smaller. The one visual geom kept is a pulley a tendon wraps, and a free tag carrying only a visual geom keeps the full model's mass. Run with `uv run pytest tests/test_mujoco_planning.py -k cannot_collide`. A second run is byte-identical. |
| `artifacts/test_a_profiled_joint_measures_the_opening/gripper_opening.json` | The example package with `opening` declared on `left_finger_joint` (closed 0, open 0.04). Closed on the box, open, and closed on nothing, the reported opening equals the calibrated map of the joint's position, read independently from a snapshot: 0.366, 0.999, and 0. A measuring joint of another component, and equal closed and open values, fail with `invalid_profile` at open. |
| `artifacts/test_a_viewer_reads_runtime_state_and_cannot_change_it/render_state.json`, `{clean,vandalized}.trace.jsonl` | The example arm in `pedestal.xml` runs one script twice: capture, move above the box, declare the grasp, capture. In one run a viewer vandalizes its handle after each capture, scrambling positions, doubling every geom, and running its own physics. Both runs give byte-identical traces and the same observation. A second viewer's handle, made after the vandalism, holds the compiled model, compared by its geometry and mass contents. The vandal's handle keeps its own doubled model, though each capture restores the runtime's positions. Each capture names the context's time and revision (0, then 1 after the grasp) and the snapshot's world. A handle draws offscreen, refuses to capture after its runtime reopens (`stale_render`), and a context over `ReplayRuntime` fails with `render_unavailable`. A second run is byte-identical. |
| `artifacts/test_every_reading_is_of_the_state_after_the_last_step/observation_instant.json` | The example arm moving through a trajectory, observed every tick. Its `tcp_pose` equals forward kinematics of the same tick's joints on a separately materialized world (largest difference 4.4e-16; a pose read one step stale would have been up to 0.86 mm off). Its `wrist_wrench` equals the sensors of a separate copy of the runtime's state evaluated there, exactly. The same motion observed every tick and never observed passes through identical MuJoCo integration states (all 86 values of `mjSTATE_INTEGRATION`, warm start included). Joint effort and the gripper's opening (which moves from 0.50 to 0.04) read the same whether a pose channel is asked for before them or not. A second run is byte-identical. |
| `artifacts/test_scene_objects_and_contacts_are_observed_and_marked/scene_observations.json` | A 100 g ball dropped onto a fixed table beside the example arm, observed every tick. Its pose channel follows free fall: the integrator's own update to 1.7e-16 m, and the continuous fall within one step's discrepancy. It equals the snapshot's pose. The ball-table contact turns on at the predicted tick (119), and at rest pushes with its weight, 0.981 N. The ball never touches the tool frame. Scene channels are privileged in `RuntimeInfo` and the trace's `opened` record, a package marks one of its own channels privileged, and a portable-only request refuses privileged channels. The same fall observed every tick and never observed passes through identical states. `ReplayRuntime` reports a package's privileged channel as MuJoCo does. An unknown or self contact pair, and a scene channel named like a robot channel, fail at open; a runtime offering an undeclared joint channel or a robot frame's pose as a scene channel is refused, and a declared self-contact is invalid. A second run is byte-identical. |
| `artifacts/test_a_recorded_world_materializes_without_a_runtime/materialized.json` | The example arm in the #111 scene tree, its cylinder dropped 5 cm so it moves, snapshotted every 10 ticks (52 snapshots, 5 mid-fall) with the runtime's own body poses from a render handle. The run is bundled and reopened; each snapshot record is applied to `materialize_world(bundle)` and followed by `mj_kinematics`, and every body's pose matches the runtime's (largest difference 0.0). The world equals the runtime's. A bundled scene edited after verification and a package of another world are refused with `world_mismatch`, and a snapshot of another world with `incompatible_snapshot`. Changing one materialization's model and data leaves another's poses unchanged, and materializing and applying never step or forward physics. A second run is byte-identical. The reference-robot check does the same for Geodude and ADA in their reference scenes. With registered object states, a removed object is placed from the snapshot alone, whatever the data held, exactly where planning places it; an unknown one is refused (`unknown_object_pose`), leaving the data unchanged. |
| `artifacts/test_planning_refuses_what_does_not_apply/refusals.json`, `trace.jsonl` | Each refusal with its code: a snapshot of the same robot without the scene, materialized or submitted (`incompatible_snapshot`); decoded snapshots with a renamed joint, a missing object, or an unknown allow name (`incompatible_snapshot`); an unknown group or frame; a zero edge resolution; and short, non-finite, string, or boolean configurations. A snapshot with altered attachments at the current revision is `stale_snapshot` at submit. A configuration outside limits is invalid. A plan submitted with its snapshot runs and is linked to it in the trace. After a detach, the same snapshot is `stale_snapshot`. |
| `installed-conformance` (CI) | The `[mujoco]` wheel, in a clean environment, builds a planning scene on sscbirrt's native checker. |
| `reference-robots/<robot>/mujoco-startup.json` (CI) | Geodude, ADA, and ADA's bare hand opened from their installed wheels: mapping, runtime version, and exact time after 10 steps. |
| `installed-conformance/imports-mujoco.json` (CI) | The `[mujoco]` wheel in a clean environment: what importing the integration loads, and that the gate passes. |

The example package `examples/packages/mujoco_arm` uses primitive geoms only, so it
compiles without meshes. Its servos are tuned to hold against gravity with MuJoCo's
`implicitfast` integrator.

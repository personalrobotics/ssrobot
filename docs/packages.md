# Robot packages

The normative reference for portable robot packages (#10). A package is a directory
with an `ssrobot.toml` manifest at its root. Loading it produces one validated
`RobotDescription` and a report of every file it resolved. The manifest's wire form is
[`schemas/ssrobot.package.v1.json`](../schemas/ssrobot.package.v1.json).

```python
import ssrobot

package = ssrobot.load_package("examples/packages/bimanual_lift")  # a directory
package = ssrobot.load_installed_package("my_robot_assets")        # an installed module
package.description            # the RobotDescription
package.report()               # a PackageReport: resolved files and their hashes
```

`load_installed_package(name)` takes a dotted name of regular or namespace packages on
`sys.path`, such as `my_robot_assets` or `lab.robots.geodude`, in any mix: a namespace
package may sit under a regular one. It locates the first part with
`importlib.machinery.PathFinder`, and each later part with the path-entry finder of each
of its parent's directories, as `PathFinder` does. It imports nothing, so neither the
package nor any parent `__init__.py` runs. It then loads the `ssrobot.toml` in that directory.

- A malformed name fails with `invalid_name`.
- A missing package, a module that is not a package, or a package without a
  manifest fails with `package_not_found`.
- Packages reachable only through custom import hooks are not found.

## Manifest

```toml
schema = "ssrobot.package"
version = 1
robot = "bimanual_lift"          # the description's name
canonical_model = "kinematics"   # which [[models]] entry the description is built from
assets = ["meshes"]              # directories models refer to

[[models]]
name = "kinematics"
format = "ssrobot"
path = "kinematics.json"

[[profiles]]                     # runtime profiles, interpreted by that runtime's integration
name = "sim"
runtime = "mujoco"
path = "profiles/sim.toml"

[[calibrations]]                 # portable calibration; machine-local values stay outside
name = "nominal"
path = "calibration/nominal.toml"

[[semantics.groups]]             # the semantic layer: see docs/contracts.md
name = "left_arm"
joints = ["left_shoulder_pan", "..."]
```

| Key | Required | Meaning |
| --- | --- | --- |
| `schema`, `version` | yes | `"ssrobot.package"` and `1`. Any other schema or version is rejected. |
| `robot` | yes | Robot name: letters, digits, `_`, `.`, `-`. It becomes the description's name, whatever the model calls itself. |
| `canonical_model` | yes | Name of the model entry the description is built from. |
| `models` | yes | Model files. Entries other than the canonical one are alternate forms of the same robot; they are resolved and hashed but not parsed. |
| `semantics` | no | The semantic layer, with the same fields and spellings as `Semantics` in the wire form. Omitted tables are empty. |
| `assets` | no | Asset directories. |
| `profiles` | no | Runtime profiles, each naming the runtime that interprets it. |
| `calibrations` | no | Portable calibration files. |
| `inference` | no | Opt-in semantic inference; see *Inference*. Without it, nothing is inferred. |

Decoding is as strict as every other ssrobot record: unknown keys, missing required
keys, wrong types, and duplicate names fail. The semantic layer is validated against
the canonical model when the description is composed.

A package declares a robot's observation channels, but not when their readings count as
at rest. That depends on the source of the readings, its sampling, noise, and the
controller's settling, and a simulated arm and the physical one are different sources.
A runtime may offer rest criteria for the channels it sources that its evidence covers:
a MuJoCo profile in its `[[rest]]` tables (see *Profile* in [mujoco.md](mujoco.md)), and
a hardware driver from its own measurements. A channel no
source has criteria for cannot be watched without explicit criteria (*Rest watches* in
[contracts.md](contracts.md)).

### Joint limits

A model format may not express every limit:
- MJCF has no joint velocity or acceleration limit.
- URDF has no acceleration limit, and its velocity may be looser than the hardware.

A package declares the rest. Declared limits are the hardware's; planning
conservatively, such as at half speed, is a choice made per planning request, not by
lowering the limits here.

```toml
[[semantics.joint_limits]]
joint = "left_lift"
velocity = 0.1            # m/s for a prismatic joint, rad/s for a revolute one
acceleration = 0.5        # m/s^2 or rad/s^2

[[semantics.joint_limits]]
joint = "left_shoulder_pan"
velocity = 3.141592653589793
effort = 150.0
```

- **Fields.** Each declaration names a `joint` and any of `lower`, `upper`, `velocity`,
  `acceleration`, and `effort`. Unset fields keep the model's value. Rates must be
  positive.
- **Tighten only.** A declaration may add a limit the model lacks or tighten one it
  has. Widening fails with `widened_limit`. A position range can only be tightened,
  never added to a continuous joint.
- **Errors.** An unknown joint fails with `unknown_reference`; a second declaration for
  the same joint fails with `duplicate_name`.
- **Where they show up.** The limits are merged into the description's joints, so they
  are part of its fingerprint and of the `inspect` report. Validation enforces them:
  every trajectory segment must stay within its joints' velocity limits, and every
  waypoint within their acceleration limits (see docs/contracts.md, *Capabilities*).

### Gripper positions

`ctx.grip` checks a `GripperCommand` against the scene before it submits it, as
`ctx.execute` checks a plan: it evaluates the planning scene with the gripper's joints
where the command leaves them (see *Gripper commands* in [contracts.md](contracts.md)).
`ctx.submit` checks one the same way, allowing no contact. A package declares those
positions per gripper, and a gripper without them cannot be checked, so both refuse
it; only calibration, which measures them, submits with `ctx.grip(..., unchecked=True)`:

```toml
[[semantics.grippers]]
name = "gripper"
frame = "gripper"
joints = ["left_finger_joint", "right_finger_joint"]
open_positions = [0.03999987144670518, 0.03999987144670517]     # one per joint, in order
closed_positions = [1.2855329453159447e-07, 1.2855329453119205e-07]
```

A gripper lists every joint its fingers move, including a passive joint that follows
another through a coupling or equality constraint. A MuJoCo profile lists the gripper's
actuators, which may be fewer than its joints (see *Profile* in [mujoco.md](mujoco.md)).

- **Meaning.** Where the joints settle when the gripper is commanded fully open from
  closed, and fully closed on nothing from open, in joint units, in the order of
  `joints`, passive linkage joints included.
- **Rules.** Both or neither (`missing_field`); one position per joint
  (`shape_mismatch`); finite (`non_finite`); within each joint's limits where both
  bounds exist (`out_of_limits`). Without them, a description is unchanged except for
  its fingerprint, which carries the two empty fields.
- **Measuring them.** `python -m ssrobot.mujoco.calibrate`, installed with the `mujoco`
  extra, measures them from a package's MuJoCo runtime and prints the lines to paste.
  It takes a package directory or an installed package's name, as `ssrobot inspect`
  does. In a clone, `scripts/calibrate_gripper.py` measures a reference robot from its
  pin:

  ```sh
  python -m ssrobot.mujoco.calibrate examples/packages/mujoco_arm \
      --configuration level_hand --out artifacts/calibrate-gripper
  uv run python scripts/calibrate_gripper.py --out artifacts/calibrate-gripper --robot geodude
  ```

  From the profile's keyframe, or `--keyframe`, optionally moved to a named
  configuration, it closes each gripper, opens it and reads the open positions, then
  closes it and reads the closed ones. After each command ends it steps until, for every
  gripper joint, the range over the last 200 ms is at most 1e-6 and the change in its
  mean from the 200 ms before, extrapolated over 10 s, is at most 1e-6. Bounded jitter,
  such as MuJoCo's solver stopping at its tolerance against active joint limits, passes;
  a drift faster than 1e-7/s does not. It fails if that takes more than 20 s. Every command must
  end `reached_target`; one that does not fails at once, without settling. On every
  tick of every command and its settling, nothing outside the hand may touch the
  fingers, and the first contact fails: choose a start where nothing is near them and
  gravity does not act along their axes. MuJoCo's joint limits are soft, so a joint may
  settle slightly past a bound; a reading at most 1e-3 past it is declared at the bound,
  and anything further fails. The evidence, `<out>/<robot>.json`, records the
  provenance, every reading raw and as declared, the joints clamped, the settle times,
  each failure with its gripper, and a sha256 of the positions; an existing one is never
  replaced. The script's `--robot` measures a reference robot from its pin's start, or
  from `--commit SHA` of its repository.
- **Checked.** `check_reference_robots.py` re-measures every declared gripper of a
  reference robot with the same routine and fails if any joint differs by more than
  1e-6, the larger of 1e-6 and MuJoCo's joint resolution (it reports float64 `qpos`
  unquantized), or if the measurement fails or cannot run. A gripper that declares none
  is reported `undeclared`.

### Model formats

| Format | File | Extra |
| --- | --- | --- |
| `ssrobot` | A `KinematicModel` in ssrobot's JSON wire form ([schema](../schemas/ssrobot.KinematicModel.v1.json)) | |
| `mjcf` | MuJoCo XML, usually the scene that includes the robot | |
| `urdf` | URDF | Optional `srdf = "<path>"` with SRDF semantics |

Every format produces the same `KinematicModel`, plus whatever semantics the file
carries. That model is merged with the manifest's `semantics`. A name declared in both
is a duplicate and fails.

**Several models.** A package may list several models, for example URDF and SRDF as its
canonical source of semantics, plus an MJCF for MuJoCo. Every listed model is loaded,
so all its files are resolved inside the package, hashed, and reported, and a model
ssrobot cannot load fails the package. Only the canonical model builds the description.
Runtimes choose the model they execute through their profile, and cross-check it
against that description ([mujoco.md](mujoco.md)):

```toml
canonical_model = "urdf"                 # the semantics: groups, states, limits

[[models]]
name = "urdf"
format = "urdf"
path = "arm.urdf"
srdf = "arm.srdf"

[[models]]                               # what MuJoCo compiles
name = "mujoco"
format = "mjcf"
path = "arm_mujoco.xml"

[[profiles]]                             # names the "mujoco" model and a start keyframe
name = "sim"
runtime = "mujoco"
path = "mujoco.toml"
```

**What loaders keep, and what they don't.** The description holds topology, joint
limits, and semantics. Loaders resolve every file a model refers to: includes, meshes,
textures, height fields, skins, and the SRDF. Each must stay inside the package, and
each is listed with its hash in the report. Loaders also report, as `items`, what the
model declares but the description deliberately does not hold: actuators,
transmissions, tendons and equality constraints, mimic joints, MJCF sensors,
keyframes, passive joints, and SRDF end-effector declarations. No dynamics, inertia,
geometry, poses, or actuator parameters are copied. Those belong to runtimes, which
read the source model themselves. Non-fatal findings, such as ignored elements or
unresolved ambiguity, are reported as `diagnostics`.

### MJCF

The loader needs no MuJoCo. It applies MuJoCo's semantics to this subset:

- `<include>` anywhere, as MuJoCo defines it:
  - The path is relative to the main model file and must stay inside the package.
  - Only the main file must be `<mujoco>`. An included file may use any top-level
    wrapper, such as `<mujocoinclude>`, which is removed. It must contribute at least
    one element (`empty_include`).
  - Each file may be included at most once in the whole model, however the path is
    spelled or symlinked (`duplicate_include`). Including a file from within itself
    fails with `include_cycle`.
- `<compiler>`: `angle`, which defaults to `degree`; `autolimits`, which defaults to
  `true`; and `meshdir`, `texturedir`, and `assetdir`. When files merge, later
  attributes win.
- `<default>` classes, nested and inherited. They apply through an element's `class`,
  or else the nearest enclosing `childclass` on a body or `<frame>`. Every `class` and
  `childclass` is checked where it appears, even if nothing uses it, and an unknown
  class fails with `unknown_reference`.
- Bodies, sites, and cameras become frames under `world`.
  - `<frame>` elements are transparent.
  - An unnamed body without joints is merged into its parent, with a diagnostic.
  - An unnamed site or camera is ignored, with a diagnostic.
  - Names must be unique across bodies, sites, and cameras.
- At most one `hinge` or `slide` joint per body. A limited hinge is revolute, an
  unlimited hinge continuous, and a limited slide prismatic. Hinge ranges convert from
  degrees when `angle` is `degree`. A `range` without `limited="true"` while
  `autolimits` is false fails with `ambiguous_limits`.
- A joint's `actuatorfrcrange`, which clamps the total actuator force on it, is its
  effort limit. `actuatorfrclimited` follows the same rules as `limited`.
  - An effort limit is one magnitude for both directions, so only a symmetric range
    `-a a` maps to it, as `a`.
  - MuJoCo also allows asymmetric and one-sided ranges. ssrobot can't represent those
    without widening or narrowing them, so they fail with `asymmetric_effort_range`. MJCF has no joint velocity or acceleration limit; declare those in
  the manifest (see *Joint limits*).
- `<contact><exclude body1 body2>` becomes a collision allowance with reason
  `mjcf contact exclude`. Both names must be MJCF bodies, `world` included; sites and
  cameras are frames but not bodies (`unknown_reference`).

These kinematic constructs fail with `unsupported_construct`, never silently:

- ball and free joints;
- several joints in one body;
- unbounded slides;
- joints in unnamed bodies;
- `<attach>`, `<replicate>`, `<composite>`, and `<flexcomp>`;
- `<model>` assets.

Joint references in actuators, tendons, and equality constraints must name existing
joints.

### URDF and SRDF

The URDF loader works without ROS.

- **Frames.** Links become frames, rooted at the one link no joint moves. Fixed
  joints only attach frames.
- **Joints.** Revolute, continuous, and prismatic joints become joints. Revolute and
  prismatic joints need `<limit lower upper>`. `velocity` and `effort` are optional
  but must be positive when given (`invalid_limits`). Floating and planar joints fail
  with `unsupported_construct`.
- **Reported.** Mimic joints and transmissions are reported as items, and their joints
  must exist.
- **Meshes and textures.** Visual and collision meshes, and the textures of top-level
  and inline materials, resolve relative to the URDF file, or as
  `package://<robot>/...` for this package only. Each file is hashed and reported once
  per role. Image and mesh contents are never interpreted.

The SRDF must name the same robot as the URDF (`srdf_mismatch`). Group names must be
unique (`duplicate_name`), since a later group never silently replaces an earlier one.
Every passive joint must name a URDF joint (`unknown_reference`). Its elements map to
neutral records:

| SRDF | Becomes |
| --- | --- |
| `group` | A `JointGroup`. A `chain` gives the movable joints from base to tip, a `joint` that movable joint (a fixed one adds nothing), and a `link` the movable joint that moves it. A group made only of non-composite subgroups is composite; any other mixture is flattened in order, with a diagnostic. A group with no movable joints is skipped, with a diagnostic. |
| `group_state` | A `NamedConfiguration`; every joint of the group needs a value. |
| `disable_collisions` | A `CollisionAllowance`, keeping `reason`. |
| fixed `virtual_joint` | A parent frame above the root link. Other virtual joint types are ignored, with a diagnostic. |
| `end_effector` | Nothing on its own; see below. |
| `passive_joint` | An item. |

**End effectors.** SRDF's `end_effector` attaches a component group at a
`parent_link`. When it names a `parent_group`, that group must differ from the
component group (`invalid_group`). It must also contain `parent_link`, meaning one of
its joints moves the link, directly or through fixed joints below the moved link
(`invalid_chain`). That link is an attachment point, not a tool center point, so it never
becomes `EndEffector.frame`. If the package declares an end effector of the same name,
its frame must be at or below `parent_link` (`invalid_chain` otherwise). If it does
not, the package report carries an `ambiguous_end_effector` diagnostic naming the group
and asking for the TCP frame. No end effector is created.

## Inference

Model files often carry no semantics. A package can ask ssrobot to propose them:

```toml
[inference]
mode = "adopt"           # or "report"
reject = ["chain:left_lift..left_wrist_3"]

[[inference.confirm]]
candidate = "chain:left_shoulder_pan..left_wrist_3"
name = "left_arm"
```

Inference reads only the structure of the canonical model's frame tree. Names are
never evidence. Three rules propose candidates, each with a stable identifier and the
reasons for it:

| Rule | Candidate | Evidence |
| --- | --- | --- |
| `serial_chain` | `chain:<first>..<last>`: a joint group and its manipulator | A maximal series of at least 3 movable joints, with no branching between them. The base frame is the first joint's parent and the tool frame the last joint's child. If the series starts with prismatic joints, such as a lift, a candidate without them is derived too. Both share an ambiguity set, and the derived one's reasons say how it was derived. |
| `gripper` | `gripper:<frame>`: a gripper | A frame at the tip of a chain whose subtree splits into at least 2 moving branches, each of at most 2 joints in series. Its joints are every joint below it. |
| `tool_center_point` | `end_effector:<frame>`: an end effector | A frame-tree leaf strictly below the chain's tool frame whose path from the tool crosses no joint. Such a leaf is on the rigid body at the chain's tip; the Franka, whose only frames below the tool are moved by finger joints, has none. A gripper is mounted on that body too, so this covers sites on the gripper and on its mount, whether above or below the gripper frame. The candidate references the chain's gripper, if any. Several such leaves share an ambiguity set. |

**Identifiers.** Source names inside an identifier are percent-encoded. Every
character except ASCII letters, digits, `_`, `-`, and `/` becomes `%XX` per UTF-8 byte,
in uppercase hex. An encoded name therefore never contains `.` or `:`, so `..` and the
`kind:` prefix are unambiguous. For example, a chain from `a` to `b..c` is
`chain:a..b%2E%2Ec`, and a TCP frame `t:1` is `end_effector:t%3A1`. Identifiers are
checked to be unique before any override applies (`duplicate_candidate`). Write them in
`confirm` and `reject` exactly as the report shows them.

**Declarations.** A candidate is compared with the entities it would contribute:

- A chain whose joints match a declared group, but which no declared manipulator uses,
  is *partially declared*. Adopting it adds only a manipulator, built on that group. It
  keeps the group's name unless confirmed under another one.
- A chain with a declared manipulator, or a gripper or end effector whose frame is
  declared, is *declared*.
- A declared member of an ambiguity set, partially or fully, is a choice: its
  alternatives become `not_chosen`.

Each candidate's outcome is one of the following:

| Outcome | When |
| --- | --- |
| `confirmed` | Listed in `[[inference.confirm]]`. It becomes entities under the given `name`: a group and a manipulator for a chain, a gripper, or an end effector. |
| `rejected` | Listed in `reject`. |
| `not_chosen` | Another member of its ambiguity set was confirmed or declared. |
| `declared` | Everything it would contribute is declared already; nothing is added. |
| `adopted` | In `adopt` mode, the only open candidate of its kind. It takes the default name `arm`, `gripper`, or `end_effector`, or a reused group's name, if that name is free in its namespaces. |
| `ambiguous` | In `adopt` mode, its kind has more than one remaining candidate, or the default name is taken. An `ambiguous_<kind>` diagnostic lists them. |
| `reported` | `report` mode, where nothing is adopted unless confirmed. |

A single arm can therefore be adopted as is. A dual-arm robot, or an arm on a lift,
stays ambiguous until the package names each candidate it wants. Inference never picks
an active arm.

Adopted manipulators get the one adopted or declared end effector at or below their
tool frame, if there is exactly one. Adopted end effectors get the gripper above them.
A gripper with no TCP candidate gets a `no_tcp_candidate` diagnostic.

**Safety.** Inference never declares command capabilities or observation channels. An
inferred group cannot be commanded until the package declares a capability for it,
which is an explicit selection. A declared capability that names an entity inference
left ambiguous fails as an unknown reference. Everything adopted passes the same
validation as declared semantics.

Confirming or rejecting an unknown candidate fails with `unknown_reference`. These
fail with `conflicting_override`:

- confirming two candidates from one ambiguity set;
- confirming a candidate whose alternative is declared;
- confirming or rejecting a declared candidate;
- confirming and rejecting the same candidate.

Confirming or rejecting a partially declared chain decides only its manipulator. The package report's `inference` field
lists every candidate with its rule, reasons, ambiguity set, outcome, name, and the
override that decided it.

## Paths

- Every manifest path is a plain relative POSIX path: not absolute, no `\`, and no
  empty, `.`, or `..` segments (`invalid_path`).
- A path resolves against the package root after following symlinks, and must stay
  inside the root (`path_escape`). This includes `ssrobot.toml` itself. It must exist
  (`missing_file`) and be a file, or a directory for `assets` (`wrong_type`).
- Every file inside an asset directory is checked the same way before it is read:
  - A file symlink is followed only if it resolves inside the root, and is hashed
    under the link's own path. Otherwise it fails with `path_escape`.
  - Directory symlinks are never traversed. One leading outside the root fails with
    `path_escape`; any other fails with `unsupported_symlink`.
  - Broken links fail with `missing_file`, and special files such as FIFOs fail with
    `wrong_type`.
- Model loaders resolve their own references through the same `Resolver`. They accept
  `package://<robot>/<path>` only for this package's own robot name
  (`unknown_package` otherwise).

Packages must not contain credentials or host-specific device paths. Those belong to
machine-local configuration.

## Refusals

Loading, `ssrobot init`, `inspect`, and `doctor` refuse what they cannot interpret
without guessing. A refusal names its code, the file or declaration involved, and the
invalid or missing value. The commands also print why ssrobot will not choose for the
author, what to do next, and the section below that explains it. `DoctorReport` carries
the same guidance for each failed check. A code without its own row gets general
guidance.

<!-- refusals:start -->
| Code | Why ssrobot refuses | Next | See |
| --- | --- | --- | --- |
| `ambiguous_chain` | Several chains could be the arm; choosing one would decide what moves. | Answer each `chain:` decision in `ssrobot init`, or declare the manipulator. | [authoring.md#decisions](authoring.md#decisions) |
| `ambiguous_end_effector` | Several frames could be the tool center point; a wrong one moves every pose goal. | Answer each `end_effector:` decision in `ssrobot init`, or declare [[semantics.end_effectors]] with its frame. | [authoring.md#decisions](authoring.md#decisions) |
| `ambiguous_gripper` | Several frames could be the gripper; choosing one would decide what grasps. | Answer each `gripper:` decision in `ssrobot init`, or declare the gripper. | [authoring.md#decisions](authoring.md#decisions) |
| `ambiguous_limits` | Whether MuJoCo applies the range depends on settings ssrobot will not assume. | Set limited='true' on the joint, or autolimits='true' on <compiler>. | [packages.md#mjcf](#mjcf) |
| `asymmetric_effort_range` | ssrobot's effort limit is one magnitude for both directions, and the range has two. | Make actuatorfrcrange symmetric about zero, or remove it. | [packages.md#mjcf](#mjcf) |
| `conflicting_override` | A candidate both included and excluded has no single answer. | Keep the candidate in include or in exclude, not both. | [authoring.md#answers](authoring.md#answers) |
| `duplicate_candidate` | A candidate answered twice has no single answer. | Answer each candidate once, across include and exclude together. | [authoring.md#answers](authoring.md#answers) |
| `duplicate_include` | Including a file twice declares its elements twice. | Remove the repeated include. | [packages.md#mjcf](#mjcf) |
| `duplicate_key` | With a key given twice, either value could be the intended one. | Keep one of the repeated keys. | [packages.md#manifest](#manifest) |
| `duplicate_name` | Two entities with one name make every reference to it ambiguous. | Rename or remove one of them, then rerun `ssrobot doctor PACKAGE`. | [packages.md#manifest](#manifest) |
| `empty_include` | An include that adds nothing usually names the wrong file. | Correct or remove the include. | [packages.md#mjcf](#mjcf) |
| `frame_tree` | Every frame must have exactly one place in one tree. | Correct the joint's parent and child so the frames form a single tree. | [packages.md#model-formats](#model-formats) |
| `include_cycle` | A model that includes itself has no finite content. | Remove the include that closes the cycle. | [packages.md#mjcf](#mjcf) |
| `invalid_capability` | A command must fit what the component can physically accept. | Declare the command for a component that accepts it. | [packages.md#manifest](#manifest) |
| `invalid_chain` | A manipulator's joints must move the frames between its base and tool. | Choose base and tool frames that the group's joints connect. | [packages.md#manifest](#manifest) |
| `invalid_group` | Groups nest one level, so a composite's parts are unambiguous. | Compose the group from non-composite subgroups. | [packages.md#manifest](#manifest) |
| `invalid_limits` | Limits that contradict each other admit no motion. | Give a lower bound below the upper one, both or neither. | [packages.md#joint-limits](#joint-limits) |
| `invalid_name` | Names are identifiers in records and URIs; other characters are ambiguous there. | Use only letters, digits, '_', '.', and '-' (a dotted name for a Python module). | [packages.md#manifest](#manifest) |
| `invalid_path` | Only plain relative paths mean the same thing wherever the package is installed. | Write the path relative to the package root, without '..' or a leading '/'. | [packages.md#paths](#paths) |
| `invalid_reference` | The reference is not allowed for this kind of entry. | Remove it, or move it to the entry kind that takes it. | [packages.md#model-formats](#model-formats) |
| `joint_order` | Joint order is the meaning of every configuration of the group. | List the group's joints from base to tool. | [packages.md#manifest](#manifest) |
| `malformed_json` | The file is not JSON, so none of it can be trusted. | Fix the syntax at the reported position, then rerun the command. | [packages.md#model-formats](#model-formats) |
| `malformed_toml` | The file is not TOML, so none of it can be trusted. | Fix the syntax at the reported line, then rerun `ssrobot doctor PACKAGE`. | [packages.md#manifest](#manifest) |
| `malformed_xml` | An unreadable model cannot be described. | Fix the XML at the reported element; the model must load in its own tools first. | [packages.md#model-formats](#model-formats) |
| `manifest_exists` | Replacing a different manifest would discard the author's work. | Write elsewhere with `--output PATH`, or replace it with `--force`. | [authoring.md#ssrobot-init-model](authoring.md#ssrobot-init-model) |
| `missing_field` | A required value has no safe default. | Add the field at the reported path, then rerun `ssrobot doctor PACKAGE`. | [packages.md#manifest](#manifest) |
| `missing_file` | A package must carry every file it uses. | Add the file, or correct the path; paths are relative to the package root. | [packages.md#paths](#paths) |
| `no_tcp_candidate` | Nothing in the model marks the tool center point. | Declare the end effector with its frame, through `end_effectors` in the answers. | [authoring.md#answers](authoring.md#answers) |
| `non_finite` | NaN and infinity have no physical meaning in a robot description. | Replace the value at the reported path with a finite number. | [packages.md#manifest](#manifest) |
| `noncanonical_pair` | A pair has one canonical spelling so it compares and hashes consistently. | Order the frames so frame_a sorts before frame_b. | [packages.md#manifest](#manifest) |
| `out_of_limits` | A configuration outside the joint limits cannot be commanded. | Move the value inside the limits that `ssrobot inspect` shows. | [packages.md#joint-limits](#joint-limits) |
| `package_not_found` | An installed package is found by its module name without importing it. | Install the package, check the dotted module name, and ship ssrobot.toml inside it. | [authoring.md#ssrobot-doctor-package](authoring.md#ssrobot-doctor-package) |
| `path_escape` | A file outside the package root would not ship with the installed package. | Move the file inside the package root, or set the root with `--package-root`. | [packages.md#paths](#paths) |
| `schema_mismatch` | The file declares a different record, so it is not this kind of file. | Start the manifest with `schema = "ssrobot.package"`, or run `ssrobot init MODEL`. | [packages.md#manifest](#manifest) |
| `shape_mismatch` | A value with the wrong number of entries cannot be matched to joints. | Give one value per joint of the group, in the group's order. | [packages.md#manifest](#manifest) |
| `srdf_mismatch` | An SRDF written for another robot would attach the wrong semantics. | Use the SRDF whose robot name matches the URDF's. | [packages.md#urdf-and-srdf](#urdf-and-srdf) |
| `undeclared_limits` | A planner times a motion from each joint's velocity and acceleration limits, and MJCF cannot express them, nor URDF an acceleration; a guessed limit could exceed the hardware's. | Declare `velocity` and `acceleration` in `[[semantics.joint_limits]]` for each joint named, from the hardware's specification, then rerun `ssrobot doctor PACKAGE`. | [packages.md#joint-limits](#joint-limits) |
| `unknown_field` | An unrecognized field is usually a misspelling; ignoring it would drop intent. | Correct or remove the field at the reported path, then rerun `ssrobot doctor PACKAGE`. | [packages.md#manifest](#manifest) |
| `unknown_package` | A package:// URI must name this robot, or the file could come from another package. | Name the robot as the model's package:// URIs do (`ssrobot init MODEL --robot NAME`), or correct the URIs. | [packages.md#paths](#paths) |
| `unknown_reference` | The name refers to nothing declared, and ssrobot will not guess a substitute. | Declare the referenced entity, or correct the name to one that `ssrobot inspect` lists. | [packages.md#manifest](#manifest) |
| `unknown_schema` | Without a known schema, the fields have no defined meaning. | Name a schema this ssrobot defines; `ssrobot init MODEL` writes a valid manifest. | [packages.md#manifest](#manifest) |
| `unresolved_decisions` | Each open decision is a semantic choice the model does not settle. | Answer them on a terminal, or in a file passed with `ssrobot init --answers FILE`. | [authoring.md#answers](authoring.md#answers) |
| `unsupported_construct` | ssrobot reads only constructs whose kinematics it can describe exactly. | Simplify the reported element, or describe the robot as ssrobot kinematics JSON. | [packages.md#mjcf](#mjcf) |
| `unsupported_format` | The model format decides how the file is read, and the suffix does not name one. | Use a .xml (MJCF), .urdf, or .json (ssrobot kinematics) model file. | [packages.md#model-formats](#model-formats) |
| `unsupported_symlink` | A directory symlink can change what the package contains after it is checked. | Replace the symlinked directory with a real one. | [packages.md#paths](#paths) |
| `version_mismatch` | A version this ssrobot does not implement may mean something different. | Write `version = 1`, or install the ssrobot that wrote the file. | [packages.md#manifest](#manifest) |
| `wheel_differs` | The installed package would describe a different robot than its source. | Rebuild the wheel from the current source. | [authoring.md#ssrobot-doctor-package](authoring.md#ssrobot-doctor-package) |
| `wheel_incomplete` | An installed package must carry every file it uses. | Include the listed files in the build (for hatch, `[tool.hatch.build]`), then rebuild. | [authoring.md#ssrobot-doctor-package](authoring.md#ssrobot-doctor-package) |
| `wheel_manifest` | The installed package is found by its one ssrobot.toml. | Ship exactly one ssrobot.toml for this robot inside the wheel's package directory. | [authoring.md#ssrobot-doctor-package](authoring.md#ssrobot-doctor-package) |
| `wheel_unloadable` | The package loads from source but not as installed. | Fix the reported refusal in the built package, then rebuild. | [authoring.md#ssrobot-doctor-package](authoring.md#ssrobot-doctor-package) |
| `wheel_unreadable` | A wheel that cannot be read cannot be installed either. | Rebuild the wheel (`uv build`), then rerun `ssrobot doctor PACKAGE --wheel WHEEL`. | [authoring.md#ssrobot-doctor-package](authoring.md#ssrobot-doctor-package) |
| `widened_limit` | The model's limits are the robot's; a manifest may only tighten them. | Declare a value within the model's limit, or change the model. | [packages.md#joint-limits](#joint-limits) |
| `wrong_type` | A value or file of the wrong kind cannot be converted without guessing. | Give the reported field the type the manifest table shows, or point the reported path at a regular file, then rerun `ssrobot doctor PACKAGE`. | [packages.md#manifest](#manifest) |
| `wrong_value` | The value is outside the field's allowed set. | Use one of the values the manifest table lists, then rerun `ssrobot doctor PACKAGE`. | [packages.md#manifest](#manifest) |
<!-- refusals:end -->

## Report and determinism

`RobotPackage.report()` lists, in a fixed order, the manifest, each model, each asset
directory, each profile, and each calibration file. For each it gives the role, the
resolved path relative to the root, and the SHA-256 of the content. A directory is
hashed over its sorted file paths and their hashes. The report also gives the
description's fingerprint. Loading identical content from anywhere, including as an
installed Python package, yields byte-identical reports.

## Examples

- [`examples/packages/minimal_arm`](../examples/packages/minimal_arm): a three-joint
  arm with a passive tool.
- [`examples/packages/bimanual_lift`](../examples/packages/bimanual_lift): two
  six-joint arms on independent lifts. It has composite groups, grippers with linkage
  joints, wrist force-torque sensors, a head camera, a runtime profile, and a
  calibration file.

`uv run pytest tests/test_packages.py` loads both and writes their descriptions,
semantic summaries, and reports under `artifacts/`. It also checks a table of
malformed packages; see the evidence table in [contracts.md](contracts.md).

## Reference robots

Geodude and ADA are the two full reference robots. Each owns its manifest in its asset
repository. [`references/robots.toml`](../references/robots.toml) pins the first commit
that carries it, with the structure the robot's report must show. ADA's repository has a
second package, `ada_hand`: the same arm and gripper without the articutool, so its
fingers can close on an object. It is pinned as a robot of its own.

```sh
uv run python scripts/check_reference_robots.py --out artifacts/reference-robots
```

For each robot, this downloads the pinned commit and builds its wheel with `uv build`.
The build backends come only from
[`references/build-constraints.txt`](../references/build-constraints.txt), which locks
setuptools, Hatchling, and their dependencies by version and hash; a backend that is not
in that file, or whose hash differs, fails the build. Regenerate it with the command at
its top when a reference robot changes its `build-system.requires`. The job also pins
the uv version. The script then runs two public commands, and opens the runtime:

- `ssrobot doctor` with `--wheel`. Its `wheel` check loads the wheel's contents through
  `load_installed_package`.
- `ssrobot inspect <module> --json` after the source checkout is deleted and the wheel
  is installed, without dependencies, into an empty target by `uv pip install
  --target`. The installer lays out the wheel, including any `.data` relocation, and
  the command runs from an empty directory with that target as the only location of
  the package.
- `MujocoRuntime` on the installed package, in the same isolation, stepped 10 times. It
  starts from the package's own start keyframe, or from the pin's `keyframe` for a
  package that declares none: a model's default state need not be a valid start, and
  `MujocoRuntime` refuses one outside the joint limits. The number of command
  capabilities and channels it confirms must equal the pin's `confirmed_commands` and
  `confirmed_channels`. It then **drives** the robot. Every confirmed trajectory group
  moves from where it is a small step toward the middle of each joint's range, and
  must succeed, which means reaching its goal. Every confirmed gripper closes on
  nothing, then opens unobstructed, and each command must end `reached_target`, as the
  gripper's declared completion detector decides; its own `gripper_opening` channel is
  recorded beside it. A gripper without a confirmed opening channel fails. It
  writes `mujoco-startup.json`, holding the mapping in [mujoco.md](mujoco.md) and what
  was driven, and requires exact time and a package loaded from the install.
- The **gripper positions** (#243): every gripper that declares `open_positions` and
  `closed_positions` is re-measured by `scripts/calibrate_gripper.py`'s routine from
  the same start, and each joint must match within 1e-6 (*Gripper positions*). A
  gripper that declares none is reported `undeclared`, which passes.
- The **two-robot planning proof** (#24), when the pin has a `scenario` table. One
  function, `scenario`, serves every robot; the table is all that differs: the
  manipulator, a scene from `references/scenes/` and its object, a named configuration,
  and a task space region (the constrained frame, its offset from the object, and the
  bounds). From fresh snapshots it plans with sscbirrt and ssik to the region, then to
  the named configuration restricted to the manipulator's joints. Each plan keeps
  sscbirrt's path and timed trajectory and is run with `ctx.execute`: its compiled
  command is exactly that trajectory sampled at the runtime's declared 2 ms, validated by
  the same validator, and submitted. Offline `prepare` of the same inputs must give the
  same artifact, and the trace must link the compiled record to the submission and its
  terminal state. A fresh snapshot records
  what was physically achieved, which must be within bounds: for the region, that the
  frame ended within 1 cm and 0.02 rad of the planned goal pose (computed in the scene
  it was planned in);
  for the configuration, the largest joint error (continuous joints modulo a turn),
  within 0.01. An effort-limit constraint must fail negotiation
  (`unsupported_constraint`) and the path alone must not be execution ready
  (`untimed_result`). After the region plan runs, declaring its object held changes
  the scene, so executing the same plan again must fail with `stale_snapshot` and
  submit nothing. It runs twice, from clean directories, and both runs must hold
  the same files, byte for byte: each `*.result.json` and `*.prepared.json`, and
  `scenario.json` with every execution's outcome. They are under `scenario/run-1` and
  `run-2`. No full trace is kept: each `applied` record repeats the whole submitted
  trajectory (#130).
- The **concise planning proof** (#142), for every robot with a scenario. One function,
  `journey`, is the user's code:
  - `CBiRRT.from_package` for the manipulator;
  - the manipulator view;
  - a 5 cm straight move up with no snapshot;
  - `ctx.execute`;
  - `run_until`.

  Its plan, compiled command, and linked trace records are kept, with the terminal
  status and a cost report: its concepts, its tagged setup and motion lines, and why
  each remaining argument is explicit.

  In the scenario's scene, `concise` also shows these. It passes when the journey
  succeeds and all of them hold, byte for byte across two runs:
  - an omitted snapshot gives exactly the request an explicit one taken at the same
    instant does;
  - an implicitly captured plan is refused with `stale_snapshot` after the scene
    changes, with nothing submitted;
  - which manipulators ssik can build a planner for;
  - an unnamed manipulator is refused on a robot with several.

  The journey must capture exactly one snapshot, the one its request and submission
  name. In CI, the whole check runs with the built ssrobot wheel, installed with the
  locked extras into a clean environment (`--require-installed-ssrobot`, which fails
  unless ssrobot is loaded from outside the checkout).
- The **guarded-contact proof** (#124, #236), when the scenario has a `guard` table.
  One function, `guarded`, serves every robot. The table gives:
  - the frame and its region relative to the object;
  - the direction and distance of the move, and its duration;
  - the guarded channel: a wrench channel and a force threshold, or a joint-effort
    channel and a margin.

  It plans with sscbirrt to the region, executes, and settles. It then builds the
  straight move of the frame from the planning scene's forward kinematics, one waypoint
  per control tick on a cosine profile. It submits that as a `GuardedJointTrajectory`
  with a tared guard: on a wrench channel, a force-magnitude `WrenchGuard`; on a
  joint-effort channel, an `EffortGuard`. An effort guard's thresholds are derived, not
  declared: the same move first runs unguarded in a runtime without the scene, and
  every joint's threshold is the margin times the largest tared change of any joint's
  effort over it. The move is meant to make contact, so it is not geometrically
  validated (#143). The same command then runs in a runtime without the scene, held at
  the same setpoint first.

  It passes when the arm starts touching nothing, contact ends with `guard_triggered`
  on the first tick the script's own reading of the channel trips the guard, no sooner
  than the arm first touches the scene, and the free run ends with
  `trajectory_completed`. A descent that starts in contact is refused before it runs:
  it cannot show that the guard detects contact (#238). The touch is read from the
  simulation as ground truth only, and counts only the bodies the arm's joints move,
  so an object resting on a fixed part of the robot, such as Geodude's worktable, is
  not a touch. The guard never reads it. `guarded.json` records the latency from first
  contact to the trip, with the descent's speed at first contact and the guard's
  measure at the trip. It is evidence, not a bound: the simulated sensor and controller
  add no delay, so the latency is the time the contact's force takes to build to the
  threshold. Both runs must give the same `guarded.json` and `guarded.command.json`,
  byte for byte.
  - **Geodude:** the open hand moves along its approach axis from the side-grasp band
    into the cylinder.
  - **ADA:** the fork tip moves down onto the cylinder's top.
  - **ADA's bare hand:** the open hand, palm down beside the cylinder, moves down onto
    the table, guarded by the arm's joint actuator effort (`arm_qf`). The effort is what
    the actuators exert, not a contact torque: the guard sees the table because the
    obstructed servos push harder.
- The **gripper-contact proof** (#219), when the scenario has a `grip` table. One
  function, `gripped`, serves every robot. The table gives the hand frame, a cylinder's
  radius and half-length, and its pose in that frame. The function finds where the
  frame is at the start and stages a scene with that cylinder fixed there, between the
  fingers. It opens the gripper, then closes it, observing the portable
  `gripper_opening` channel every tick.

  It passes when the cylinder touches nothing at the start, the open ends
  `reached_target`, and the close ends `stopped_short` while closing, by the gripper's
  declared detector, with the fingers then touching the cylinder. Contacts are read
  from the simulation as ground truth only; the detector never reads them. Both runs
  must give the same `grip.json` and scene, byte for byte.
  - **Geodude:** a 4 cm cylinder across the open fingers, 2.5 cm ahead of the TCP.
  - **ADA:** none. Its package mounts the articutool in the hand, with the tool's
    handle where the fingers close and the fingers' contacts with it excluded, so no
    object can be placed in its grasp.
  - **ADA's bare hand:** a 5 cm cylinder across the open fingers, where sstsr's side
    grasp for the JACO2 hand puts it, 6.41 cm ahead of the palm grasp site.

It then checks that the report is a valid `ssrobot.PackageReport`, that its fingerprint
matches its description, that nothing is ambiguous, and that the description
fingerprint, model format, license, and the counts of manipulators, grippers, end
effectors, and joint kinds match the pins. The fingerprint is the robot's reviewed
semantic identity: any change to a frame, joint, group, tool center point, sensor, or
collision allowance changes it, so an intended change must update the pin in review.
No presentation is compared byte-for-byte, and wheel hashes are recorded but not pinned,
because builders write timestamps. `references.json` records each robot's commit,
archive and wheel hashes, license, and fingerprint; the uv and Python versions, the
constraints file's hash, and the backend versions it locks; and the Franka parser
fixture's upstream commit and license. CI runs this as the `reference-robots` job and
uploads the reports. That job is the only part of the build that needs network access:
it downloads the commits from GitHub and the locked build backends from the package
index.

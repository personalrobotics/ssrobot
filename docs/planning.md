# Planning with sscbirrt, ssik, and sstsr

Planning needs a stable statement of its initial conditions. A `RobotContext` captures
those conditions in an immutable `SceneSnapshot`, from which a runtime can materialize
any number of isolated `PlanningScene` values. These scenes do not advance time,
change the context, or command the robot. They can therefore support concurrent
planning, while preparation, validation, and execution remain operations of the live
context.

`ssrobot.planning` puts sscbirrt (planning and timing), ssik (analytic inverse
kinematics), and sstsr (task space regions) behind ssrobot's neutral planning contracts
([contracts.md](contracts.md), *Planning requests and results*). Install it with the
`planning` extra; together with `mujoco`, both extras resolve the same exact MuJoCo:

```sh
uv add "ssrobot[mujoco,planning]"
```

| Name | What it is |
| --- | --- |
| `CBiRRT(description, *, kinematics=None, config=None, backend="auto", line_margin_m=25e-6)` | A `Planner`: sscbirrt's constrained bidirectional RRT, timed by sscbirrt |
| `CBiRRT.from_package(package, manipulator, *, config=None, backend="auto", line_margin_m=25e-6)` | The same, with `SsikKinematics.from_package(package, manipulator)`, so it plans pose, offset, and TSR goals and path constraints for that manipulator; `kinematics_unavailable` if ssik cannot solve it |
| `SsikKinematics.from_package(package, manipulator)` | Analytic IK for one manipulator from the package's canonical MJCF |
| `CBiRRT.validator(request, scene)` | The `MotionValidator` the planner applies to `request`: an `SscbirrtValidator` over sscbirrt's public `Validator` |
| `RestToRestProcessor()` | A path-preserving `TrajectoryProcessor` for a plan that has only a path |

Executing a plan is core: `ctx.execute(plan, planner=planner)` compiles it with
`ssrobot.prepare` for the runtime's declared contract, asking `planner.validator`, and
submits it (see *Executing a plan*).

## Ordinary planning

```python
planner = CBiRRT.from_package(package, "right_arm")              # setup
with ssrobot.RobotContext(package.description, runtime) as ctx:  # setup
    arm = ctx.manipulator("right_arm")                           # setup
    plan = arm.plan_to_end_effector_offset((0.0, 0.0, 1.0), 0.05, planner=planner)
    execution = ctx.execute(plan, planner=planner)
    status = ctx.run_until(execution, max_ticks=20_000)
```

A manipulator view plans to these goals:

| Goal | Public call |
| --- | --- |
| One joint configuration, or any of several alternatives | `plan_to_configuration`, `plan_to_configurations` |
| A selected tool or other frame at a pose | `plan_to_end_effector_pose` |
| A straight Cartesian approach or retreat inside a constrained corridor | `plan_to_end_effector_offset` |
| Any pose in one or more task-space regions | `plan_to_tsr` |
| Any of the above while a frame remains in task-space regions along the path | the call's `path_constraint` option |

Pose, offset, and TSR goals, and path constraints, need kinematics for the arm
(`CBiRRT.from_package`, below).

A `plan_to_*` or `request` call without `snapshot=` captures exactly one snapshot as it
starts, and records its fingerprint in the request. From there it is recorded in the
result, the compiled artifact, the submission, and the trace, exactly as for an explicit
snapshot. An omitted snapshot and one captured at the same instant give equal requests.
Pass `snapshot=ctx.snapshot()` explicitly to plan several requests in exactly the same
world. A plan captured either way is refused at `execute` once the scene changes
(`stale_snapshot`).

This example is for a manual clock, as in simulation, where `run_until` steps the runtime
and `max_ticks` bounds it. On an external clock, as on hardware, `run_until` polls
instead and needs `timeout_s`, wall-clock seconds; it refuses `max_ticks` alone.

What stays explicit is deliberate:
- the runtime, because nothing chooses a simulator or a robot for you;
- the manipulator, when the robot has several (`ambiguous_manipulator` otherwise);
- the planner, with its kinematics and validation policy, because there is no planner
  registry;
- planning, then `execute`, because a `plan_to_*` call never moves the robot, and the
  plan can be inspected first;
- `planner=` again at `execute`, because a `PlanResult` is serializable data with no
  live validator, and the validator comes from the planner you name;
- `max_ticks` (manual clock) or `timeout_s` (external clock), because `run_until` blocks,
  and the wait is bounded.

The reference check runs this example on Geodude and ADA and reports its cost:
- 7 concepts: package, runtime, context, manipulator view, planner, plan, and
  execution;
- 3 setup lines and 3 motion lines;
- each explicit choice above.

Choosing another planner means constructing another adapter and passing it as
`planner=`, with a processor if it returns only a path. Nothing else in the application
changes. [`examples/planner_comparison/`](../examples/planner_comparison/README.md) runs
one application with sscbirrt or with ssompl, OMPL's planners behind the same contract.
Both plan the same request on the same snapshot, and the example compares the runs by
their status, evidence, preparation, and execution.

The adapter depends only on the neutral
`PlanningScene`, never on `MujocoRuntime` or a live context. Without the extra, `import ssrobot.planning` fails with an `ImportError`
naming the missing package; core never imports it, and the dependency gate checks both.

## Who owns what

Motion validity has one answer, from sscbirrt's validator, behind ssrobot's neutral
`MotionValidator` contract ([contracts.md](contracts.md), *Motion validation*). The
planner, its final checks, and compilation all ask the same validator, so the same motion
gets the same answer everywhere. That answer is only as strong as the validator's
policy. `CBiRRTConfig.edge_resolution` is the user's one validation-resolution choice;
its default is 0.05 in the Euclidean norm of raw joint coordinates. Every raw-linear
interval is subdivided so consecutive checked states are at most that far apart, with
both endpoints checked. The guarantee is discrete: nothing is claimed between checked
states. A smaller value can detect finer collisions at the cost of more checks. The
validator does not compute distances and does not adapt the resolution; a clearance is
a request's choice (*Clearance*, below).

Whoever changes the geometry of a motion validates the change:

- **sscbirrt** plans the path, then smooths and times it under the request's effective
  limits (sscbirrt#214). Every shortcut is checked through the boundary it planned in:
  joint limits, the scene's validity, and the path constraint, at samples at most the
  edge resolution apart. `result.path` is the planned path, unchanged;
  `result.trajectory` is the exact timed motion. ssrobot runs no second timing pass.
- **ssrobot** resolves the effective limits, negotiates capabilities, samples the
  trajectory for the runtime, and checks the sampled command as the runtime will run it.
- A planner that returns only a path runs only after an explicitly selected
  path-preserving processor, such as `RestToRestProcessor`, times it.

## Clearance

`PlanningRequest.clearance_m` is the minimum separation the motion keeps from the
environment. It changes which motions are valid, so it belongs to the request: views
take it like any request option (`arm.plan_to_configuration(q, planner=planner,
clearance_m=0.005)`), it is part of the request's fingerprint and of
`constraints_identity`, and so every validation report is bound to it. Every scene made
for a request has its clearance: planning, the planner's validator, `prepare`, execution,
and races. A result or prepared trajectory made at one clearance is refused as
evidence at another (`validation_mismatch`). A skill that wants one clearance for many
stages holds it as configuration and puts it in each request; there is no runtime-wide
default.

What it keeps clear is sscbirrt's clearance (sscbirrt#256):
- **The moving set** is the group's bodies and the objects they hold. **The
  environment** is everything else: the world, fixtures, resting objects, and robot
  bodies the group does not move, such as a robot's fixed base, its table (Geodude's is
  part of its model), or the other arm. Within `clearance_m` of the environment, the
  moving set is in disallowed contact, unless that contact is allowed.
- **Allowed contacts stay allowed:** the description's collision allowances, and each
  attachment's allowed bodies, such as the support a held object is lifted from.
- **The moving set keeps no clearance from itself.** An arm's own links, and a held
  object against the arm holding it, are checked exactly as at 0.
- **A larger authored margin is kept;** a clearance never reduces one.
- **0, the default, counts only touching,** exactly as before clearances existed.

**Cost.** Recording the clearance per request does not mean compiling per request: a
clearance belongs to each planning scene's collision checker, never to the planning
model or its native scene, so one of each serves every clearance (for MuJoCo, see
*Snapshots and planning scenes* in [mujoco.md](mujoco.md)). The recurring cost is the
collision check at that margin, which stays small because sscbirrt does not check
pairs that cannot change (sscbirrt#254): on Geodude's four-can recycling scene, a 5 mm
check of the right arm costs about 1.3x a check at 0.

## The planner

`CBiRRT.capabilities(request)` offers configuration goals always, and pose, offset, and
TSR goals and TSR path constraints only with `kinematics` for the request's
manipulator. It validates position limits, collision, velocity and acceleration limits,
and, with kinematics, TSR path constraints; never effort limits. It returns both a path
and a timed trajectory, and declares `cancellation`: sscbirrt polls `abort`.

A plan lowers the request into sscbirrt:

| ssrobot | sscbirrt |
| --- | --- |
| the group's joints, limits, and continuous joints | the joint space, `CBiRRTConfig.continuous_joints` |
| `start` | the start configuration |
| `ConfigurationGoal` | goal configurations, any one suffices |
| `PoseGoal` | one goal TSR about the pose, bounded by the tolerances on each axis of the pose's frame |
| `OffsetGoal` | a goal TSR at the end of the line, and a path-constraint TSR along it, both in a frame whose x axis is the direction, at the goal's `reference_pose`: the frame's pose at `start` when it names none. The tolerances bound each axis of that frame. The path constraint is planned narrowed by `line_margin_m` (below) |
| `TsrGoal`, `path_constraint` | goal TSRs (any one), constraint TSRs (all) |
| the scene's `native()` checker, or its `is_valid` | the collision checker |
| (the planner's own `config`) | the validation policy: `CBiRRTConfig.edge_resolution`, recorded in every report |
| `timeout_s`, `seed`, `abort` | `CBiRRTConfig.timeout`, the seed, `CBiRRTConfig.abort_fn` |
| `limits.effective_velocity`, `limits.effective_acceleration` | `TrajectoryOptions` limits |

The robot model's forward kinematics of `frame` comes from the bound IK when there is
one, and from the planning scene otherwise. A MuJoCo planning scene's native checker
with ssik kinematics runs on sscbirrt's native backend when ssik's native solver
supports the arm's family (`ssik.cpp.NATIVE_FAMILIES`), as it does for the UR5e and the
JACO2. Other kinematics, or a scene without a native checker, use the Python backend,
and the result's diagnostics give the reasons. The validator reports which backend
answered. Every result made once the request's `CBiRRTConfig` is built, success or
failure, ends with an `sscbirrt.options` diagnostic: each setting as the plan applied
it (its timeout and continuous joints are the request's, and its `membership_tolerance`
at most `CBiRRT.MEMBERSHIP_TOLERANCE`), then `line_margin_m`, with floats written
exactly. `abort_fn` is left out. A request refused before then, such as a
scene of other joints (raised) or a rebase of a result with no path, carries none.

**Path constraints are kept exactly.** sscbirrt counts a configuration as inside a
TSR-induced set when its TSR distance is within the config's `membership_tolerance`,
1e-3 by default, so its own plan and validator accept a motion up to 1 mrad outside a
path constraint. It cannot plan with less: CBiRRT projects new states onto a region's
boundary, and the joint-space edge between two of them bows out of a millimeter-wide
line by about half a millimeter. So `CBiRRT` plans with a tolerance of at most
`CBiRRT.CONSTRAINT_BAND` (1e-3) against each path constraint, an offset goal's line and
the region at its end included, narrowed on each side by `CBiRRT.INSET_BANDS` (2) such
tolerances: one for the states sscbirrt counts as inside, one for the motion between
the states it checks, which leaves the region by up to 0.26 mrad on ADA's constrained
corpus problem. It validates the plan, the command preparation checks, and a rebase
against the original with `CBiRRT.MEMBERSHIP_TOLERANCE` (1e-9): a motion it accepts
keeps the region up to round-off at every state it checks (#338). A constraint with a
bound, narrower than a whole turn, at most twice that inset wide (after an offset line's
margin) leaves nothing to plan in and is refused (`constraint_width`): an offset line
needs a `position_tolerance` over 2 mm, and 3 mm plans the corridor a 1 mm line planned
before. A plan invalid against the original is a `backend_failure` (`invalid_result`).

**Offset lines and their margin.** CBiRRT satisfies a path constraint by projecting
samples onto it, so a planned waypoint often lies exactly on the boundary of the
permitted region. Such a waypoint is valid when the plan is made, but only to numerical
precision. By the time the robot arrives, joints outside the planned group, such as a
passive rail or the links of a gripper, may have moved the constrained frame by a few
micrometres. The same waypoint is then outside the line, and a continuation along it is
refused although nothing meaningful has changed.

The adapter therefore plans an `OffsetGoal`'s line against a narrower copy of it. Each
translation bound of nonzero width is narrowed by `line_margin_m` on each side, while
rotation bounds and zero-width bounds are unchanged. Everything else, including the
validator, `rebase`, and the checks made by a continuation, uses the original line.
Because sscbirrt's own report describes the narrowed problem, a plan made with a margin
is validated again against the original line, and that report becomes its evidence. A
`line_margin` diagnostic records the margin that was used. A margin of at least half the
line's width would leave nothing to plan in and is refused (`line_margin`). A margin of
zero plans against the original line.

The default margin, 25 um, is an error budget derived from Geodude, whose constrained
frame moved by at most 9.6 um between planning and arrival. It is not a property of
every robot. A robot whose passive or out-of-group joints can move the frame farther
needs a margin measured for that robot. The margin is measured from the region's exact
bound, because sstsr's membership test is exact up to round-off and has no tolerance
band outside a region's bounds.

Results map to `PlanStatus`:

| sscbirrt | Status |
| --- | --- |
| a path | `succeeded`, with `path`, `trajectory`, and the backend |
| a path that does not move: one waypoint, or a trajectory with no span | `invalid_input` (`goal_at_start`) |
| a path constraint with a bound at most four planning tolerances wide | `invalid_input` (`constraint_width`) |
| no valid start or goal configuration (`AllStart…`, `AllGoal…`) | `infeasible` |
| `Timeout after …`, `Max iterations …` | `timeout` |
| `Aborted by user …` | `cancelled` |
| `ValueError`, `MotionContractError`, `UnsupportedCapability` | `invalid_input` |
| any other failure | `backend_failure` |

sscbirrt has no status enum, so timeout and abort are read from its failure reason; the
reason is kept verbatim as a diagnostic.

The `TimedTrajectory` copies sscbirrt's pieces and ramps exactly, records each piece's
validation (`planned` or `shortcut`), the request's limits and constraint classes, the
edge resolution, and sscbirrt's backend, law, seed, and stopping rule.

## Kinematics

`SsikKinematics.from_package` builds `ssik.Manipulator.from_mjcf` on the package's
canonical MJCF between the manipulator's `base_frame` and `tool_frame`, so the IK is
exact for the simulated model. It fails with `kinematics_unavailable` for a
non-MJCF model or a chain ssik cannot solve, such as one that is not 6 or 7 joints.

Each plan binds it to the planning scene. The base's world pose and the end effector's
offset from the tool frame are read from the scene at the snapshot, so a lift below the
arm is wherever the snapshot put it. Binding checks that the composed kinematics agree
with the scene's forward kinematics, at the start and 8 seeded configurations, within
1e-6; otherwise it fails with `kinematics_mismatch`.

## Timing a path

`RestToRestProcessor` times a geometric path along its own lines. Each segment follows
one synchronized trapezoid (or triangle) in its path parameter, as fast as the most
limiting joint allows, and comes to rest at every waypoint. It never leaves the path,
so it validates only the velocity and acceleration limits.

## The validator

`CBiRRT.validator(request, scene)` returns an `SscbirrtValidator`: sscbirrt's public
`Validator` for the same planner and constraints as `plan` uses
(`sscbirrt.CBiRRT.validator`), behind ssrobot's `MotionValidator`. It runs no sampling
or constraint check of its own.
- **Identity.** It records sscbirrt's version and backend as the implementation
  (`sscbirrt 3.9.0 native`), the user-selected resolution and mechanism parameters, and
  the request's snapshot, group, and `constraints_identity`. An upstream policy with a
  nonzero ambiguity band is refused rather than silently reduced to this contract.
- **Witnesses.** Contacts come from the planning scene's state query, so they carry
  ssrobot's names.
- **The planner's own reports.** `PlanResult.validation` and `Trajectory.validation`
  are recorded through the same mapping and checked against their subjects. The
  trajectory is validated with its source path as evidence, as sscbirrt timed it along
  that path; the report cites the path (`evidence`), and the trajectory's identity does
  not include it.
- **Faithful mapping.** Before translating an sscbirrt report, the adapter checks it
  field by field. That covers its type, subject kind, interpolation or law, policy,
  interval count, duration, and witness. Anything that disagrees is refused
  (`planner_contract`), never relabelled.

## Executing a plan

`ctx.execute(plan, *, planner, processor=None, source="planner", timeout_ns=None,
guard=None)` is
the normal way to run a plan. It is nonblocking and returns the ordinary `Execution`.
It:
1. prepares the command with `ctx.prepare`, below, which:
   - requires the plan's snapshot to be one this context captured at the scene's
     current revision, failing with `stale_snapshot` otherwise, and the plan's request
     to be the one `build_request` gives from this description and that snapshot:
     robot, description, snapshot and revision, the group's joints, and the start
     (`check_planned_in`, `request_mismatch`);
   - refuses a plan made on a prediction or a projection, which runs only as a
     continuation (`predicted_plan`, `projected_plan`);
   - takes the runtime's `ctx.trajectory_contract`, failing with
     `trajectory_contract_undeclared` if there is none;
   - builds that snapshot's planning scene and `planner.validator(plan.request,
     scene)`, and compiles with `ssrobot.prepare` (see "Compiling a plan");
2. submits the command with the snapshot, as a `GuardedJointTrajectory` with `guard` if
   one is given (see *Guarded trajectories* in [contracts.md](contracts.md)). The trace
   records the `PreparedTrajectory`
   (`compiled`) just before the `submitted` record, whose `Submission.prepared` is its
   fingerprint.

Any refusal comes before anything reaches the runtime. Nothing is replanned, retimed,
or retried.

A plan returned by `ctx.plan` describes a motion, not yet the command that a particular
runtime will execute. Preparation samples the trajectory at the period declared by the
runtime's trajectory contract and validates that command again. The two validations
examine the motion at different points, so a plan that was valid when planned can still
be refused when prepared. A caller that simply executes the plan learns this at
execution (*When a plan is refused*, below). A caller choosing among several plans needs
to learn it while another choice is still available.

`ctx.prepare(plan, *, planner, processor=None)` performs the first step of `execute` by
itself. It applies the same checks and returns the `PreparedTrajectory`, but it submits
nothing, advances no time, and writes nothing to the trace. A plan whose command is not
ready is refused with `execution_unready`, so the caller can reject it and consider
another:

```python
prepared = ctx.prepare(plan, planner=planner)  # compiled and validated, not submitted
execution = ctx.execute(plan, planner=planner)  # reuses the preparation once verified
```

The context keeps each preparation, keyed by the content of the plan, until the scene
changes. Every candidate a race of chains prepares is kept in the
same way. When the plan is prepared again or executed, the context reuses the stored
validation of the command only after confirming that it answers exactly the same
request, source trajectory, trajectory contract, command, and validator. Otherwise the
command is validated again. The remaining readiness checks are always repeated.

## When a plan is refused

A successful plan is not yet a command the runtime will accept. This example, from the
installed wheel with the `mujoco` and `planning` extras, moves the example arm out over
its pedestal and tries to bring it back to the zero configuration:

```python
import ssrobot
import ssrobot.demo
from ssrobot.mujoco import MujocoRuntime
from ssrobot.planning import CBiRRT

package_dir, scene = ssrobot.demo.example_files()
package = ssrobot.load_package(package_dir)
planner = CBiRRT(package.description)
home = package.description.configuration("home").positions


def move(ctx, goal, clearance_m=0.0):
    """Plan to goal and execute the plan, or print why not. A refusal moves nothing."""
    plan = ctx.manipulator().plan_to_configuration(
        goal, planner=planner, velocity_scaling=0.5, clearance_m=clearance_m
    )
    if not plan.succeeded:
        print(goal, clearance_m, plan.status.value, plan.diagnostics[0].code)
        return
    try:
        execution = ctx.execute(plan, planner=planner)
    except ssrobot.ValidationError as e:
        if e.code != "execution_unready":
            raise
        print(goal, clearance_m, e.code, e.message)
        return
    print(goal, clearance_m, ctx.run_until(execution, max_ticks=5_000).state.value)


with ssrobot.RobotContext(package.description, MujocoRuntime(package, scene=scene)) as ctx:
    move(ctx, (-0.6, -0.4, 0.0))
    move(ctx, (0.0, 0.0, 0.0))
    move(ctx, (0.0, 0.0, 0.0), clearance_m=0.005)
    move(ctx, home, clearance_m=0.005)
```

It prints, on macOS arm64:

```text
(-0.6, -0.4, 0.0) 0.0 succeeded
(0.0, 0.0, 0.0) 0.0 execution_unready compiled_motion: the command as executed: collision at segment 308 at 1 (left_finger/box -0.56 mm)
(0.0, 0.0, 0.0) 0.005 infeasible all_goal_configurations_in_collision
(0.5, -1.0, 0.25) 0.005 succeeded
```

The first motion runs. The second plan succeeds, but `execute` refuses it with
`execution_unready` before submitting anything, and the robot stays where it is. The
message names each failed check (the table in *Compiling a plan*, below):

- `compiled_motion` is the check that failed. The planner's validator found the plan's
  trajectory valid. The command compiled from it, sampled at the runtime's period and
  run as straight lines between the samples, passes slightly closer to the box, so the
  same validator finds a collision in it.
- `segment 308 at 1` is where: the end of the command's segment 308, which runs from
  waypoint 308 to waypoint 309.
- `left_finger/box -0.56 mm` is the contact, between the left finger and the box, and
  its signed distance: negative is penetration.

The segment and depth depend on the platform's floating point (on Linux x86-64, segment
306 and -0.16 mm); the outcomes, the failed check, and the contact do not.

A contact this shallow says the motion passes the box with no margin. Repeating the
request gives the same plan and the same refusal, so the response is a new request.
Replanning under a clearance (*Clearance*, above) asks for motions that keep that
distance from the box. Here it shows that the zero configuration itself is within 5 mm
of the box: the plan is `infeasible`, and its diagnostic says that every goal
configuration is in collision. A goal known to be clear, such as the package's `home`
configuration where the session started, gives a plan whose command passes at the same
5 mm clearance, and it runs.

`ctx.prepare` gives the same refusal without executing, for a caller that wants to
choose among plans first. CI runs this example from the installed wheel.

## Racing: chains

A race plans several candidates at once in one state and selects one,
deterministically. A candidate is a **chain**: a prefix of motions, such as a pregrasp,
then the approach from where it ends, then a lift holding the object. Racing the whole
prefix keeps a candidate from winning on a short first motion when a later one is
infeasible. A single motion is a one-stage chain. `ctx.start_chains(chains, *, snapshot,
workers=1, cancel_lower=True, abort=None)` starts the race, and the caller advances it.
`ctx.plan_portfolio` is the blocking race of planners at one request (see *Planner
portfolios*).

**Chains.**
- **A `Chain`** is a label, a priority, its `stages`, and the `seeds` of its first stage,
  one attempt at the whole chain each, in order of preference. At most 32 seeds run in
  one race.
- **A `Stage`** is a name and `build(previous) -> StageRequest`, which runs on the
  context's thread. `previous` is the `StageResult` of the stage before it, `None` for the
  first.
- **A later stage's own `seeds`** retry only that stage, from the same `previous`. Its
  request is built once, and tried with each seed in order; the first valid try is the
  stage's. When every try fails, the attempt fails, and the chain's next seed plans the
  prefix again. `None`, the default, plans the request's own seed once. The first stage
  has none of its own, since its seeds are the chain's. A transfer, say, can be retried
  from one validated pregrasp, approach and lift, without planning them again.
- **`retry_prefix`**, on a later stage, defaults to `True`: once the stage has failed
  every try it may make, the chain's next seed may plan the prefix again, and a later
  prefix may rescue the chain. `False` is the caller's assertion that another prefix is
  not worth exploring. It trades completeness for bounded work: exactly one prefix and
  that stage's tries run, and the chain fails there. The first stage is the prefix, so
  it may not be `False`.
- **`accept`**, optional on any stage: given a try's valid `StageResult`, it returns why
  the caller rejects the try, a non-empty string, or `None` to keep it.
  - It is for a check the planner cannot make, such as whether a hand can open where a
    carry ends, so the race selects only what the caller would go on to run.
  - It runs on the context's thread, once the try is valid and before the next stage is
    built, and never while the run closes. A valid try it has not kept by then is
    rejected: `the run closed before its accept ran`.
  - A rejected try is `rejected`, with the reason as its detail. It costs nothing, and
    is tried again like a failed one: the stage's next seed, and then the prefix's, as
    `retry_prefix` allows.
  - Any other return is refused (`invalid_accept`). An exception it raises propagates,
    the try left to be taken again, so the report stays consistent. A non-callable
    `accept` is refused when the run starts (`wrong_type`).
- **A `StageRequest`** names the state the stage plans in, the request built in it, the
  planner, and an optional processor that times a path-only result. The request must
  have been built in that state.
- **A chain is contiguous.** The first stage plans in the run's own state: the snapshot
  or prediction it started from. Every later stage plans in the previous stage's
  `StageResult.projection`, exactly. With `attachments`, it plans in that projection's
  state with exactly those attachments instead (`SceneSnapshot.with_attachments`), such
  as an object held as a grasp would hold it, and nothing else changed. Any other state
  is refused (`disconnected_stage`). Each stage records the projected state it was built
  from, so the report shows the linkage.
- **A `StageResult`** carries the validated plan, the state it was planned in, and its
  `PlanProjection`, on which the next stage may plan. A projection confers no validity.

**The engine.** Every stage is negotiated, then planned in its own planning scene, built
on the context's thread, on at most `workers` threads. A planner object plans one stage
at a time, so it need not be thread-safe, and a planner shared by chains plans nothing
while it validates another's stage. Different planner objects, including several
instances of one adapter, do plan at the same time on different workers. Whatever their
backend keeps for the whole process, such as a global random seed, a log level, or a
library that is not reentrant, is shared between them. Its adapter must serialize that
use, or one plan's result depends on what else was planning
([planner-adapters.md](planner-adapters.md#the-protocol)). Every stage plans with its own planner's budget,
whatever the number of workers: workers change latency, never which stages are planned.
Stages are handed to the pool highest chain priority first, then in declaration order,
and a new one starts only after every finished one has been validated.
- **Validation and candidates.** Every successful stage is validated again by its own
  planner's validator, on a fresh scene of its state and clearance, as it would execute:
  its trajectory, or its path timed once by its processor. Processors need not be
  thread-safe either: a shared processor processes one path at a time.
  - Each stage runs on a worker in two phases: it plans, then it is validated. The
    context builds the fresh scene once planning succeeds; the worker, which touches
    neither the context nor the runtime, processes, validates and checks. Nothing uses a
    result before its validation; the context keeps stepping meanwhile.
  - The fresh report must come from that validator, bound to the request, and be about
    exactly that motion with its path as evidence (`check_bound`, `check_validation`).
  - A motion that fails is `invalid`, whatever the planner reported.
  - A valid motion is then prepared for the runtime's trajectory contract on the same
    worker, exactly as `ctx.prepare` would prepare it, with the same validator,
    clearance, and resolution. If the command is refused, the stage is `invalid`. Its
    detail is the refusal and its validation is the command's report, so the next seed,
    candidate, or arm can be selected before anything executes. A runtime without a
    trajectory contract executes nothing, and there a candidate is validated only as
    planned.
  - The context keeps the prepared command as evidence, and `execute` reuses it as
    described in "Executing a plan". A continuation's rebased motion is a different
    motion and is always prepared again.
  - An expected error from the planner, the processor, the validator, or the binding
    checks fails only that stage (`failed`); any other exception propagates, after every
    stage has stopped.
- **Cancellation by priority** (`cancel_lower`). Once a chain's choice is made, chains of
  a *strictly lower* priority stop: a stage not yet started never starts
  (`not_started`); a running one is told to stop through its `abort` (`canceled`), and
  whatever it returns is not validated. Chains of an *equal* priority always finish,
  since they could still win on cost.
- **Abort.** `abort` stops the run: stages not started are `not_started` (detail
  `aborted`), running planners receive the abort signal through `Planner.plan`'s
  `abort`, and the report's `stopped` is `aborted`. A planner that declares
  `cancellation` polls it and stops; one that does not may run to its own end. Python
  cannot safely stop a planner that does not poll. Once the run has stopped, nothing becomes
  valid: a result that arrives after the stop, or a validation running at the stop, is
  not used.

**The passive run.** `ctx.start_chains` builds every first stage, and its scene, at once,
and leaves the planning to the caller, so the context can keep stepping a running motion
meanwhile. It returns a `ChainsRun`:
- `advance()` never waits. It starts stages on free workers, checks `abort`, starts the
  validation of every stage that has planned, on a worker, takes every validation that
  has ended, and builds the next stage of each attempt from each validated one. It
  returns True once the run is `done`.
- `planning` holds the plans and validations running now, as opaque futures
  (`Future[Any]`) for a caller that only waits on them. Until the run is done, it is
  never empty after `advance()`: a driver can rely on that to decide whether the runtime
  may step (#211).
- `cancel()` stops the run (`aborted`); `close()` cancels an unfinished run, waits for
  its planners, and releases its scenes. Both may be called again.
- `result` is the `Chains` once the run is done.

**Selection is two-level:**
1. Each chain's choice is its first seed, in declared order, whose stages are all valid.
   Its cost is the sum of that attempt's validated stage durations. A seed is attempted
   only once every earlier seed of the chain has failed, so the report lists the
   attempts made, and no later seed is planned; failed seeds stay in the report and cost
   nothing. A stage's failed tries cost nothing either: only its valid try counts.
2. Across chains: the highest priority, then the lowest cost, then declaration order.

`Chains.selected` gives the selected chain, its chosen attempt, and that attempt's stage
results. Execute a stage's plan with `ctx.execute(plan, planner=...)`: it is already
timed, so no processor runs again.

**The `ChainsReport`** (version 3, which adds the `rejected` outcome) records every attempt and every try of every stage it
reached, with each try's `trial` and own `seed`, and each chain's `seeds`, `stage_seeds`
and `retry_prefix`, with no wall-clock time. Each stage has fingerprints of its state,
the projection it was built from and its own projection, and of its request, result and
validation. Decoding checks the report:
- every first stage is the run's state;
- every later stage is built from the previous stage's projection;
- a stage's tries plan its own seeds in order, another only after a failed, invalid, or
  rejected one, a rejected try naming why, and, unless the run was aborted, a failed stage tried every seed it has;
- no seed follows the first feasible one, nor an attempt that failed where the prefix is
  not retried;
- unless the run was aborted, a chain without a choice tried every seed. The exceptions
  are a stage that does not retry the prefix, and a higher priority's choice that
  stopped the chain;
- an attempt is feasible exactly when every stage of its chain is valid;
- each chain's choice is its first feasible seed;
- the selection follows the rule.

**Determinism:** the selection and the selected chain's evidence are deterministic.
Whether stopped work never started or was stopped while running depends on scheduling,
and isn't part of the claim.

## Planner portfolios

`ctx.plan_portfolio(request, *, snapshot, planners, seeds=None, processor=None,
workers=1, abort=None)` plans one request with each of several planners, each in its own
scene of `snapshot`, the snapshot `request` was built in, and selects one. It is a race
of one-stage chains, one per planner, in order, advanced until every planner has ended,
so it returns `Chains` and its report is the `ChainsReport`. Each planner plans the
request's seed, or, with `seeds`, its own; `processor` times a path-only result. With no
priorities, the selection is the shortest valid motion, then the earliest planner. The
selected plan, `result.selected[2][0].plan`, executes with
`planners[result.report.selected]`.

## Interleaving planning and execution

<picture>
  <source media="(max-width: 600px)" srcset="figures/interleaved-planning-narrow.svg">
  <img alt="Motion A executes on the live context while a worker plans motion B from A's projected result. At the measured arrival, the context either checks, rebases, validates, and executes B or refuses it and replans from reality." src="figures/interleaved-planning.svg">
</picture>

*Planning may overlap execution, but a speculative plan acquires no authority until
the live context checks its particular source execution and measured arrival.*

A robot running a sequence of motions can plan motion k+1 while motion k runs, and execute
it when the robot arrives. Three pieces make that safe:

1. **A prediction.** `ctx.predict(execution)` returns a `PredictedSnapshot`: the state
   expected if `execution` succeeds and every assumption it records holds. It is a type
   of its own, never a captured snapshot. Its provenance records:
   - the captured snapshot it extends (`base`, `base_revision`);
   - the source execution and its command;
   - the joints the command moves (`moved`), set to its last waypoint in the predicted
     state;
   - held objects that move with the hand (`held`). Only attachments still `held` are
     carried; one the runtime reports has left the grasp is a free object, where it is;
   - free objects whose pose it makes no claim about (`unsettled`, from
     `ctx.predict(execution, unsettled=...)`), such as one just released and still
     falling. They stay at their captured pose for planning and aren't compared on
     arrival; the continuation is still validated whole in the actual scene;
   - held objects expected to be released after the source and before the plan runs
     (`releases`, from `ctx.predict(execution, releases=...)`), such as a can dropped
     where the motion ends, each with the pose the caller expects it to rest at. In the
     predicted state the objects are detached and at those poses, for planning only,
     and on arrival each must be detached; their poses aren't compared. With registered
     object poses, each must also be unknown on arrival;
   - with registered object poses, held objects expected to be released and then removed
     from the scene after the source and before the plan runs (`removals`, from
     `ctx.predict(execution, removals=...)`), such as a can an application assumes has
     landed where it was dropped. In the predicted state each is removed, and on arrival
     each must be. Releases and removals are the only scene changes a prediction may
     expect: with either, the scene is compared by content rather than by revision, with
     nothing else changed. Any other scene change between the prediction and the
     continuation, such as an attachment's allow set changed with
     `ctx.set_attachment_allowances`, refuses the continuation;
   - joints the motion doesn't move, set to the positions the caller expects when the
     plan runs (`expected`, from `ctx.predict(execution, joints=...)`), such as a
     gripper's, opened by a release; for planning only;
   - the world identity, and its `lineage`.

   Its stamp is when the source should end: when the runtime accepted it, plus its
   duration.

   Only a joint trajectory submitted with a snapshot captured at the current revision is
   predictable. A trajectory guarded by a `WrenchGuard` or an `EffortGuard` stops where
   it meets contact, which isn't known in advance (`unpredictable_command`). One guarded by an
   `OpeningGuard` is predicted to complete, since its guard triggering is a fault: if it
   triggers, the source has not succeeded as predicted, and neither `predict` nor a
   continuation accepts it (`source_not_succeeded`). A prediction extends a captured
   snapshot by one motion. In a scene with articulated objects, `predict` and
   `ctx.project` refuse (`prediction_unsupported`). The predicted state would keep them at
   their captured joint positions although the motion may move them. Revalidation of the
   continuation keeps it collision-free, but not a goal based on where they were.
2. **Planning on it.** `ctx.plan`, the manipulator views and `ctx.plan_async` accept a
   `PredictedSnapshot` and plan in its predicted state. `ctx.plan_async` negotiates and
   builds the planning scene on the context's thread, then runs only `planner.plan` and
   the check of its result on a worker, so the context may keep stepping. Its result is
   exactly what `ctx.plan` would return. Ordinary execution refuses a plan made on a
   prediction (`predicted_plan`).
3. **A continuation.** `ctx.continuation(plan, planner=..., prediction=...)` binds the
   plan to its prediction and the planner that made it.
   `ctx.execute_continuation(continuation, *, rest, arrival_tolerance=None,
   object_tolerance_m=0.005, object_tolerance_rad=0.05, source="planner", timeout_ns=None,
   guard=None)`
   then:
   1. refuses a tolerance that isn't a finite number >= 0 (`non_finite`, `out_of_limits`),
      and a `rest` that isn't a `RestResult` this context decided (`wrong_type`,
      `unknown_rest`), before anything is compared. `arrival_tolerance` defaults to the runtime's declared
      `TrajectoryContract.goal_tolerance`, what a source's success already guarantees; a
      runtime that declares none needs one passed (`undeclared_tolerance`);
   2. captures the actual state;
   3. checks, in order:
      - the source execution succeeded (`source_not_succeeded`);
      - a confirmed joint-position channel covers the plan's joints
        (`rest_unobservable`);
      - `rest`, the result of a `JointRest` watch (see *Rest watches* in
        [contracts.md](contracts.md)), shows the plan's joints at rest on readings that
        reach the arrival: it is `at_rest`, it judged every one of the plan's joints, and
        its window ends no earlier than the arrival snapshot (`not_at_rest` otherwise).
        One reading can't tell a stopped arm from one passing through zero velocity, so
        the caller watches the arrival over the criteria's dwell, then continues on the
        tick the watch ends. A deadline, a stale or missing channel, or a window that
        ended before the arrival is never rest;
      - each joint is within `arrival_tolerance` of the plan's start, a continuous joint
        the short way round (`arrival_out_of_tolerance`);
      - the scene changed only as predicted: the same revision, or, with expected releases
        or removals, a later one; the predicted attachments and the same
        fixtures; with registered object poses, every object in the state the prediction
        expects (an `object_state` discrepancy), so a removal or a registration nothing predicted
        is refused; and every free object within `object_tolerance_m` of its predicted position and
        `object_tolerance_rad` of its predicted orientation
        (`unpredicted_scene_change`). Articulated objects are not compared;
      - with registered object poses, no object's pose is unknown: one released as
        predicted, but neither registered again nor removed, leaves nothing to validate
        the plan around (`continuation_invalid`);
      - for a constrained motion, the actual start satisfies its path constraint
        (`arrival_off_constraint`). An `OffsetGoal` keeps the line the plan was made on:
        its `reference_pose`, when it names none, is the frame's pose at the plan's own
        start, in the state the plan was made in (its prediction, or the projection it
        was bound through), so joints outside its group, such as a lift or a base, are as
        planned; not where the robot arrived. An explicit one is kept. The rebased request
        starts at the measured state and carries that goal, so one constraint governs
        the whole rebased motion, the measured start and any bridge included. The start
        is checked by the planner's validator for that request, whose identity must be
        bound to it (`check_bound`) and whose report must be about that state
        (`check_validation`); only a path-constraint failure refuses here;
   3. asks the plan's planner to rebase it onto the actual state:
      `planner.rebase(plan, request, scene)`, declared by the `RebasingPlanner`
      protocol. A planner that is not one is refused (`rebase_unsupported`), and an
      expected failure is `rebase_failed`. ssrobot core never splices trajectories;
   4. compiles the rebased motion with `prepare`, validating it whole under the plan's
      validation policy in a fresh scene of the actual state, not the one the planner
      rebased in (`continuation_invalid`);
   5. submits it with the actual snapshot, guarded by `guard` if one is given, as
      `execute` does.

   A refusal submits nothing. `ContinuationResult.report`, a `ContinuationReport`, is the
   evidence either way (`ContinuationReport` version 7): the predicted and actual
   starts, every tolerance, every discrepancy, the `RestResult` it was given, the
   planner's account of its rebase, and the fingerprints of the rebased plan and compiled
   command. A `Discrepancy` names what differs as a `DiscrepancyKind` (`joint`,
   `revision`, `attachments`, `fixtures`, `object_position`, `object_rotation`,
   `object_state`) and, for a joint or an object, its `subject`, so a caller branches on
   fields, never on text.

**Planning on a plan's end.** A feasibility check plans the next motion from where a
motion not yet run would end, and that check plan can be kept:
- `ctx.project(plan, snapshot=basis)` returns a `PlanProjection`: `basis` with the plan's
  joints where the command `execute` would compile ends, and held objects carried. It is a
  planning state, not a prediction. It keeps `basis`'s stamp, is never accepted or timed,
  and confers no validity.
- Plan the next motion on it, as on any snapshot: with `ctx.plan` or `ctx.plan_async`, or
  through a manipulator or base view (`snapshot=projection`).
- Once the plan runs, `ctx.continuation(next_plan, planner=..., projection=..., source=
  execution)` binds the next plan to that particular execution. It refuses each case with
  its own code:
  - `source` is neither an execution of exactly the projected plan, submitted by
    `execute` with its snapshot, nor a continuation of it, submitted by
    `execute_continuation` from the prediction it was made on. Examples are another plan,
    a replanned one, or a continuation of another plan (`unprojected_source`);
  - the next plan wasn't made on the projection (`snapshot_mismatch`);
  - the projection isn't this context's, or was changed (`unknown_projection`).
- The binding is per execution, not by content. The context records what each execution
  ran, and keeps each projection by its plan as well as its state: two plans that end in
  the same state each keep their own projection.
- The continuation is then an ordinary one, over `ctx.predict(source)`. Like `predict`,
  binding takes `unsettled`: free objects the prediction makes no claim about, such as
  one just dropped. For an `execute` source, the projection must equal that state but
  for its stamp (`projection_mismatch`).
- **A continued source** was rebased onto the actual state, so it is not the projected
  plan itself, only an occurrence of it with the same end. Binding checks that end
  instead (`projection_mismatch` otherwise):
  - its submitted motion ends at the projected joints, a continuous joint modulo a turn;
  - it holds the same attachments;
  - its held objects are where the projection carries them, within the object
    tolerances it was accepted under.

  The rest of the scene is the actual one. A rebase that moved the end is refused.
- `execute_continuation` checks and rebases the bound plan as any other: rest, arrival,
  scene, rebase, and fresh-scene validation. Every hop returns to an actual snapshot.

**sscbirrt's rebase** keeps the planned path exactly, apart from whole turns of a
continuous joint: the path is moved to the turn nearest the actual start, which describes
the same motion. When the actual start differs from the path's first waypoint, a straight
bridge from the actual start is placed in front of it. The bridge is validated first, so
a blocked bridge fails as `rebase_failed` with its own witness. The whole path is then
timed again by sscbirrt's `CBiRRT.time_path`, which validates it with the validator and
clearance that `plan` uses and shortcuts it as `plan`'s trajectories are shortcut
(`geometry="shortcut"`). A path that sscbirrt refuses to time (`InvalidPath`) is also
`rebase_failed`. Any other exception indicates a defect and propagates. The result is
validated as `plan`'s results are, and its `rebase` diagnostic gives the bridge's length
and the old and new durations.

## Compiling a plan

`ssrobot.prepare(result, scene, *, validator, description, contract, processor=None,
tolerance=1e-3, prior=None)` is the compilation `ctx.execute` uses, available offline
with explicit inputs; it gives the same `PreparedTrajectory` for the same inputs. It is
core and depends only on the neutral contracts. It refuses anything but a `PlanResult`
(`wrong_type`), a request not built from `description` and the scene's snapshot
(`request_mismatch`), and a validator bound to another snapshot, group, constraints, or
goal than the request (`validation_mismatch`). Then it works as follows:
- **Source evidence.** It checks that the plan's reports come from `validator`, about
  exactly the plan's path and trajectory. A path-only result needs `processor`, and
  fails with `untimed_result` without one. The processed trajectory is then validated by
  the same validator.
- **Compiling.** It samples the trajectory every `contract.period_ns`
  (`TimedTrajectory.sample`), where `contract` is the runtime's `TrajectoryContract`,
  usually `ctx.trajectory_contract`. The runtime executes the command as straight lines
  between those samples (the contract's `linear` interpolation), which is a
  new motion, so the same validator validates the command as a linear path
  (`compiled_validation`). `geometry_preserved` is true only if the command traces
  exactly the source path's curve (`traces`). That means the same endpoints, every
  corner a command waypoint, and every command waypoint on the path in order, within
  1e-9. A one-segment path stopped at rest compiles to the same line; a shortcut does
  not.
- **Reusing earlier evidence.** `prior` is an earlier `PreparedTrajectory` for the same
  plan. When its request, source trajectory, contract, command, and validator identity
  all match, and its report is bound to exactly this command, its validation of the
  command is reused rather than repeated. Evidence that does not match is ignored, and
  the command is validated again. A value that is not a `PreparedTrajectory` is refused
  (`wrong_type`). The remaining checks always run.

The checks:

| Check | Passes when |
| --- | --- |
| `source_motion` | the validator's report on the source trajectory is valid |
| `compiled_motion` | its report on the command, as executed, is valid; otherwise the witness and its contacts are named |
| `description_limits` | `check_command` accepts the command: joint order, position limits, and the description's velocity and acceleration limits |
| `effective_rates` | every step and waypoint is within the request's effective limits |
| `start` | the first waypoint is the request's start, within 1e-9 |
| `goal` | the validator's `goal_distance` of the last waypoint is within `tolerance`: from a goal configuration (continuous joints modulo a turn), or a goal TSR, as planning lowered the goal |

Every failed check is named in one `execution_unready` error. A successful
`PreparedTrajectory` records the request, the source trajectory's identity and law, the
`TrajectoryContract` it was compiled for, the command, every check, both reports, and
`geometry_preserved`. Offline, submit its command with the snapshot it was planned in.

## Checking a planner adapter

[Writing a planner adapter](planner-adapters.md) walks through an adapter from request to
prepared result and through reading the kit's report; this section specifies the kit.

A planner adapter is correct when what it returns means what the contract says,
whatever algorithm produced it. `ssrobot.planner_conformance` checks that for any
adapter, in a world whose geometry it states itself: ssrobot's `ur5_like` example arm,
mounted on a table beside a pillar. The world's forward kinematics are UR5's
Denavit-Hartenberg parameters, mounted as the package mounts the arm, and its collision
geometry is spheres along each link and two boxes, with closed-form signed distances
(`ssrobot.planner_conformance.world`). `AnalyticPlanningScene` is a `PlanningScene` over
that world with no native checker, so an adapter plans through `is_valid` and
`forward_kinematics`. The kit needs neither MuJoCo nor a collision library, and every
verdict comes from this world, never from the adapter's own validator. Two cases plan
for a variant of the package that the kit writes for the run: one with `wrist_3`
continuous, and one that allows `forearm_link` and `left_finger` to touch.

```sh
python -m ssrobot.planner_conformance --adapter sscbirrt --out DIR
python -m ssrobot.planner_conformance --adapter my_adapter:make --processor rest_to_rest --out DIR
```

`--adapter` names a factory, `make(package, manipulator) -> Planner`, as
`module:attribute`. The factory is called for the reference package, and again for
each variant. The report's `adapter` is `--adapter` exactly as given, so a factory
defined in a private module and exported publicly is recorded by its public path. From
Python, `run_planner_conformance` records the factory's own `module:qualified name`. `sscbirrt`, recorded in the report by that name, is
`CBiRRT.from_package` with the `mujoco` extra installed: ssik builds its kinematics from
the MJCF through MuJoCo. Without MuJoCo it is `CBiRRT` for configuration goals alone,
and the pose, offset, TSR, and path-constraint checks are `not_applicable`, naming
`ssrobot[mujoco,planning]`. The kit itself never imports MuJoCo. `--processor` selects the
`TrajectoryProcessor` that times an adapter's geometric paths, as `module:attribute`
called with no arguments; `rest_to_rest` is `RestToRestProcessor`. Both named ones need
the `planning` extra. The kit writes `DIR/planner-conformance-report.json`, a
`PlannerConformanceReport`, and exits 0 when no check failed. `--check DIR` regenerates
the report twice and requires the same outcomes as the one in `DIR`, none failed, the
same adapter, robot, and world, and the two regenerations byte-identical. The reports for
sscbirrt, with MuJoCo, and for the example adapter are committed under
[`conformance/planner/`](../conformance/README.md#planner-adapters), and CI and the
release workflow verify both from the built wheels. From Python,
`run_planner_conformance(make, processor=None, unavailable=None)` returns the report;
`unavailable` says why the adapter, as built, declares less than it can, and is added to
the details of the checks it does not declare.

Every request asks for a 20 mm clearance. A request that should succeed has a 10 s
budget (`TIMEOUT_S`), generous so that a correct planner is never judged on its speed.
The `timeout` check's budget is 1 ms (`TIGHT_TIMEOUT_S`). Each check's seed is in
`SEEDS`; these constants are attributes of `ssrobot.planner_conformance`.

The oracle samples each straight segment of a path, and of a compiled command, from
`a` to `b` at `n = max(1, ceil(max_j |b_j - a_j| / STEP))` equal steps, both ends
included, where `STEP` is 0.01 rad. It samples a trajectory at `n + 1` evenly spaced
times, with `n = max(1, ceil(duration / dt))` and `dt = STEP / max(effective
velocity)`, so that no joint moves more than `STEP` between samples. A validator that
checks the same states sees what the oracle sees. The checks:

| Check | Passes when |
| --- | --- |
| `capabilities` | the adapter declares configuration goals, and a configuration request negotiates, with the processor if one is selected |
| `configuration_goal` | a plan to a goal beside the pillar succeeds, and its path and trajectory end within 1e-3 rad of the goal |
| `position_limits` | every sampled state of that plan is within the position limits; the goal is 0.083 rad inside one |
| `clearance` | every sampled state of that plan keeps the clearance from the table and the pillar, and the arm's links clear of each other |
| `clearance_goal` | a goal that is free, but 8.8 mm from the pillar, is `infeasible`, with no motion |
| `infeasible_goal` | a goal in the pillar is `infeasible`, with no motion |
| `timeout` | a query no straight line solves, with a 1 ms budget, ends `timeout` with no motion, or succeeds within it with a valid motion |
| `cancellation` | the adapter declares `cancellation`, and with `abort` always true, planning ends `cancelled`, with no motion; `not_applicable` when it does not declare it |
| `invalid_motion` | the adapter's validator refuses a path through the pillar with a collision witness, a state in the pillar, and a state inside the clearance; accepts the free goal; and answers `goal_distance` as the largest joint gap |
| `result_contract` | a success is a `PlanResult` that answers exactly its request and decodes from its wire form unchanged |
| `provenance` | the result names the planner, and every validation report comes from the validator `Planner.validator` answers, bound to the request |
| `determinism` | two plans of one request, in two scenes of one snapshot, are equal |
| `preparation` | `prepare` compiles a plan for 8 ms linear waypoints, timed by the processor if the adapter returns only a path, and the command is within the limits and the clearance and ends at the goal |
| `continuous_joint` | with `wrist_3` continuous, a goal with it at -1 - 2 pi = -7.28 rad, outside [-pi, pi] and past its revolute range, succeeds: neither refused nor clamped. The motion ends at the goal modulo a turn of that joint, and every sampled state, in raw joint values, is clear |
| `allowed_contact` | with `forearm_link` and `left_finger` allowed to touch, a goal where the finger is 13 mm into the forearm succeeds, and every sampled state is clear but for that pair; without the allowance the same goal is `infeasible`, with no motion |
| `pose_goal` | a pose goal for `tcp` beside the pillar succeeds, and the motion ends within 5 mm along and 0.05 rad about each axis of the goal pose's frame |
| `offset_goal` | a 10 cm move of `tcp` straight up succeeds, and every sampled pose stays within 5 mm of the line across it and 0.05 rad of the start's orientation about each world axis, and ends within 5 mm of the line's end |
| `tsr_goal` | a goal region for `tcp` (a 1 cm box, 0.05 rad in roll and pitch, any yaw) succeeds, and the motion ends inside it |
| `path_constraint` | a configuration goal with `tcp` held pointing down within 0.05 rad in roll and pitch succeeds, and every sampled pose keeps to it |

Each region is judged by its definition (`Tsr`): the pose is `origin @ T_w @ offset`, and
`T_w`'s translation and roll, pitch, and yaw about fixed axes are within the bounds. A
pose goal's tolerances bound each axis of the goal pose's frame, as its TSR's bounds
do. A pose may be outside a region by 1e-3, in m or rad, the goal tolerance `prepare`
allows. The checks after `preparation` are `not_applicable` unless the adapter, with
the processor, negotiates their requests.

A check whose capability the adapter does not declare is `not_applicable` and names the
capability; it is never passed. A failure says what was observed: the state, the pair,
and the distance; the status and the planner's diagnostic; or the refusal code. Each
case plans with its own request seed (`SEEDS`), and the report holds no wall-clock
values, so a deterministic adapter gives byte-identical reports.

The kit judges the motion, not the adapter's validation policy. A discrete validator
guarantees nothing between the states it checks, so a motion that dips inside the
clearance between them fails `clearance` though the adapter's own report is valid. The
queries leave room: the straight line to the goal keeps 29 mm from the pillar.

[`examples/planner_adapter/`](../examples/planner_adapter/planner_adapter.py), installable
as its own distribution, is a complete adapter in one module: the straight joint-space line to a configuration goal,
with its own validator. It declares only configuration goals and geometric paths, and
not cancellation, so it runs with `--processor rest_to_rest`, passes every other
configuration check, the continuous joint and the allowed contact included, and is
`not_applicable` for cancellation, the other goal kinds, and path constraints.

## Evidence

| Artifact | Shows |
| --- | --- |
| `artifacts/test_sscbirrt_plans_a_carry_that_executes/` | The example arm holds the box from `pedestal.xml`. A lift and a carry are each planned natively by `plan_to_configuration` at half speed and half acceleration, and run with `ctx.execute`. Their results, which carry their requests and the planner's own path and trajectory reports, and their compiled commands (the trace's `compiled` records) are written. Each compiled artifact equals offline `prepare` of the same inputs; the submission names its fingerprint and the snapshot; its contract is the runtime's. The validator's public calls give the same reports, and the command is exactly the sampled planner trajectory, with `geometry_preserved` false and every check passing. Both execute, the box stays held with no violation; after a detach, the carry is refused with `stale_snapshot` and nothing submitted. A second run is byte-identical. |
| `artifacts/test_execute_refuses_requests_this_context_did_not_build/forgeries.json` | Plans whose embedded request was altered after planning (another robot, description, revision, start, or goal), executed against this context's own snapshot, and `prepare` given a non-plan, another goal's validator, or another robot's request: each refusal code, that nothing was submitted, and that the genuine plan still succeeds. A second run is byte-identical. |
| `artifacts/test_a_portfolio_selects_deterministically_from_isolated_planners/` | The example arm's pedestal swing planned by `ctx.plan_portfolio`, a race of one-stage chains, one per planner: three sscbirrt seeds, one that corrupts its own planning scene, one refused at negotiation, a path-only planner timed by a counting processor, and one whose validator misreports. The corrupt motion is invalid on a fresh scene, the refused and misreporting planners fail on their own, the shortest valid motion is selected and executes exactly, and the path-only path was timed once. The live context is untouched, and the report is byte-identical with one worker and with three (`portfolio.json`, `isolation.json`). |
| `artifacts/test_a_candidate_whose_command_is_refused_is_never_selected/compiled_refusal.json` | A command refused at selection (#207). The preferred right arm's validator finds its planned trajectory valid, and its compiled command in collision, as two discrete checks that sample a motion at different points can. The right arm is `invalid`, its detail the command's witness, and the left arm is selected. Executing it validates no command: it reuses the race's validation, after verifying it. `prepare`, given evidence for another contract, validates the command again; given the exact evidence, it validates nothing. |
| `artifacts/test_stages_are_validated_on_workers_while_the_robot_moves/worker_validation.json` | Validation on workers (#202). Each arm's one-stage chain has a validator slowed by 0.2 s. A passive run validates both on `ssrobot-race` workers while the context steps a motion, selecting as the blocking run does. A planner shared by two chains never plans while it validates, and a chain stopped while its stage is validated is canceled, its validation unused. |
| `artifacts/test_a_race_plans_passively_while_the_robot_moves/passive.json` | A passive run (#191). While the left arm executes a motion, the context steps every tick and advances `ctx.start_chains`; the selection is the blocking run's. A run of planners that only wait for the abort signal, cancelled and closed twice each, ends `aborted`, with no `ssrobot-race` worker left running. |
| `artifacts/test_chains_race_staged_prefixes_and_select_deterministically/chains.json` | Chains (#192) on the colliding two-arm robot: each arm reaches a first configuration, then moves onward to a second, planned on the reach's projection. A cube stands on the right arm's direct way onward, and the onward planner lies for given seeds: it plans in a twin world without the cube, and its result is well formed but collides here. At equal priority, the right's seed 0 reaches but its onward motion is invalid on a fresh scene, and seed 1 is its first feasible seed. Its cost is seed 1's stages alone, shorter than the left's chain, so the right is selected on seed 1, with seed 2 stopped. One worker and two give the same selection and selected evidence. With the liar preferred and lying on every seed, it is never feasible, and the left is selected. With the right preferred but its onward stage planned from the start instead of the reach's projection, that stage is refused on every seed (`disconnected_stage`), and the left is selected. With the onward stage's `accept` rejecting seed 5, that valid try is `rejected` with its reason, at no cost, and seed 6 is tried from the same reach and selected; rejecting every try, the right is never feasible on any of its three seeds, and the left is selected. Every stage records the projected state it was built from: the previous stage's own. A second run is byte-identical. |
| `artifacts/test_a_chains_report_cannot_claim_an_impossible_outcome/refusals.json` | Forged `ChainsReport`s refused: a selection not by the rule, a choice that is not the first feasible seed, a cost that counts a failed seed, an attempt called feasible without every stage, a feasible seed hidden as infeasible, a stage claimed built from another projection, a rejected try without a reason, and a rejected try with a cost. |
| `artifacts/test_a_plan_made_on_a_prediction_continues_on_arrival/continuation.json` | The right arm of the colliding two-arm robot moves to A. Its move on to B is planned on `ctx.predict` of that motion, on a worker, while the context steps every tick of the source motion. Ordinary `execute` refuses the plan (`predicted_plan`); planned on the context's thread it is identical. Once the arm is at rest at A, about 5 mm (rad) from the predicted start, the continuation is rebased by sscbirrt (a straight bridge, retimed), validated, and executed to B. From fresh runs, each refusal submits nothing: a canceled source, an arm still moving (a rest watch held to a bound it cannot meet ends at its deadline), an arrival outside a tight tolerance, a block attached after the prediction, and a planner that cannot rebase. A second run is byte-identical. `timeline.json` holds the wall-clock overlap, apart. |
| `artifacts/test_continuations_check_what_they_reconcile/reconciliation.json` | What a continuation refuses to take on trust (#185). NaN, negative and infinite tolerances are refused before anything is compared, and nothing is submitted. A continuous joint arriving across +pi, reported as -2.98 a full turn from the predicted 3.3, continues the short way round: its bridge is 8e-11, not a full turn. A block turned 0.3 rad in place is an `unpredicted_scene_change` (`object block rotation`). A block that left the grasp is not carried by the prediction. A source accepted 0.25 s after its snapshot is predicted to end its duration after that. The default arrival tolerance is the runtime's declared goal tolerance (0.02). A bridge through an obstacle is `rebase_failed`, with nothing submitted. A rest watch over joint-position readings stamped 2 ms before each observation comes to rest on a window that ends before the arrival snapshot, which doesn't establish rest (`not_at_rest`). A forged rest result is refused (`unknown_rest`). |
| `artifacts/test_a_plan_made_on_a_projection_continues_that_execution/projection.json` | A plan made on where an unexecuted plan ends (#190). Rest to A is planned on a captured snapshot and projected, and A to B is planned on the projection. Then A is executed, and B, bound to that execution, continues on arrival and reaches B. The projection keeps the snapshot's stamp and names the plan and snapshot. Binding refuses: an execution of another plan, of a replanned A, or a continuation's rebased run (`unprojected_source`); a plan not made on the projection (`snapshot_mismatch`); a changed projection (`unknown_projection`). Two plans to exactly the same end (the same request with another time budget) project to the same state, and each binds to an execution of its own plan, but not to the other's (`unprojected_source`). `execute` refuses a plan made on a projection (`projected_plan`), and `project` refuses an unsuccessful plan. A second run is byte-identical. |
| `artifacts/test_a_plan_on_a_projection_continues_a_continued_occurrence/continued_projection.json` | A plan made on a projection, continued from a continuation of the projected plan (#200). As at the seam, the right arm's continuous joint runs past pi and its arrival is reported wrapped. B is planned on the source's prediction and projected, and C is planned on the projection. B runs as a continuation, rebased a whole turn onto the arrival; C binds to that occurrence and continues. A twin of B to the same end has the same projected state, but B's occurrence does not bind to it (`unprojected_source`). A rebase that ends 1e-5 rad away is refused (`projection_mismatch`). A second run is byte-identical. |
| `artifacts/test_a_continued_offset_motion_keeps_its_planned_line/offset_continuation.json` | A continued offset motion keeps its planned line (#203), on a runnable Franka Panda with ssik kinematics. A 5 cm line down (5 mm, 0.02 rad) is planned on a source motion's prediction, and the arm is moved before it continues. 1 cm further down the line, inside the tube, it continues, held to the line through its planned start; re-anchored at the arrival, the same rebase is refused (`path_constraint`). 2 cm across, it is refused (`arrival_off_constraint`) and nothing is submitted. At the same hand pose in another arm configuration, the bridge's interior leaves the line: `rebase_failed` (`path_constraint`). An explicit reference pose is kept unchanged. With the arm on a carriage, a joint outside its group, sliding 2 cm across the line before the arm continues, the line stays where it was planned: `arrival_off_constraint`. A validator answering the arrival check about another state is refused (`validation_mismatch`), and nothing is submitted. `OffsetGoal`, `PlanningRequest`, `PlanResult`, `PreparedTrajectory`, `TraceRecord` and `ContinuationReport` refuse their previous versions. A second run is byte-identical. |
| `artifacts/test_an_offset_line_is_planned_with_a_declared_margin/line_margin.json` | An offset line planned with a declared margin (#208), on the runnable Panda: a 12 cm line across, 3 mm wide. Planned with no margin it is valid as planned, and how many shifts of the line 10 um across it (as a joint outside the group shifts the frame) its path fails is recorded. Planned against the line narrowed by 25 um, on top of the two membership bands (#338), and validated against the original, it keeps the margin: valid under every 10 um and 24 um shift, with a `line_margin` diagnostic. A margin as wide as the line's half-width is refused (`line_margin`), as are negative, non-finite and boolean ones, and a 2 mm line is refused (`constraint_width`). A second run is byte-identical. |
| `artifacts/test_the_manipulator_view_plans_on_a_projection/view.json` | The example arm's manipulator view plans on a projection as on any snapshot: the plan is made on the projected state and starts where the projected plan ends. |
| `artifacts/test_validating_on_workers_shares_processors_and_honors_a_stop/validating.json` | What validating on workers (#202) must not change. Two path-only planners sharing one processor that is not reentrant never call it at once, and a portfolio aborted while its planner's delayed validation runs selects nothing, that validation unused. |
| `artifacts/test_a_processor_that_cannot_time_a_path_fails_only_its_planner/untimable.json` | A processor that cannot time any path: the path-only planner fails (`cannot_time`), and the sscbirrt planner beside it is selected. |
| `artifacts/test_an_abort_stops_running_planners_and_starts_no_others/canceled.json` | Three seeds of one planner that only waits for the abort signal, aborted after 0.2 s: the running one polled the signal and is `failed` (`cancelled`); the other two never started (`not_started`, `aborted`). |
| `artifacts/test_neutral_providers_and_geometric_paths/` | The same query through a scene with no native checker plans on sscbirrt's Python backend and passes every check. Its path without the trajectory is refused without a processor (`untimed_result`); with `RestToRestProcessor` it is prepared and executed. A second run is byte-identical. |
| `artifacts/test_one_validator_answers_everywhere/evidence.json` | The example arm in the pedestal scene swings its shoulder from -0.5 to 0.5 rad with the elbow lowered. Both waypoints are valid states, but the planner's validator refuses the motion between them: a collision witness at segment 0, fraction 0.3, naming `left_finger` and `pedestal`, under the recorded 0.05 joint-space resolution, on sscbirrt's native backend. `prepare` has no check of its own to disagree with it, and repeated or reordered queries give equal reports. A path constraint the planner cannot plan with, on this three-joint arm with no kinematics, has no validator either (`unsupported_constraint`). |
| `artifacts/test_sscbirrt_passes_every_applicable_case/{a,b}/`, `artifacts/test_example_adapter_passes_with_explicit_skips/example/` | The planner conformance kit, run as its command, against sscbirrt and the example straight-line adapter. sscbirrt, with the dev environment's MuJoCo, declares and passes every check. The example adapter passes every configuration check but cancellation, which it does not declare, and its pose, offset, TSR, and path-constraint checks are `not_applicable`. sscbirrt's two runs are byte-identical, and `--check` verifies the example's. |
| `artifacts/test_each_planted_violation_fails_exactly_its_case/planted.json` | Planted violations, each a wrapper around an honest adapter (the example adapter made to declare and honor cancellation, or, for the region checks, that adapter with sscbirrt answering requests about a frame, which passes every check) that corrupts its answer to one case's request: a path through the pillar or past a joint limit claimed valid, a path stopped halfway, validation stripped after construction, `timeout` for an infeasible goal, an abort ignored by a planner that declares cancellation, a dictionary for a result, a validator that calls every motion valid, a continuous joint's goal clamped into [-pi, pi], a straight line into the contact without its allowance claimed valid, a pose and a region goal stopped halfway, a swing off the offset line, and a hand tilted against the path constraint. Each fails exactly its case, with what it observed. |
| `artifacts/test_adapter_refusals/refusals.json` | ssik cannot solve the three-joint arm (`kinematics_unavailable`). A pose goal without kinematics (`unsupported_goal`) and effort limits (`unsupported_constraint`) are refused at negotiation. A goal in collision is `infeasible`, and an abort is `cancelled`. A configuration goal at the start, or 1e-11 rad from it, is `invalid_input` (`goal_at_start`) (#253). The validator refuses a path into the pedestal with a collision witness naming the pedestal, and a success claiming that report is refused (`invalid_motion`). |
| `artifacts/test_evidence_is_bound_not_relabelled/evidence.json` | A trajectory validated with and without its source path has one identity; only the report's `evidence` differs. sscbirrt reports relabelled as a state, under another policy, or with another interval count are refused (`planner_contract`). `geometry_preserved` is true for a one-segment path stopped at rest and compiled every 2 ms, and false for sscbirrt's shortcut trajectory. |
| `artifacts/reference-robots/<robot>/scenario/run-{1,2}/` (CI job `reference-robots`) | The two-robot planning proof (#24): one function, given each robot's `scenario` data in `references/robots.toml`, plans from the installed package with ssik kinematics. Geodude's `right_arm` plans to a side-grasp band around a cylinder for its hand, and ADA's `arm`, which carries the articutool, to a band for its fork tip pointing down, tilted up to 40° as in a feeding approach, above the cylinder on the hospital table, where the cylinder stands at a seeded sample of the table's stable-placement TSR that the arm can reach (`scripts/place_reference_object.py`; the check confirms the scene's cylinder lies in the TSR). Each then plans to its named configuration. Every plan runs on sscbirrt's native backend. One validator (`sscbirrt 3.9.0 native`, 0.05 joint-space resolution) answers for each plan's path, its trajectory, and its compiled command, and all are valid at the checked states. The command is a new motion (`geometry_preserved` false) and is executed. A fresh snapshot shows where the robot actually ended: Geodude's hand within 0.7 mm and 0.003 rad of the planned goal pose, ADA's fork tip within 6.9 mm and 0.009 rad, and both named configurations within the runtime's 0.01 goal tolerance. An effort-limit constraint and a path-only result are refused, and the two runs hold the same files, byte-identical. The reduced Geodude graze can pass consistently at 0.05 because it lies between checked states. This is the declared discrete tradeoff; choose a smaller resolution when that feature must be detected. |

ADA's JACO2 uses ssik's `ikgeo.general_6r` solver. ssik prepares it once, which takes
about 30 s, and caches the result.

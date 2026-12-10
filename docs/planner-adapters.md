# Writing a planner adapter

A planning library already knows how to search for motion. What it does not know is
what ssrobot needs from that search before a robot may execute it. The start must be the
robot's actual state, and the goal must mean what was asked. The motion must stay within
the limits and keep the clearance. An unsuccessful plan needs a status that says why,
and a successful one needs evidence that a runtime can check again. An adapter
translates between the two.

This guide takes a complete adapter from a request to a prepared, executable result:
[`examples/planner_adapter/planner_adapter.py`](../examples/planner_adapter/planner_adapter.py),
a straight joint-space line to a configuration goal, in one module of about 300 lines.
It then shows how the conformance kit checks it. The normative contracts are in
[contracts.md](contracts.md#planning-requests-and-results), and sscbirrt's adapter, the
full-featured one, is described in [planning.md](planning.md). Nothing here requires
reading either adapter's source.

The conformance kit, `ssrobot.planner_conformance`, and
`PlannerCapabilities.cancellation` arrive in the next release, ssrobot 0.1.2; no earlier
release has them. An adapter that uses either depends on `ssrobot>=0.1.2`, with the
`planning` extra if it uses `RestToRestProcessor`. Until 0.1.2 is published, install
ssrobot from a checkout of its main branch.

## The protocol

A planner is any object with four members (`ssrobot.Planner`):

| Member | What it answers |
| --- | --- |
| `name` | Its name and version, such as `straight-line-0.1.0`, recorded in every result |
| `capabilities(request)` | What it can do for this request: goal kinds, constraint classes it validates, result forms, and whether it honors cancellation |
| `plan(request, scene, *, abort=None)` | A `PlanResult` for exactly this request, in this planning scene |
| `validator(request, scene)` | The `MotionValidator` that `plan` applies to this request in this scene |

The example's `make(package, manipulator)` builds one for a robot package. That factory
shape, a package and a manipulator's name in and a planner out, is also what the
conformance kit calls.

One planner object plans one request at a time, so it need not be thread-safe. Other
planner objects, other instances of the same adapter among them, may plan at the same
time on other threads, as races and portfolios do
([planning.md](planning.md#racing-chains)). State that a backend keeps for the whole
process is therefore shared between them: a global random seed, a log level, a library
that is not reentrant. An adapter over such a backend serializes its use, with a lock
held from seeding to the end of the search, or its results would depend on what else
was planning at the time.

## From a request to a plan

A `PlanningRequest` is fully resolved before a planner sees it. Its `start` is the
group's joint positions in the snapshot, its `joints` are in group order, and its
`limits` are the effective velocity and acceleration limits. It also carries the
`clearance_m` the motion must keep, a `timeout_s` budget, and a `seed`. A planner reads
these fields rather than the robot description. It needs the description for what the
request does not restate:

- **Position limits.** The request carries velocity and acceleration limits only. A
  sampling planner needs each joint's position bounds to sample in, from
  `description.joint(name).limits` (`lower` and `upper`). `scene.is_valid` also refuses
  a state outside them, so a planner that only checks states needs nothing more.
- **Continuous joints.** A joint whose `kind` is `JointKind.CONTINUOUS` has no position
  limits, and its value is meaningful modulo a turn.

The `PlanningScene` is the world, frozen at the snapshot. It answers
`is_valid(q)`, which checks limits and disallowed contact at the request's clearance;
`contacts(q)`, which names the pairs in contact; and `forward_kinematics(q, frame)`.
`native()` offers a backend's own checker, or None. The example asks the scene about
every state it checks, which is all an adapter without a native checker can do:

```python
for q in goals:
    if time.monotonic() > deadline:
        return self._ended(request, PlanStatus.TIMEOUT, "budget_spent", "...")
    path = GeometricPath(group=request.group, joints=request.joints, waypoints=(request.start, q))
    report = validator.validate_path(path)
    if report.valid:
        return PlanResult(request=request, planner=NAME, backend="python",
                          status=PlanStatus.SUCCEEDED, path=path, validation=(report,))
```

A path is a sequence of waypoints joined by straight lines in raw joint values, which
is how a runtime executes it. A continuous joint is not wrapped: a line from 3 to -3
turns it six radians the long way. A planner that thinks of continuous joints modulo a
turn must write waypoints that move the way it intends: in raw values, each continuous
joint moved by whole turns to within half a turn of the waypoint before.

The first waypoint is `request.start` itself, within 1e-9
(`ssrobot.planning_contracts.CONTINUITY_TOLERANCE`), in raw values. A continuous joint's
start may lie outside [-π, π], so a backend that wraps its states returns a path from
another start. `PlanResult` refuses such a path when it is built, with a
`ValidationError` (`request_mismatch`), not a status. Start the path from
`request.start`, and convert the backend's later states back to raw values from there.

## Declaring capabilities

`capabilities(request)` is a promise, checked before planning (`negotiate`) and by the
conformance kit. Declare what the adapter actually does for this request, and nothing
more:

- **`goals`.** The goal kinds it can plan to: `configuration`, `pose`, `offset`, `tsr`.
  A request for any other kind is refused before planning (`unsupported_goal`).
- **`constraints`.** The constraint classes its validator checks. Every request
  requires `position_limits`, `collision`, `velocity_limits` and `acceleration_limits`.
  A path constraint adds `tsr_path`. A planner that returns only a path validates the
  first two, and the processor validates the timing.
- **`results`.** `geometric_path`, `timed_trajectory`, or both. A planner that returns
  only geometry needs a processor (*Choosing a processor*).
- **`cancellation`.** Whether `plan` polls `abort` and stops. It is False by default.

The example declares configuration goals, collision and position limits, and geometric
paths. It does not declare cancellation: one straight line is checked faster than an
abort could matter. An undeclared capability is not a defect. The kit reports it as
not applicable, and the context refuses requests that need it before planning.

## The bound validator

Motion validity has exactly one answer per request, and it comes from the adapter's
validator. The planner's own reports come from it. `prepare` asks it again about the
compiled command, which is a new motion, and races ask it about candidates. A
`MotionValidator` answers `validate_state`, `validate_motion`, `validate_path`,
`validate_trajectory` and `goal_distance`, each as a `MotionValidation` report.

Its `identity` binds every answer to one question. The identity records the
implementation and its `ValidationPolicy`: what it checks, the mechanism, the guarantee
(`discrete` or `continuous`), and, for a discrete policy, the joint-space resolution.
It also records the snapshot, the group and joints, the constraints
(`constraints_identity(request)`), and the goal (`goal_identity(request)`). A report
from a validator bound to another snapshot, clearance or goal is refused as evidence
(`validation_mismatch`). The example builds its identity from the request in its
constructor, so `validator(request, scene)` and the validator `plan` uses are the same
by construction.

Each report names its exact subject by identity: `state_identity`, `motion_identity`,
`path_identity` or `trajectory_identity`. An invalid report carries a witness with the
failure (`position_limits`, `collision`, `path_constraint` or `unsupported_motion`), its
location, and the contacts the scene named. `goal_distance(q)` is 0 inside the goal and
never negative. For a configuration goal, it is the largest joint gap to the nearest
goal configuration, continuous joints modulo a turn. It is always a finite float:
`prepare` refuses any other answer (`planner_contract`).

A validator measures only the goals its planner declares. Asked for a request it
cannot validate, such as one with a goal kind the planner does not declare,
`validator(request, scene)` refuses with a `CapabilityError` (`unsupported_goal`, or
`unsupported_constraint` for a constraint class), as sscbirrt refuses a path constraint
it has no kinematics for. It does not return a validator whose `goal_distance` cannot
answer. Negotiation refuses such a request before planning, so only a caller that skips
negotiation reaches this. The example's `validator` refuses any goal but a
configuration goal.

## Statuses, timeouts and cancellation

| Status | When |
| --- | --- |
| `succeeded` | It returns a path, a trajectory, or both, each with its validator's valid report |
| `infeasible` | No valid start or goal state exists: the start, or every goal, is invalid |
| `timeout` | The time or attempt budget ran out before a solution |
| `cancelled` | `abort` returned True, for a planner that declares cancellation |
| `invalid_input` | The request cannot be planned as given |
| `backend_failure` | Anything else the backend could not do |

A failure carries no motion, only diagnostics that say why. `PlanResult` enforces that
when it is built. The example spends one attempt per goal configuration, so a line that
collides ends `timeout`. A goal inside the clearance is invalid, so it is `infeasible`,
not `timeout`.

Decide `infeasible` with the validator, before searching. Validate the start and each
goal configuration. If the start is invalid, or every goal is, the request is
`infeasible`; search only toward the valid goals. A backend's own statuses do not map
one to one onto these. OMPL's `INVALID_START`, `INVALID_GOAL` and `INFEASIBLE`, for
example, are each its own judgement, under its own state space and checker. With the
validator's check made first, a backend that then stops without a solution means
`timeout` if the budget ran out, `cancelled` if `abort` stopped it, and otherwise
`backend_failure`, with the backend's reason as a diagnostic.

`timeout_s` is a budget, not a wait: a planner may succeed sooner. A planner that
declares cancellation polls `abort` throughout `plan`, in setup, between the backend's
iterations, and inside long checks. It stops soon after `abort` returns True, however
much of `timeout_s` remains. Once it has seen True, it ends `cancelled` with no motion,
even in setup, and even if it would otherwise have succeeded or timed out. It need not
poll before the quick checks that decide `infeasible` or `invalid_input`: such a result
is correct whatever `abort` says. A planner that does not declare cancellation may
ignore `abort`.

## Seeds, budgets and repeatability

Equal requests give equal results: `PlanningRequest.seed` exists so that they can.
Seed every random choice the backend makes from `request.seed`, at the start of each
plan. Never draw from a generator that persists between plans, or from the clock. A
backend that seeds one process-wide generator must reseed it on every plan, and hold it
for the whole search (*The protocol*).

Nothing in a result may depend on time. A diagnostic records no elapsed time, and a
success does not depend on where the budget happened to cut the search. The kit's
`determinism` check plans one request twice and requires equal results, and `--check`
requires byte-identical reports. The kit gives each request that should succeed a
10 s budget (`ssrobot.planner_conformance.TIMEOUT_S`), generous enough that a correct
planner finishes well within it. Its `timeout` check gives a query no straight line
solves 1 ms (`TIGHT_TIMEOUT_S`). Each check's seed is in `SEEDS`.

## Evidence and provenance

A successful `PlanResult` carries the request it answers, the planner's `name`, its
backend, the motion, and one report per motion: the path's first, then the
trajectory's. A trajectory timed along the path cites the path as its evidence
(`validate_trajectory(trajectory, path)`). `PlanResult` checks when it is built and
decoded that every report is valid, comes from one validator bound to the request, and
is about exactly that motion, and that the motion starts at the request's start. It
does not check that the motion reaches the goal; the conformance kit and `prepare` do.

`backend` names what ran: the library, its version, and the algorithm, such as
`ompl-2.0.1/RRTConnect`. The request is the neutral question, the same for every
planner, so a backend's own options are not in it. They are the adapter's
configuration, like `CBiRRTConfig`. Record any option that can change the answer on
every result, success or failure, as a diagnostic whose code is namespaced by the
backend, such as `ompl.options`, with a message that lists every setting. Record the
settings that shape validation, such as the resolution, in the validator's
`ValidationPolicy.parameters`, where each report carries them.

## Choosing a processor

A planner that returns only a path does not decide how fast to move along it. A
`TrajectoryProcessor` times the path without leaving it. `RestToRestProcessor`, from the
`planning` extra, comes to rest at every waypoint and validates the velocity and
acceleration limits. Select it wherever a geometric result is negotiated, prepared or
checked. A planner that times its own motion, as sscbirrt does, returns
`timed_trajectory` and needs no processor.

## Preparing the result

`ssrobot.prepare` compiles a successful plan into the command a runtime executes and
checks that it is ready: it is the same compilation `RobotContext.execute` uses
([planning.md](planning.md#compiling-a-plan)). This complete example plans with the
installed example adapter in the conformance kit's reference world and prepares the
result for 8 ms linear waypoints:

```python
from planner_adapter import make

from ssrobot import ConfigurationGoal, TrajectoryContract, TrajectoryInterpolation, prepare
from ssrobot.planner_conformance import GOAL, START, reference_package
from ssrobot.planner_conformance.world import AnalyticPlanningScene, reference_snapshot
from ssrobot.planning import RestToRestProcessor
from ssrobot.planning_contracts import build_request, negotiate, planned

package = reference_package()
description = package.description
planner = make(package, "arm")
processor = RestToRestProcessor()

snapshot = reference_snapshot(description, START)
request = build_request(
    description,
    snapshot,
    component="arm",
    group="arm",
    frame=None,
    goal=ConfigurationGoal(configurations=(GOAL,)),
    clearance_m=0.02,
)
negotiate(request, planner.capabilities(request), processor)
scene = AnalyticPlanningScene(description, snapshot, clearance_m=request.clearance_m)

result = planned(planner, request, scene)
prepared = prepare(
    result,
    scene,
    validator=planner.validator(request, scene),
    description=description,
    contract=TrajectoryContract(
        period_ns=8_000_000, interpolation=TrajectoryInterpolation.LINEAR, fixed_period=True
    ),
    processor=processor,
)
print(result.status.value, result.validation[0].validator.policy.name)
print(len(prepared.command.positions), "waypoints;", "geometry preserved:", prepared.geometry_preserved)
```

It prints:

```text
succeeded joint_max_subdivision
326 waypoints; geometry preserved: True
```

`planned` checks that the answer is a `PlanResult` for exactly this request. `prepare`
times the path with the processor, has the same validator check the timed trajectory
and the sampled command, and checks the limits, the start, and the goal by
`goal_distance`. In an application, `ctx.execute(result, planner=planner,
processor=processor)` does the same against the live runtime's contract.

## Running the conformance kit

Install the adapter as a distribution, then run the kit
([planning.md](planning.md#checking-a-planner-adapter) lists every check). The example
installs from a checkout of ssrobot, from the repository's root. Your own adapter
installs from its own project:

```sh
pip install ./examples/planner_adapter
python -m ssrobot.planner_conformance --adapter planner_adapter:make --processor rest_to_rest --out DIR
python -m ssrobot.planner_conformance --adapter planner_adapter:make --processor rest_to_rest --check DIR
```

`--out` writes `DIR/planner-conformance-report.json` and prints one line per check. It
exits 0 when no check failed. `--check` regenerates the report twice and requires the
same outcomes, none failed, and byte-identical regenerations.

The report records ssrobot's version, the adapter and its distribution, the planner's
name, the processor, the validator and its policy, and fingerprints of the robot, the
start snapshot, and the reference world. Each check is one of three outcomes:

- **`passed`.** The detail says what was observed, such as the closest approach to the
  pillar.
- **`failed`.** The detail says what was observed instead: the state, the pair and the
  distance, the status and the planner's diagnostic, or a refusal code.
- **`not_applicable`.** The adapter does not declare what the check needs, and the
  detail names it. A not-applicable check is neither a pass nor a failure. It says that
  the adapter makes no claim there. The kit decides it from the declaration before
  anything else, so an undeclared capability is never reported as another failure.

The example adapter passes every check it declares. Cancellation, pose, offset and TSR
goals, and path constraints are not applicable. Its committed report, and sscbirrt's,
are in [`conformance/planner/`](../conformance/README.md#planner-adapters).

The kit judges the motion against its own reference world, never with the adapter's
validator. A discrete validator guarantees nothing between the states it checks, so a
motion that passes its own validator can still fail the kit. The kit samples each
straight segment at `max(1, ceil(max |Δq| / 0.01))` equal steps, both ends included
(`ssrobot.planner_conformance.STEP` is 0.01 rad); [planning.md](planning.md#checking-a-planner-adapter)
states exactly which states. A validator that checks those same states sees what the kit
sees. One that checks more coarsely may pass its own check and still fail the kit.

The report names the adapter as `--adapter` gave it. Name a factory by its public
path, such as `my_adapter:make`, even if it is defined in a private module. From Python,
`run_planner_conformance` records the factory's own `module:qualified name`.

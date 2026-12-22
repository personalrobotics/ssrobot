# Changelog

Each release's changes to the public surface, classified as
[Stability before 1.0](docs/contracts.md#stability-before-10) describes. A release's
section names its known limitations; the release report repeats them with the exact
artifacts they apply to.

## 0.1.3 — 2026-12-22

sscbirrt's results record the options each plan applied, so a result says how sscbirrt
was configured, and `CBiRRT` keeps a path constraint exactly.

- **Fixed:** `CBiRRT` keeps a path constraint exactly (#338). sscbirrt counts a state
  within its `membership_tolerance` (1e-3 by default) of a region as inside it, so a
  planned motion could leave a path constraint by up to 1 mrad, pass preparation, and
  execute. `CBiRRT` now plans with a tolerance of at most `CBiRRT.CONSTRAINT_BAND`
  (1e-3) against each path constraint, and an offset goal's end region, narrowed by
  `CBiRRT.INSET_BANDS` (2) such tolerances, and validates plans, prepared commands, and
  rebases against the original with `CBiRRT.MEMBERSHIP_TOLERANCE` (1e-9).
- **Changed:** a path constraint, an offset goal's line included, with a bound at most
  four planning tolerances wide (after the line margin) is refused as `invalid_input`
  (`constraint_width`), since it leaves nothing to plan in. An offset line needs a
  `position_tolerance` over 2 mm; 3 mm plans the corridor a 1 mm line planned before,
  now guaranteed.
- **Changed:** `plan_to_end_effector_offset`'s default `position_tolerance` is 3e-3,
  from 1e-3, so its default line plans under `CBiRRT` (#338).
- **Added (provisional):** every `CBiRRT` result made once the request's `CBiRRTConfig`
  is built, `plan`'s and `rebase`'s, successes and failures, records it in an
  `sscbirrt.options` diagnostic, after any other: each setting as the plan applied it,
  in sscbirrt's field order, with the request's timeout and continuous joints, then
  `line_margin_m`; `abort_fn` is left out, and floats are written exactly (#327). The
  diagnostic is the same on sscbirrt's native and Python backends. The planner
  comparison's committed `comparison.json` records it.

### Known limitations

- Only Linux on x86-64 has a verified stack, on Python 3.11 and 3.13
  ([stack.md](docs/stack.md#not-yet-covered)).
- The planning corpus, `ssrobot-planning-corpus`, is not part of this release and is not
  published. Its committed reports were generated with this release's wheel built from
  a checkout, not with the published files.
- `sscbirrt.options` is sscbirrt's own text, in sscbirrt's field order, so it changes
  when sscbirrt's `CBiRRTConfig` does. A result returned before the request's config is
  built carries none: `rebase` of a result with no path, or of other joints.
- MuJoCo is the only simulated runtime. sscbirrt is the only planner adapter released
  with ssrobot; the OMPL adapter, ssompl, is released on its own (0.1.0), and only the
  planner comparison and the corpus run it against this release.
- The kit's pose, offset, TSR and path-constraint checks run sscbirrt only with the
  `mujoco` extra, because sscbirrt's kinematics read the MJCF through MuJoCo. Without it
  they are not applicable.
- A planner conformance report repeats byte for byte on one platform but may differ
  across platforms in plan-dependent details: sscbirrt's `allowed_contact` sample count
  differs between macOS and Linux. `--check` compares outcomes and identity with the
  committed report, which is generated on Linux.
- The MuJoCo planning scene's native collision checker is sscbirrt's, so another planner
  checks MuJoCo states through `is_valid`, one Python call per state (#322).
- ssgrasping 0.1.0 plans its grasp, place and drop lines 1 mm wide, which this release
  refuses as `constraint_width`; its next release widens them to 3 mm. The verified
  stack checks ssgrasping at that change's commit.
- Geodude is checked against this release by commit and is not released.
- Learned-policy execution, physical hardware, and teleoperation are not available
  (M6 and M7).
- The adapter protocols, the planner conformance kit, speculative planning,
  `ssrobot.planning`, and `ssrobot.mujoco` are provisional, and the base-motion types are
  deferred: a 0.x minor release may change them without deprecation.

## 0.1.2 — 2026-12-10

The planner conformance kit and its authoring guide, so a planner adapter can be written
and checked against ssrobot's planning contract from the released package.

- **Fixed (documentation):** `PoseGoal` and `OffsetGoal` say which frame their tolerances
  bound each axis of: the goal pose's, and the line's, whose x axis is the direction
  (#317). The meaning is unchanged; it is the bound sscbirrt and the planner conformance
  kit already apply.
- **Added (provisional):** `ssrobot.planner_conformance`, a conformance kit for planner
  adapters (#260): `run_planner_conformance(make, processor=None)`, which returns a
  `PlannerConformanceReport` (`ssrobot.PlannerConformanceReport` v1), and
  `python -m ssrobot.planner_conformance --adapter ADAPTER (--out DIR | --check DIR)`.
  Its reference world, `ssrobot.planner_conformance.world`, is the `ur5_like` example arm
  by a table and a pillar, with UR5's kinematics and sphere collision geometry in closed
  form, and an `AnalyticPlanningScene` over it; it needs no MuJoCo. It checks
  configuration goals (limits, clearance, infeasible goals, timeouts, cancellation,
  validator refusals, result and provenance evidence, determinism, and preparation),
  continuous joints, allowed contacts, pose, offset, and TSR goals, and TSR path
  constraints, each judged by the kit's own kinematics and collision geometry. A check
  the adapter does not declare, cancellation included, is `not_applicable`; the
  `unavailable` argument names why an adapter declares less than it can. With the
  `mujoco` extra, `--adapter sscbirrt` is `CBiRRT.from_package` and declares every
  check; without it, the region checks name `ssrobot[mujoco,planning]`.
- **Changed (provisional):** `PlannerCapabilities` has `cancellation`, False by default:
  whether the planner polls `abort` and ends `cancelled` when it returns True. A planner
  that does not declare it may ignore `abort`; every planner is still passed it.
  `CBiRRT` declares it. `PlannerCapabilities` is not part of any record, so no wire
  format changes.
- `examples/planner_adapter/`: a straight-line, configuration-only adapter that passes
  the kit, installable as its own distribution (`ssrobot-planner-adapter-example`).
- [Writing a planner adapter](docs/planner-adapters.md): the authoring guide, from a
  request to a prepared result and a conformance report.
- `conformance/planner/` holds the kit's reports for sscbirrt, with MuJoCo, and for the
  example adapter; CI's `planner-conformance` job, which the release workflow runs,
  verifies both from the built wheels. `python -m ssrobot.conformance --check` and
  `python -m ssrobot.mujoco.conformance --check` skip that directory.

### Known limitations

- Only Linux on x86-64 has a verified stack, on Python 3.11 and 3.13
  ([stack.md](docs/stack.md#not-yet-covered)).
- MuJoCo is the only simulated runtime. sscbirrt is the only released planner adapter;
  the OMPL adapter, ssompl, is checked against ssrobot by commit and is not yet released.
- The kit's pose, offset, TSR and path-constraint checks run sscbirrt only with the
  `mujoco` extra, because sscbirrt's kinematics read the MJCF through MuJoCo. Without it
  they are not applicable.
- A planner conformance report repeats byte for byte on one platform but may differ
  across platforms in plan-dependent details: sscbirrt's `allowed_contact` sample count
  differs between macOS and Linux. `--check` compares outcomes and identity with the
  committed report, which is generated on Linux.
- The MuJoCo planning scene's native collision checker is sscbirrt's, so another planner
  checks MuJoCo states through `is_valid`, one Python call per state (#322).
- Geodude is checked against this release by commit and is not released.
- Learned-policy execution, physical hardware, and teleoperation are not available
  (M6 and M7).
- The adapter protocols, the planner conformance kit, speculative planning,
  `ssrobot.planning`, and `ssrobot.mujoco` are provisional, and the base-motion types are
  deferred: a 0.x minor release may change them without deprecation.

## 0.1.1 — 2026-12-07

A second example robot, for grasping, with no other change.

- **Added:** `ssrobot.demo.example_files(robot="mujoco_arm")` takes the name of an
  example robot from `ssrobot.demo.EXAMPLES`. `"ur5_like"` is a six-joint arm with
  UR5's kinematics and a parallel gripper, by a table with a box on it. Without an
  argument it returns the three-joint arm and pedestal, as before.

### Known limitations

- Only Linux on x86-64 has a verified stack, on Python 3.11 and 3.13
  ([stack.md](docs/stack.md#not-yet-covered)).
- MuJoCo is the only simulated runtime, and sscbirrt the only planner adapter.
- ssgrasping and Geodude are checked against this release by commit; neither is released
  yet.
- Learned-policy execution, physical hardware, and teleoperation are not available
  (M6 and M7).
- The adapter protocols, speculative planning, `ssrobot.planning`, and `ssrobot.mujoco`
  are provisional, and the base-motion types are deferred: a 0.x minor release may
  change them without deprecation.

## 0.1.0 — 2026-12-06

The first release: robot packages, the MuJoCo and replay runtimes, snapshots, planning
contracts and the sscbirrt adapter, preparation and validation, guarded execution,
traces, bundles, and replay. The core installs with no dependencies; the `mujoco` and
`planning` extras add MuJoCo 4.0.1 and sscbirrt 4.0.0, ssik, and sstsr.

### Known limitations

- Only Linux on x86-64 has a verified stack, on Python 3.11 and 3.13
  ([stack.md](docs/stack.md#not-yet-covered)).
- MuJoCo is the only simulated runtime, and sscbirrt the only planner adapter.
- ssgrasping and Geodude are checked against this release by commit; neither is released
  yet.
- Learned-policy execution, physical hardware, and teleoperation are not available
  (M6 and M7).
- The adapter protocols, speculative planning, `ssrobot.planning`, and `ssrobot.mujoco`
  are provisional, and the base-motion types are deferred: a 0.x minor release may
  change them without deprecation.

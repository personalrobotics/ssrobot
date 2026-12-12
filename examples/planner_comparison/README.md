# Planner comparison: one request, two planners

An application should be able to change its planner without changing what it asks for.
This example tests that claim with two independent adapters: sscbirrt, which ssrobot's
`planning` extra provides, and [ssompl](https://github.com/personalrobotics/ssompl),
OMPL's planners behind the same contract, released separately. One application builds
one neutral request on one captured snapshot, plans it with whichever planner it is
given, and lets ssrobot prepare, validate, execute and record the result. A second
command compares two such runs by what they mean, not by the motions they found.

## Run it

The example is its own distribution. It depends on `ssrobot[mujoco,planning]` and
`ssompl==0.1.0`; ssrobot itself depends on neither ssompl nor OMPL. From the repository
root:

```sh
uv build --wheel --out-dir dist
uv build --wheel --out-dir dist examples/planner_comparison
uv venv --no-project --python 3.13 planner-comparison
uv pip install --python planner-comparison "$(echo dist/ssrobot-*.whl)[mujoco,planning]" dist/ssrobot_planner_comparison_example-*.whl
planner-comparison/bin/python -P -m planner_comparison run --planner sscbirrt --out runs/sscbirrt
planner-comparison/bin/python -P -m planner_comparison run --planner ssompl --out runs/ssompl
planner-comparison/bin/python -P -m planner_comparison compare runs/sscbirrt runs/ssompl --out runs/comparison
diff -r conformance/planner/comparison runs/comparison
```

Each run prints, for example, `ssompl: succeeded, executed succeeded, reached the goal:
True; see runs/ssompl`, and exits non-zero unless the motion executed and ended at the
goal. ssompl 0.1.0 has wheels for Python 3.11 to 3.13, on Linux x86-64 and macOS 15 or
later.

## The application

[`planner_comparison/__init__.py`](planner_comparison/__init__.py) is one ordinary
application. `PLANNERS` maps each name to the planner and the processor its results
need, with every option stated:

| Name | Planner | Processor |
| --- | --- | --- |
| `sscbirrt` | `CBiRRT.from_package(package, "arm", config=CBiRRTConfig())` | none: sscbirrt times its own motion |
| `ssompl` | `OmplPlanner(description, OmplOptions(planner="RRTConnect", simplify="reduce", resolution=0.01))` | `RestToRestProcessor()`: ssompl returns a geometric path |

That map is the only code that knows which planner runs. `run` receives the pair and
never branches on it:

1. It loads the `ur5_like` example arm and opens `MujocoRuntime` on
   [`pillar.xml`](planner_comparison/pillar.xml): the example table and the planner
   conformance kit's pillar, a 10 cm square post 0.8 m tall at (0.45, 0.3).
2. It captures one snapshot, with the arm at home, and builds one request through the
   manipulator view: the configuration goal home turned 1 rad toward +y (the kit's
   `AROUND_GOAL`), 5 mm clearance, seed 0, a 10 s budget, and half speed. The straight
   joint-space line between start and goal puts the hand inside the pillar, so each
   planner must search around it. The run records that the line's midpoint is invalid in
   the planning scene. The clearance is 5 mm rather than the kit's 20 mm because the
   ur5_like base is 7.2 mm from the shoulder housing at every configuration.
3. In the same snapshot, it asks the planner for a pose goal: the tool pose at the goal
   configuration. It records the goal kinds the planner declares for that request, what
   `ctx.plan` does with it, and what the adapter's own `plan` returns.
4. It plans the configuration request with `ctx.plan`, prepares the result with
   `ctx.prepare`, executes it with `ctx.execute`, and steps it to completion with
   `ctx.run_until`. It then captures a snapshot to measure where the arm ended.
5. It writes the trace, a run bundle, the snapshot, the request and the result, each as
   ssrobot's wire JSON, and `run.json`, which summarizes them.

## The comparison

`compare` reads one run per planner. It requires their snapshot and request files to be
byte-identical. It verifies each run bundle with `ssrobot.open_bundle` and reads the
trace back. Then it writes `comparison.json`, with the shared snapshot and request
beside it. It compares only meaning: the snapshot and request fingerprints, and for each
planner:

- **provenance.** The result's planner, backend, and the options it records as
  namespaced diagnostics.
- **status and motion.** The status, and whether the result holds a path, a
  trajectory, or both.
- **validation.** Each report's subject, verdict, validator, policy and guarantee.
- **preparation.** The processor, each readiness check, the validity of the source
  motion and of the compiled command, and whether the command preserved the geometry.
- **execution.** The terminal state, and whether every arm joint ended within the
  runtime's 0.01 rad goal tolerance of the goal.
- **bundle.** That it verifies, and that its trace records this snapshot, a compiled
  command for this request that is the preparation the run made, a submission naming
  it, and a terminal state.
- **refusal.** The pose-goal outcomes from step 3.

It never compares paths, durations, waypoint counts or planning times. Neither the
request nor the contract asks two planners to agree on those.

## What it shows

The committed comparison,
[`conformance/planner/comparison/`](../../conformance/planner/comparison/), shows:

- **The same request.** Both runs used the same snapshot and the same request,
  fingerprint for fingerprint. Nothing in the request is planner-owned: the seed and
  budget are the application's, and each planner's options are its own configuration,
  recorded on its results.
- **Both succeed through the same path.** Each plan succeeded with a valid report from
  its own validator. The same six readiness checks passed, the command executed, and
  the arm ended within tolerance of the goal. Each bundle verifies and records the same
  chain from snapshot to terminal state.
- **Differences are each planner's declared behavior.** sscbirrt returns a path and a
  timed trajectory, validated by sscbirrt's `joint_l2_subdivision` policy, and needs no
  processor. ssompl returns a path alone, validated under `joint_max_subdivision`, and
  `RestToRestProcessor` times it. Each records its options in a diagnostic: ssompl's
  `ompl.options`, and sscbirrt's `sscbirrt.options`, every `CBiRRTConfig` setting as the
  plan applied it, the request's timeout and continuous joints included, and the
  adapter's line margin. For both, `geometry_preserved` is false: the
  command is the trajectory resampled at the runtime's 2 ms period, and the planner's
  validator checked that command again.
- **A backend-specific refusal is typed.** For the pose goal, sscbirrt declares
  configuration, offset, pose and TSR goals, and plans it. ssompl declares configuration
  goals only. `ctx.plan` refuses the request at negotiation, before planning, with a
  `CapabilityError` whose code is `unsupported_goal`. The adapter itself, asked
  directly, returns a `PlanResult` with status `invalid_input` and the same code.
  Neither raises anything else, and neither substitutes another planner or goal.

## Evidence

[`conformance/planner/comparison/`](../../conformance/planner/comparison/) holds
`comparison.json`, `snapshot.json` and `request.json`, generated on Linux x86-64 with
Python 3.13 from the built wheels, as above. Python 3.11 there gave the same bytes, and
on each host two runs give byte-identical traces, results and comparisons. On macOS
arm64 the snapshot, the request and every outcome are the same. Only `pose_request`
differs: the pose goal is the forward kinematics of the goal configuration, whose last
bits depend on the platform's floating point. The run
bundles, about 3 MB for sscbirrt and 6 MB for ssompl, are not committed. CI's
`planner-conformance` job builds both wheels, installs them into a clean environment,
runs both planners and the comparison, and fails unless the result is byte-identical to
the committed directory. It uploads both runs, bundles included, in its
`planner-conformance` artifact under `planner-comparison/`.

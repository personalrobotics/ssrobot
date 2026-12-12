# The ssrobot planning corpus

A small, frozen set of planning problems, an oracle that judges every motion without any
planner's own validator, and a report of what one planner adapter did with each
problem. It lets a planner author or user see, on the same declared problems, which
requests an adapter supports, which it solves, which it fails with a typed failure, and
whether anything it returned is wrong.

It is not a leaderboard. It names no best planner, ranks nothing, and searches no
hyperparameters. The problems are few and chosen to exercise ssrobot's contract, not to
sample a distribution of tasks, so a count of successes says little about a planner in
general. Planning time and memory are recorded as facts about one machine, never as
correctness claims, and path costs are compared only where they mean the same thing.

The corpus is its own distribution, `ssrobot-planning-corpus`, released apart from
ssrobot. It depends on `ssrobot[mujoco,planning]`; `ssompl`, the second reference
adapter, is its `ssompl` extra.

## The problems

Corpus 0.2.0 has two robots. Nine problems are on the `ur5_like` example arm
(`examples/packages/ur5_like`) by the planner comparison's table and pillar, a 10 cm
square post 0.8 m tall at (0.45, 0.3). Three are on Geodude's right arm in the recycling
scene, in a frozen copy of Geodude's world ([below](#geodudes-world)). A later corpus
version adds ADA.

| Problem | Split | Category | Expected |
| --- | --- | --- | --- |
| `eval-free-space` | evaluation | free space: the conformance kit's START to GOAL beside the pillar | feasible |
| `eval-allowed-contact` | evaluation | allowed contact: a goal with the left finger in the forearm, a pair the package variant allows | feasible |
| `dev-free-space` | development | free space: home turned from -0.5 to 1.0 rad, around the pillar | feasible |
| `dev-clutter` | development | clutter: past a post, the pillar, a shelf overhead and a crate on the table | feasible |
| `dev-constrained-cartesian` | development | constrained Cartesian: START to GOAL with the tcp kept pointing down within 0.05 rad (a TSR path constraint) | feasible |
| `dev-held-object` | development | held object: around the pillar holding a 5 cm block | feasible |
| `dev-allowed-contact` | development | allowed contact: from another start to the same contact | feasible |
| `dev-continuous-joint` | development | continuous joint: wrist_3 continuous, its goal at -1 - 2 pi rad | feasible |
| `dev-infeasible` | development | infeasible: a goal with the hand inside the pillar | infeasible |
| `eval-geodude-clutter` | evaluation | clutter: the recycling scene at seed 0 (one can, a bin either side), from ready to the goal of Geodude's planner comparison, whose straight line the left arm blocks | feasible |
| `eval-geodude-held-object` | evaluation | held object: the can held level in the right gripper, only the fingers allowed to touch it, from ready to above the right bin | feasible |
| `eval-geodude-infeasible` | evaluation | infeasible: a goal with the right gripper 46 mm inside the left arm's wrist | infeasible |

Every category the issue names has a ur5_like analogue; none had to be left out. Each
problem is run at seeds 0 to 4, with a 10 s budget. The ur5_like problems keep 5 mm
clearance from the environment, the planner comparison's, not the kit's 20 mm: the
ur5_like base is 7.2 mm from the shoulder housing at every configuration, and MuJoCo
does not filter that pair. The Geodude problems keep none, as `GeodudeArm.move_to`'s
requests do. Geodude's left arm, both lifts and both grippers stay where the snapshot
puts them, at `ready` with the grippers open; for the right arm they are environment.

The development split is for building and debugging an adapter; the evaluation split
is the frozen comparison. A problem is never changed or dropped after results are seen:
a change is a new corpus version, whose reports are generated again.

### Versions

The corpus version is `corpus.json`'s `version` and the distribution's. Its minor number
moves whenever a problem is added, changed or dropped, or a world's files change, and
every report is generated again; its patch number moves for a release that changes no
corpus file. A report names the corpus manifest it was made from and verifies only
against it, so `reports/` holds the current version's reports; earlier versions' are in
the repository's history. 0.2.0 added the three Geodude problems and changed none of
0.1.0's: every ur5_like file is the same bytes.

### Layout

The package carries the corpus as data, `ssrobot_planning_corpus/data/`:

```
corpus.json                    version, problems, and every file's sha256
packages/<name>/               robot packages, copied verbatim (two are variants)
worlds/<name>/                 captured robot packages, collision geometry only, each with
                               its provenance.json
scenes/<name>/scene.xml        MuJoCo scenes
licenses/                      the licenses of the captured worlds' sources, and NOTICE.md
problems/<id>/problem.json     category, split, world, expectation, seeds, budget, policy
problems/<id>/snapshot.json    the SceneSnapshot it plans in (ssrobot's wire format)
problems/<id>/request.json     the PlanningRequest at seed 0 (ssrobot's wire format)
```

A problem's world is a package and a scene, and its identity, the one the snapshot
names, is ssrobot's hash of their files. The runner plans seed `s` as
`dataclasses.replace(request, seed=s)`. The variants change `ur5_like` as the planner
conformance kit does: `ur5_like-allowed` adds one `[[semantics.collision_allowances]]`
(`forearm_link`, `left_finger`), and `ur5_like-continuous` declares `wrist_3` unlimited.

The contact goal is not the kit's `CONTACT`. In the MJCF's geometry the kit's state puts
the palm into the forearm too, which the allowance does not cover, so the corpus uses
one where only the left finger is in the forearm (11 mm) and every other pair of the arm
is at least 11 mm apart.

`tools/freeze.py` writes the corpus from its sources, `examples/packages/ur5_like`, the
planner comparison's `pillar.xml`, `tools/scenes/`, and the captured Geodude world, and
`--check` rebuilds it and compares it with the committed copy. Freezing fails unless
the oracle finds every start valid, every feasible goal valid, every infeasible goal in
collision with what the problem names (`pillar`, the left arm), and Geodude's clutter
line blocked by the left arm. The corpus was frozen on Linux x86-64, where `--check`
gives the same bytes; on macOS arm64 the values that come from MuJoCo's forward
kinematics, the held objects' poses and the path constraint's orientation, differ in
their last bits.

### The validation policy

Each `problem.json` declares how its results are judged:

| Field | Value | Meaning |
| --- | --- | --- |
| `oracle_step_rad` | 0.01 | states along every motion at most this far apart in every joint |
| `limit_tolerance` | 1e-9 | how far past a position limit a sampled state may be |
| `distance_tolerance` | 1e-9 m | how far inside a required separation a sampled state may be |
| `goal_tolerance` | 1e-3 | how far the motion may end from the goal, largest joint gap |
| `region_slack` | 1e-3 | how far outside a path-constraint region a sampled pose may be |
| `contract` | 8 ms, linear | the trajectory contract a success is prepared for |

## Geodude's world

The corpus carries Geodude as collision geometry only. `worlds/geodude/` is Geodude's
package from personalrobotics/geodude_assets@9b53f79 (ssrobot's reference pin,
`references/robots.toml`), with its `ssrobot.toml` and `mujoco.toml` verbatim and its
MJCF without the 65 geoms no contact can involve; `scenes/geodude-recycling/` is the
recycling scene at seed 0 as personalrobotics/geodude@88fe6b3 stages it from
personalrobotics/prl_assets@5838b06, without the can's visual mesh. Of Geodude's 28
meshes it keeps the 6 the grippers' collision geoms use, 1.4 MB; no UR5e or Vention
mesh is included. The world is its own, with its own identity: every problem names it,
not the original.

[`capture/geodude_world.py`](capture/geodude_world.py) makes it, in an environment with
Geodude installed at its pin, and is not part of the distribution:

- `write --out DIR` edits the original MJCF as XML: it removes each geom MuJoCo compiles
  with `contype` and `conaffinity` zero that no `<pair>` names (what MuJoCo's
  `discardvisual`, and ssrobot's planning model, leave out) and each mesh only those
  geoms used, and gives each body that lost a geom and declared no `<inertial>` the
  original compiled model's, so masses and inertias are unchanged. Every other element
  and number is the original's text. It does not re-save the model through MuJoCo:
  MuJoCo 4.0.1's `MjSpec.to_xml` and `mj_saveLastXML` write six significant digits and
  normalize quaternions, so a re-saved model is not the original's geometry. It also
  copies the sources' licenses and writes `worlds/geodude/provenance.json`: each pinned
  commit, the original model's sha256, each verbatim file's sha256, what was removed,
  the staging manifest, and the script's own sha256.
- `check` captures again and compares with the corpus, byte for byte.
- `equivalence --out FILE` compiles the original world, from the installed pins and a
  freshly staged scene, and the frozen one, both as the oracle does, and requires the
  same description fingerprint (the reference pin's), frames, collision allowances,
  bodies, joints, sites, actuators, joint ranges, body placements, excludes, collision
  geoms (type, size, `contype`/`conaffinity`, margin, placement, mesh vertices) and
  admitted pairs. Then, at 600 states with every joint and the can sampled (seed 0): 400
  uniform, and 100 pairs bracketing first contact within 1 mm, found by bisecting from
  the start toward a colliding sample, it compares every admitted pair's signed
  distance, the collision verdicts, MuJoCo's contact sets and every body and site pose.

The committed result, [`reports/0.2.0/geodude-equivalence.json`](reports/0.2.0/geodude-equivalence.json):
every structural check holds, and over 1494 admitted pairs at 600 states, 479 of them
in collision and 200 within 1 mm of contact, the signed distances are identical (worst
difference 0, tolerance 1e-9 m), with no verdict, contact-set or pose mismatch. The
world was captured on Linux x86-64, where `check` reproduces it; the added inertials are
MuJoCo's arithmetic on mesh geometry, which differs in its last bits on macOS arm64.

What the corpus ships from other projects is listed, with its license, in
[`licenses/NOTICE.md`](ssrobot_planning_corpus/data/licenses/NOTICE.md): Geodude's
package (MIT), the Robotiq 2F-140 model and meshes (BSD-2-Clause), the UR5e model
(BSD-3-Clause), and the can and bins (MIT).

## The oracle

Planner adapters validate through their planning scene, and ssrobot's MuJoCo planning
scene checks contacts with sscbirrt's native collision checker. The oracle,
[`oracle.py`](ssrobot_planning_corpus/oracle.py), uses neither. It compiles its own
model of the problem's world with `ssrobot.mujoco.materialize_world_from`, which refuses
files that are not the world the snapshot names (`world_mismatch`), and puts the
snapshot into it. At every sampled state of a path, a trajectory, and the prepared
command it:

- runs `mujoco.mj_kinematics`, with each held object at its end effector's pose composed
  with the attachment's transform;
- measures `mujoco.mj_geomDistance` for every pair of geoms MuJoCo's contact filter
  admits (`contype`/`conaffinity`, `<exclude>`, bodies welded together or to their
  parent) that the motion can change, less the description's collision allowances and
  the attachment's `allow`. A pair of a moving geom (the group's bodies, everything
  below them, and what they hold) and a still one must keep the request's clearance; two
  moving geoms must not overlap;
- checks every group joint against its position limits;
- measures each path-constraint region from the frame's MuJoCo pose, with its own
  transforms.

`python -m ssrobot_planning_corpus crosscheck` compares the oracle with the planner
conformance kit's closed-form reference world at the kit's reference states. Every link
frame agrees within 1e-9 m. Distances agree on whether the hand is in the pillar, inside
the clearance, or clear of it, and near the pillar they agree within 15 mm. They
legitimately differ beyond that: the kit approximates the links with spheres and the
table with a 2 m slab, while the oracle reads the MJCF's cylinders, capsules and boxes.

## Records and verdicts

One record per (problem, seed). Its verdict is one of:

| Verdict | Meaning |
| --- | --- |
| `correct_success` | a feasible problem solved: the result answers exactly the request, its path, trajectory and prepared command are valid by the oracle, and the command samples the result's own trajectory |
| `correct_failure` | an infeasible problem, ended with a typed failure and no motion |
| `incomplete` | a feasible problem the adapter did not solve, ending with a typed failure such as `timeout` |
| `incorrect` | anything the adapter returned that is wrong: a motion the oracle finds invalid, a success on an infeasible problem, a result for another request or one that does not decode from its wire form, an exception, or a success that cannot be prepared |
| `unsupported` | negotiation refused the request before planning, with the `CapabilityError` code: not a failure |
| `invalid_problem` | the problem itself did not materialize (`world_mismatch`, or files that are not the manifest's); no adapter ran |

Each record also holds the status and the first diagnostic code that is not a backend's
namespaced record; the oracle's findings for the path, the trajectory and the command;
the adapter's own validation reports, recorded but not trusted; whether the command was
prepared or refused, with the code and the failed readiness checks, and
`geometry_preserved`; the request, snapshot and world identities; and the backend's
options, from its namespaced diagnostics (`sscbirrt.options`, `ompl.options`). A result
that ended `timeout` is `budget_sensitive`.

## Output

`run --out DIR` writes:

- `semantic.json`: verdicts, codes, booleans and identities only. For a deterministic
  adapter it is the same bytes in every run, and on every platform where the adapter
  returns the same motions.
- `report.json`: the same records with the oracle's measurements (goal gap, limit
  margin, worst pair and its distance, constraint excess, samples) and the costs. Same
  bytes in two runs on one machine; the floats' last bits may differ across platforms.
  `joint_path_length` is the prepared command's length in joint space, comparable
  across adapters. `duration_s` is the command's duration, comparable only between
  adapters timed by the same processor: sscbirrt times its own paths, and the others
  here are timed by `rest_to_rest`.
- `environment.json`: labelled nondeterministic. Per record, planning wall and CPU time
  with the budget; for the run, wall and CPU time from `getrusage`, peak RSS, uname, OS,
  Python, the versions of ssrobot, the corpus, MuJoCo, sscbirrt, ssik, sstsr, ssompl,
  OMPL and NumPy, the corpus manifest's sha256, and each installed distribution's
  identity.
- `records/<problem>/<seed>/result.json` and `prepared.json`: the adapter's result and
  the prepared command, in ssrobot's wire format.

## Run it

From the repository root:

```sh
uv build --wheel --out-dir dist
uv build --wheel --out-dir dist corpus
uv build --wheel --out-dir dist examples/planner_adapter
uv venv --no-project --python 3.13 corpus-env
uv pip install --python corpus-env "$(echo dist/ssrobot-0*.whl)[mujoco,planning]" "$(echo dist/ssrobot_planning_corpus-*.whl)[ssompl]" dist/ssrobot_planner_adapter_example-*.whl
py="corpus-env/bin/python -P -m ssrobot_planning_corpus"
$py run --adapter sscbirrt --out runs/sscbirrt
$py run --adapter ssompl --out runs/ssompl
$py run --adapter planner_adapter:make --processor rest_to_rest --out runs/planner_adapter
diff corpus/reports/0.2.0/sscbirrt/semantic.json runs/sscbirrt/semantic.json
```

`--adapter` is `sscbirrt` (`CBiRRT.from_package`, as the planner conformance kit builds
it), `ssompl` (`ssompl.make`), or any `module:factory`, called as
`factory(package, manipulator)` like the kit's. The named adapters run with the
`rest_to_rest` processor; give another adapter `--processor` if it returns only paths.
`--split development` or `--split evaluation` runs one split.

Verify and regenerate:

```sh
$py verify corpus/reports/0.2.0/ssompl
$py check corpus/reports/0.2.0/ssompl --adapter ssompl
$py planted --out runs/planted
diff corpus/reports/0.2.0/planted.json runs/planted/planted.json
$py crosscheck
```

- `verify DIR` needs no adapter. It judges every stored result and prepared command
  again with the oracle, checks that each prepared command is of the record's request
  and samples the result's own trajectory (timing a path-only result again with the
  recorded processor), and compares the verdicts and findings with `semantic.json`.
- `check DIR --adapter A` runs the adapter twice. The first `semantic.json` must be the
  committed bytes, the two runs must agree byte for byte in everything but
  `environment.json`, and the run must verify.
- `planted --out DIR` runs the planted-failure matrix below and writes `planted.json`.

### Adding an adapter

An adapter needs nothing from the corpus but a factory. CI runs the corpus unchanged
against the example adapter, `examples/planner_adapter`, installed as its own wheel, as
`--adapter planner_adapter:make --processor rest_to_rest`.

## The planted-failure matrix

`planted` runs the development split with sscbirrt, honest but for one planted fault,
and requires that exactly the target records change from the honest run, each flagged
`incorrect` or `invalid_problem`, or, for the tampered command, that `verify` names
exactly that record:

| Case | Planted fault | Caught by |
| --- | --- | --- |
| `collision` | a path through the pillar, with a forged valid report | the oracle (`collision`); preparation refuses it |
| `constraint` | a path tilting the tool 0.3 rad past the 0.05 rad constraint, forged valid | the oracle (`constraint`); preparation refuses it |
| `stale_request` | a result for an earlier snapshot, the crate elsewhere | `request_mismatch`; preparation refuses it (`snapshot_mismatch`) |
| `stale_world` | a corpus copy with one byte of the clutter scene changed | `world_mismatch` for every seed of the problem using it |
| `over_velocity` | a trajectory at ten times the velocity limits, forged valid | the result does not decode (`out_of_limits`); preparation refuses it, failing `description_limits` and `effective_rates` |
| `tampered_prepared` | a stored prepared command compiled from another timing of the same path | `verify`: `prepared_source_mismatch` |

## Committed reports

[`reports/0.2.0/`](reports/0.2.0/) holds, for corpus 0.2.0, each reference adapter's run
(`sscbirrt/`, `ssompl/`, `planner_adapter/`, each with its records), `planted.json`,
`geodude-equivalence.json`, and the script and log that generated them,
[`20261212T165437Z-corpus-reports.sh`](reports/0.2.0/20261212T165437Z-corpus-reports.sh)
and its `.log`. They were generated on Linux x86-64 with Python 3.13 from a clean
checkout of `1399bc8` and the wheels built from it. The script captured Geodude's world
again and found the committed bytes, ran the equivalence check, ran every adapter and
the planted matrix twice, and the two runs were byte-identical but for
`environment.json`. Every run verifies, the crosscheck agrees, and the corpus rebuilds
from its sources to the same bytes. The Geodude world and problems themselves were
captured and frozen on Linux by
[`capture/20261212T165341Z-geodude-capture.sh`](capture/20261212T165341Z-geodude-capture.sh),
whose `.log` lists every file's sha256.

Verdicts per problem, over seeds 0 to 4:

| Problem | sscbirrt | ssompl | example adapter |
| --- | --- | --- | --- |
| `eval-free-space` | 5 correct | 5 correct | 5 correct |
| `eval-allowed-contact` | 5 correct | 5 correct | 5 correct |
| `dev-free-space` | 4 correct, 1 incorrect | 5 correct | 5 incomplete (`timeout`) |
| `dev-clutter` | 4 correct, 1 incorrect | 5 correct | 5 incomplete (`timeout`) |
| `dev-constrained-cartesian` | 5 correct | 5 unsupported (`unsupported_constraint`) | 5 unsupported (`unsupported_constraint`) |
| `dev-held-object` | 4 correct, 1 incorrect | 5 correct | 5 incomplete (`timeout`) |
| `dev-allowed-contact` | 5 correct | 5 correct | 5 correct |
| `dev-continuous-joint` | 5 correct | 5 correct | 5 correct |
| `dev-infeasible` | 5 correct failures (`infeasible`) | 5 correct failures (`infeasible`) | 5 correct failures (`infeasible`) |
| `eval-geodude-clutter` | 5 correct | 5 correct | 5 incomplete (`timeout`) |
| `eval-geodude-held-object` | 5 correct | 5 correct | 5 correct |
| `eval-geodude-infeasible` | 5 correct failures (`infeasible`) | 5 correct failures (`infeasible`) | 5 correct failures (`infeasible`) |

The example adapter tries one straight line, so it times out wherever the line is
blocked, and neither it nor ssompl declares path constraints. The held-object problem's
straight line is free, so it solves that one. Every ur5_like record is the same as in
corpus 0.1.0's reports; only each report's corpus version and manifest sha256 changed.

sscbirrt's three incorrect records are real, and the Geodude problems add none. Each is a success whose own validation
reports say valid, but whose motion the oracle finds inside the 5 mm clearance of the
pillar: the right finger comes within 2.7 to 4.2 mm. In `dev-clutter` seed 3 the path
itself does; in `dev-free-space` and `dev-held-object` seed 2 the path keeps 5.09 mm
and the timed trajectory, which leaves the path to smooth it, comes within 3.1 mm.
sscbirrt's validator checks states up to 0.05 apart in joint-space distance
(`edge_resolution`, recorded in each result's `sscbirrt.options`); the oracle checks
every 0.01 rad in every joint. ssrobot's
preparation refuses all three: sscbirrt's own validator finds the 8 ms command invalid
(`compiled_motion`), so none could have executed.

### What repeats where

- On one machine, every file but `environment.json` repeats byte for byte.
- `semantic.json` is the same on two platforms only where the adapters return the same
  motions. On macOS arm64, sscbirrt plans `dev-free-space` and `dev-held-object` seed 2
  differently, and both are correct there; ssompl's command for seed 1 of the same two
  problems preserves its path's geometry there and not on Linux, a 1e-9 tolerance
  decided by round-off. Every other record, and every identity, is the same. CI compares
  with the committed Linux reports.
- The records add about 7 MB, 2.2 MB compressed, and `verify` needs them.
- The Geodude world makes the corpus wheel 568 kB, from 67 kB for 0.1.0.

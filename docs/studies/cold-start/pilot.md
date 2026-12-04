# Cold-start pilot

**Release candidate:** the ssrobot wheel and documentation at `8296d5e`, on macOS (Apple
silicon), with Python 3.13.
**Participants:** three agents, one per path, given only the task card, the wheel, and
the public documentation, in an empty directory. They were not people. This pass
rehearsed the [protocol](README.md) and found friction cheaply; it is not evidence for
any of #258's acceptance criteria.

## Outcomes

| Path | Outcome | Explanations |
| --- | --- | --- |
| 1. First motion | Completed. The replay showed one still frame, because the demo recorded only its start snapshot. | Named every file the run produced and what it holds; replayed through `open_bundle` and `materialize_world`, and through ssmjviser. |
| 2. An application | Completed on the first run, after finding the installed example package. | Distinguished the runtime (the backend adapter) from the context (the session that owns snapshots, preparation, and the trace), and planned the second motion from a new snapshot of where the first ended. |
| 3. A new robot | Completed, by going beyond the authoring guide: it added a MuJoCo profile and invented velocity and acceleration limits after planning refused the package `doctor` had passed. | Separated what the manifest adds (roles, commands, channels, rate limits, configurations, gripper positions, profiles) from what stays in the MJCF (structure, ranges, geometry, dynamics, actuators, constraints). |

## Findings

Severity is the participant's: *blocking*, *costly*, or *minor*.

| Path | Finding | Severity | Disposition |
| --- | --- | --- | --- |
| 1 | Nothing says how to replay the demo's output | costly | Fixed in #285: the demo prints the replay command; the README links replay |
| 1 | The demo's bundle replays as one frame | costly | Fixed in #285: a snapshot every 50 ms of the motion |
| 1 | The viewer's package name, `ssmjviser`, is given nowhere it is needed | costly | Fixed in #285 (`traces.md`) |
| 1 | The bundle's manifest file is not named; `assets/` is promised but absent | minor | Fixed in #285 |
| 1 | `contracts.md` gives TraceRecord version 1; traces are version 13 | minor | Fixed in #285 |
| 1 | Only Linux is verified, and macOS is not mentioned | minor | Already a limitation in [stack.md](../../stack.md#not-yet-covered) |
| 2 | Every example loads `examples/...`, which only a clone has | costly | Fixed in #285: `ssrobot.demo.example_files()` |
| 2 | `write_bundle(model="mujoco")` in `traces.md`; the model entry is `mjcf` | minor | Fixed in #285 |
| 2 | The README says the trace holds the planning result; no record kind does | minor | Fixed here: the `compiled` record holds the request and the planned trajectory |
| 2 | What `succeeded` certifies, for an arm that ended 0.01 rad from its goal | minor | Already documented: `goal_tolerance` in [mujoco.md](../../mujoco.md#trajectories) |
| 3 | No project layout before `init` | costly | Fixed in #286 (`authoring.md`) |
| 3 | `init` with defaults writes a package with no commands or channels, silently | costly | Fixed in #286: `init` notes it |
| 3 | The template question reads `Apply the 'commands' template? .` | minor | Fixed in #286 (a bug) |
| 3 | Nothing says a MuJoCo profile is needed to run | costly | Fixed in #286 (`authoring.md`) |
| 3 | `doctor` passed a package that planning refused (`undeclared_limits`) | costly | Fixed in #286: `doctor`'s `planning` check |
| 3 | `inspect NAME` read a local directory of that name, unannounced | minor | Fixed in #286 |
| 3 | Tool frame and end-effector frame not distinguished | minor | Fixed in #286 |
| 3 | How to declare a gripper whose fingers share one actuator | minor | Fixed in #286 (`packages.md`) |
| 3 | Gripper calibration needs a repository script the wheel does not ship | costly | Fixed after the pilot (#287): `python -m ssrobot.mujoco.calibrate` |
| 3 | The text of `inspect` is too thin to check what loaded | minor | Not changed: `--json` is the complete report, which `authoring.md` now says |
| 3 | No installed tool measures a gripper's completion thresholds | minor | Open: the thresholds describe the hand, so they come from its specification or measurement, not from ssrobot |

## Not yet known

Agents read documentation fast and completely, and they know general robotics
vocabulary. People will stop at different places: in longer pages, at unfamiliar terms
such as *snapshot* and *TSR*, and at install problems on their own machines. The first
pass with people, on a release candidate with these fixes, is the evidence #258 asks for.

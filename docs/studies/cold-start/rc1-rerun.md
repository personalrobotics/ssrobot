# Release-candidate rerun: 0.1.0rc1

**Release candidate:** `ssrobot 0.1.0rc1`, installed from TestPyPI (wheel sha256
`f1505e34138765d81f2653dca4cab2fe6313f14e37a9f6bb2751fd960f661231`, the file the
release report for `v0.1.0rc1` names), with its README and `docs/` at `f1299ee`.
MuJoCo 4.0.1, sscbirrt 4.0.0, ssik 8.2.0, sstsr 4.5.0, ssmjviser 1.3.0; macOS 26.6.2
on Apple silicon, Python 3.13.3, in a clean environment with no checkout.
**Participant:** one agent already familiar with the project, on 2026-12-06. This is
the focused check #34 requires of a candidate: it reruns the three steps where the
December rehearsal stalled ([#258](https://github.com/personalrobotics/ssrobot/issues/258)).
It is not evidence for #258's acceptance criteria, which need people unfamiliar with
the implementation.

## Outcomes

| Step | Outcome |
| --- | --- |
| Demo output to browser playback | Completed as printed. `python -m ssrobot.demo` succeeded (1,071 trace records) and printed two steps. Step 1 converted the bundle (22 frames over 1.064 s). Step 2 served the recording and printed `Open http://127.0.0.1:8000/?playbackPath=/recording.viser`. In Chrome (headless, software WebGL) the page loaded only the player and the recording, with no websocket and no console errors. Play advanced the timeline, pause held it for 1 s, and scrubbing to 0.26 s, 0.80 s, and 0.10 s moved the arm and the `t = …` label with it. Ctrl+C stopped the server with exit status 0. |
| Short editable example and refusal guidance | Completed. The README's example printed `succeeded native 1.01 s` and the trace's record kinds. With `GOAL = (0.0, 0.0, 0.0)` it was refused, as the README says, with `execution_unready: compiled_motion: the command as executed: collision at segment 401 at 1 (right_finger/box -0.34 mm)`. The planning guide's [When a plan is refused](../../planning.md#when-a-plan-is-refused) example printed exactly its documented output: the refusal, then `infeasible` at 5 mm clearance, then the package's `home` succeeding at 5 mm. |
| Authoring guide to a motion by installed name | Completed. The `bench_arm` package authored in the rehearsal was built (`uv build`), passed `ssrobot doctor … --wheel` on all six checks, and was installed with `pip install dist/bench_arm_robot-*.whl`. From the project directory, `ssrobot inspect bench_arm_robot` read the installed package (`robot bench_arm  description 6df4d9585144`). The guide's `load_installed_package` example printed `bench_arm 6df4d9585144`, the same name and fingerprint, and `load_package("bench_arm_robot")` failed with `missing_file`, as the guide explains. The arm then planned and moved (`succeeded native 1.32 s`). |

## Findings

| Step | Finding | Severity | Disposition |
| --- | --- | --- | --- |
| Playback | The converter prints viser's banner, with an `http://127.0.0.1:<port>` URL of a server that has already stopped, before the `Play it:` line | minor | [mj_viser#79](https://github.com/personalrobotics/mj_viser/issues/79) |
| Refusal | The refusal reaches the reader as a traceback; its last line names the code and the witness | minor | As documented: `execute` raises `ValidationError` |
| Authoring | From the directory that holds the project, `inspect bench_arm_robot` read the project folder of that name and failed with `missing_file`, without mentioning the installed package | minor | [#302](https://github.com/personalrobotics/ssrobot/issues/302); the guide's own path, from inside the project, works |

None of these blocks a step, so none is a release blocker.

# Conformance artifacts

The runtime conformance scenario (`ssrobot.conformance`), run on every runtime, as the
M2 milestone's evidence (#19):

- `replay/`: `ReplayRuntime` on a manual clock: `trace.jsonl` and `conformance-report.json`.
- `replay_external/`: `ReplayRuntime` standing in for hardware on an external clock.
- `mujoco/`: `MujocoRuntime` on the MuJoCo conformance robot and scene
  (`ssrobot/mujoco/conformance_robot/`): `bundle/`, a run bundle of its trace, robot, and
  scene (`ssrobot.open_bundle`), and `conformance-report.json`.

Regenerate them, or verify these, with the `mujoco` extra installed:

```
python -m ssrobot.mujoco.conformance --out conformance/
python -m ssrobot.mujoco.conformance --check conformance/
```

`--check` regenerates every run twice and requires the same checks with the same
outcomes as the committed report, none failed, artifacts that read strictly (the bundle
verifies, the trace reads), and the two regenerations byte-identical. It does not
compare bytes with the committed run, since a simulator's last bits may differ across
platforms. CI runs it from the installed wheel.

## Planner adapters

`planner/` holds the planner conformance kit's reports (`ssrobot.planner_conformance`,
#260), one directory per adapter, each with `planner-conformance-report.json`:

- `planner/sscbirrt/`: `--adapter sscbirrt` with the `mujoco` and `planning` extras, so
  sscbirrt has ssik kinematics and every check applies. All 19 pass.
- `planner/example/`: the example adapter, `examples/planner_adapter`, installed as its
  own distribution, with `--processor rest_to_rest`. Its 14 declared checks pass, and
  cancellation and the four region checks are not applicable.

- `planner/comparison/`: not a conformance report. It is the semantic comparison of one
  application request planned and executed with sscbirrt and with ssompl, with the
  snapshot and request both runs used (`examples/planner_comparison`, whose README
  explains it and gives the commands that regenerate and verify it). CI's
  `planner-conformance` job regenerates it from the built wheels and requires the same
  bytes.

The runtime commands above leave `planner/` alone. Regenerate or verify these from a
clean environment with the built wheels, from the repository root:

```
uv build --wheel --out-dir dist
uv build --wheel --out-dir dist examples/planner_adapter
uv venv --no-project planner-mujoco
uv pip install --python planner-mujoco "$(echo dist/ssrobot-*.whl)[mujoco,planning]"
planner-mujoco/bin/python -m ssrobot.planner_conformance --adapter sscbirrt --out conformance/planner/sscbirrt
planner-mujoco/bin/python -m ssrobot.planner_conformance --adapter sscbirrt --check conformance/planner/sscbirrt
uv venv --no-project planner-example
uv pip install --python planner-example "$(echo dist/ssrobot-*.whl)[planning]" dist/ssrobot_planner_adapter_example-*.whl
planner-example/bin/python -m ssrobot.planner_conformance --adapter planner_adapter:make --processor rest_to_rest --out conformance/planner/example
planner-example/bin/python -m ssrobot.planner_conformance --adapter planner_adapter:make --processor rest_to_rest --check conformance/planner/example
```

`--check` regenerates the report twice and requires the same checks with the same
outcomes as the committed one, none failed, the same adapter, planner, processor,
validator, robot, snapshot, world, and contract, and the two regenerations
byte-identical. Like the runtime check, it does not compare bytes with the committed
report. The example's environment has no MuJoCo, which the kit does not need. CI's
`planner-conformance` job runs both checks from the wheels it built.

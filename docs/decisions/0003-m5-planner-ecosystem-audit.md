# 0003: M5 planner ecosystem audit

- Status: accepted
- Date: 2026-12-31
- Issue: #264, the review gate at the close of M5

## Context

M5 added a planner-adapter conformance kit (#260), a second, independent adapter, ssompl
(#261), and a planning corpus released as a GitHub bundle (#262). It also produced
releases 0.1.1 to 0.1.3, and release pipelines for ssrobot, ssompl, ssgrasping and the
corpus. The milestone consolidation gate in [architecture.md](../architecture.md)
applies. This audit repeats [0001](0001-m1-public-api-audit.md)'s measures. It also
reviews the release automation, the committed artifacts, the documentation owners and
the legacy code that M1 left to #30.

#263 and #258 need people from outside the lab, so this audit does not close M5.
Nor does it decide #322. That issue left M5 because its only consumer, a native OMPL
checker (personalrobotics/ssompl#2), is not yet needed.

## Method

The audit read ssrobot at a615017, ssompl at 44bde4f, ssgrasping at e469cf1 and Geodude
at 8c4fe4a, each its `main`. The public surface was measured from the wheel built at
a615017 and installed in a clean environment:

```sh
uv build --out-dir dist && uv venv --no-project clean && uv pip install --python clean dist/*.whl
clean/bin/python scripts/check_core_imports.py --installed --report imports.json
```

The consumers of each public name and module were found by search across the four
repositories. CI times come from run 51463473764 (ssrobot `main`) and the latest runs of
the other pipelines.

## Measures

| Measure | M1 | M5 |
| --- | --- | --- |
| Top-level public names | 87 | 177, unchanged since v0.1.0; M5 added none |
| Public modules beyond the top level | `ssrobot.conformance` | also `ssrobot.planning_contracts`, `ssrobot.planner_conformance` (and `.world`), `ssrobot.mujoco`, `ssrobot.planning` |
| Runtime dependencies, base install | 0 | 0; `planning` and `mujoco` are extras |
| Third-party modules loaded by `import ssrobot` and every core submodule | none | none, and the kit loads none |
| Tests (`def test_`) | — | ssrobot 132, ssompl 2, ssgrasping 12 |
| CI wall time, ssrobot `main` | — | 15.6 min, of which `planner-conformance` takes 15.0 |

The `planning` extra installs about 160 MB (sscbirrt, ssik, sstsr, numpy, scipy, cython,
sympy). The `mujoco` extra brings in MuJoCo's viewer stack through the `mujoco`
package. The concepts an ordinary user needs and the lines in the reference task were
not re-measured.

## Decisions

**Kept, with two or more consumers.** These have outside users:

- the kit, its report schema, its command, and `PlannerCapabilities.cancellation`:
  ssrobot's own reports, `examples/planner_adapter`, and ssompl;
- `RestToRestProcessor`: Geodude, ssompl and the kit;
- `ssrobot.demo.example_files`: `examples/planner_comparison` and ssgrasping;
- the `sscbirrt.options` diagnostic: the comparison and Geodude's evidence.

**Kept, single consumer, provisional.** `ssrobot.planner_conformance.world` is used
outside ssrobot only by ssompl's tests. `CBiRRT.MEMBERSHIP_TOLERANCE`, `INSET_BANDS` and
`CONSTRAINT_BAND` are used only by ssrobot. All of them are provisional, so they can
change without deprecation.

**Fixed with this record:**

- The dependency gate prohibited the distribution name `sstsr`, but sstsr is imported as
  `tsr`, so a core `import tsr` passed. The gate now prohibits `tsr`. With the module
  imported in core, it fails, at runtime and in source. The `planning` and `mujoco`
  integrations already allowed `tsr`.
- release.yml's checklist now says to regenerate the corpus's sscbirrt reports with
  each version. They record ssrobot's version, and CI compares them byte for byte. The
  next release would otherwise fail CI with no written step to fix it.
- README no longer says sscbirrt is the only planner adapter, and `docs/stack.md` names
  ssgrasping 0.1.1.

**Follow-ups.** Each is an improvement, not a blocking defect:

| Issue | Finding |
| --- | --- |
| #343 | contracts.md's public-surface list omits 8 top-level names, `ssrobot.demo` and the kit's command, and the kit's `__all__` omits names the docs import |
| #344 | `RestToRestProcessor` is standard library only, but needs the 160 MB `planning` extra |
| #345 | Release scripts are copied into ssompl and ssgrasping and have drifted. The corpus guard checks PyPI. One TestPyPI path can't deploy. Planner reports don't compare ssrobot's version |
| #346 | CI plans each corpus adapter three times |
| #347 | The kit, the planner contract and the release procedures are each explained in two places |

**Accepted exception.** 0.1.3 changed the default `position_tolerance` of
`plan_to_end_effector_offset` from 1e-3 to 3e-3. That method is a `ManipulatorView`
method, which the support policy classes as supported, and the change shipped without a
deprecation release. The old default plans a 1 mm line, which #338 refuses as
`constraint_width`. Keeping the old default would have made every default call fail.
The CHANGELOG records the change.

## Legacy code

#30 closed with Geodude's 4.0 cutover, and the migration ledger in
personalrobotics/geodude#213 records what it replaced, removed and deferred:

| Code | Disposition |
| --- | --- |
| mj_manipulator | Retired: archived after the cutover (mj_manipulator#182) |
| mj_manipulator_ros | Archived. Its replacement, `Ros2Runtime`, is M7 (#35) |
| mj_environment | Not archived and still maintained. No consumer found in Geodude, ada_mj, ssgrasping, mj_assembly, mj_franka, mj_viser or ada_assets, and Geodude, ada_mj and ssgrasping each forbid importing it. Undecided |
| asset_manager | Retained: prl_assets reads its metadata format and pins it |

## Open decisions

These are for the maintainer, and the gate requires them before M6 starts:

- **mj_environment.** Archive it, or name the consumer that keeps it.
- **Milestone M4.** Close it. Its 16 issues are all closed, and v0.1 shipped.
- **Unmilestoned issues to close, defer or schedule:**
  - stale evidence: #173 measured MuJoCo 3 and sscbirrt 3.11;
  - speculative work with no named consumer: #71, #66, #176, #118, #119;
  - parked behind other work: #156 waits on ssgrasping#7, #143 behind #242;
  - real defects needing a milestone: #231, #302, #308.
- **Branch protection.** `main` requires no status checks. A `corpus-v*` tag can
  therefore be cut on a commit whose CI failed, because the corpus release runs only its
  own checks. Make CI required, or record that keeping `main` green is a discipline.

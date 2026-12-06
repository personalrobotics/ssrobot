# Changelog

Each release's changes to the public surface, classified as
[Stability before 1.0](docs/contracts.md#stability-before-10) describes. A release's
section names its known limitations; the release report repeats them with the exact
artifacts they apply to.

## 0.1.0 — Unreleased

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

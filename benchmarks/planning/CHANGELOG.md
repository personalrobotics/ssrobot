# Changelog

The changes to `ssrobot-planning-corpus`, released apart from ssrobot as a bundle on a
`corpus-v*` GitHub Release ([Releasing](README.md#releasing)). A release's section names its known
limitations, and the release report repeats them with the exact files they apply to.

## 0.4.0 — 2026-12-23

The first release of the corpus: frozen planning problems, an oracle independent of
every adapter's validator, and semantic reports of what an adapter did with each
problem ([README](README.md)). It is one bundle on the GitHub Release, not a PyPI
package: the corpus wheel, `requirements.txt` with every dependency pinned by hash from
PyPI (ssrobot 0.1.3, ssompl 0.1.0), the reference reports, and `reproduce.py`, which
installs them into a new environment and checks every report
([Install a release](README.md#install-a-release)).

- **Problems.** 14 problems, 7 of them in the evaluation split, each run at seeds 0 to
  4: nine on the `ur5_like` example arm by a table and a pillar, three on Geodude's
  right arm in a frozen copy of its recycling scene, and two on ADA's arm in ssrobot's
  reference ADA scene. They cover free space, clutter, constrained Cartesian motion
  (a TSR path constraint), a held object, an allowed contact, a continuous joint, and
  infeasible goals. Every problem's start is valid by the oracle, every feasible goal
  valid, every infeasible goal in collision with what it names, and every straight line
  declared blocked is blocked; `tools/freeze.py` fails otherwise, and now also when a
  pair the oracle leaves out as rigid overlaps at a problem's start.
- **Worlds.** Geodude's and ADA's worlds are their pinned packages with collision
  geometry only, captured by `capture/`, with each source's commit, each file's
  sha256, and an equivalence check against the original world (every signed distance
  identical at 600 states). `licenses/NOTICE.md` lists every third-party file with its
  license.
- **Oracle.** Its own MuJoCo model of each problem's world: every admitted pair's signed
  distance at states 0.01 rad apart, joint limits, and path-constraint regions. It
  reports the closest environment pair and the closest self pair, and leaves out pairs
  the motion cannot change.
- **Commands.** `python -m ssrobot_planning_corpus` `run`, `verify` (no adapter needed),
  `check` (regenerate twice and compare), `planted` (the planted-failure matrix) and
  `crosscheck` (the oracle against the planner conformance kit's reference world).
  Adapters: sscbirrt, ssompl (the `ssompl` extra), or any `module:factory`.
- **Reports.** Report schema 2: `semantic.json` (verdicts, codes, identities),
  `report.json` (measurements and costs), `environment.json` (timing and versions,
  labelled nondeterministic), and each record's result and prepared command. The
  committed reports for corpus 0.4.0 are in the repository's
  `benchmarks/planning/reports/0.4.0/`, and the bundle carries them.
- **Versioning.** Evaluation problems are append-only: one dropped or changed needs a
  breaking version, and any change to the corpus's files a new minor number
  (`tools/append_only.py`, against the last `corpus-v*` tag).

### Known limitations

- Capture and freezing reproduce their bytes on Linux x86-64 only. The worlds were
  captured and the corpus frozen there; `capture/*_world.py check` and
  `tools/freeze.py --check` compare byte for byte only there.
- On macOS arm64, MuJoCo's forward kinematics and inertia arithmetic differ in their last
  bits: a freeze there differs in the held objects' poses and the path constraint's
  orientation, a capture in the added inertials, and `report.json`'s floats in their last
  bits. `semantic.json` differs where the adapters return other motions: sscbirrt plans
  `dev-free-space` and `dev-held-object` seed 2 differently, both correct, and ssompl's
  command for seed 1 of the same two problems preserves its path's geometry there and
  not on Linux, a 1e-9 tolerance decided by round-off. The committed reports are
  Linux's.
- sscbirrt's committed reports hold five `incorrect` records, motions its own
  validation calls valid that the oracle does not. All come inside the clearance or
  into the environment between the states sscbirrt checks: `dev-free-space`,
  `dev-clutter` and `dev-held-object` (2.7 to 4.2 mm inside the 5 mm clearance of the
  pillar), and `eval-geodude-held-object` seeds 0 and 4 (the gripper's follower 5.1 to
  7.4 mm into the bin)
  ([personalrobotics/sscbirrt#295](https://github.com/personalrobotics/sscbirrt/issues/295)).
  ssrobot's preparation refuses all five. Two more, which left
  `eval-ada-constrained-cartesian`'s path constraint
  ([personalrobotics/sscbirrt#296](https://github.com/personalrobotics/sscbirrt/issues/296)),
  are correct since ssrobot 0.1.3 keeps a path constraint exactly
  (personalrobotics/ssrobot#338).
- ADA's world ships vendor CAD with no published redistribution terms (the Jetson
  Nano, the ROBOTIS FR12 frames, XC430 and U2D2, the Resense Hex21) and the
  wheelchair's convex parts. ADA's maintainer cleared them for redistribution on
  2026-10-10, which covers this distribution; `licenses/NOTICE.md` records
  each mesh's source and its license or clearance.
- The problems are few and chosen to exercise ssrobot's planning contract, not to
  sample tasks: the corpus ranks no planner, and its times and memory are one
  machine's.

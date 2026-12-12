"""One application request, planned by sscbirrt or by ssompl on the same snapshot.

``python -m planner_comparison run --planner NAME --out DIR`` is an ordinary ssrobot
application. It opens the ``ur5_like`` example arm in MuJoCo beside a pillar, captures one
snapshot, and builds one configuration-goal request through the manipulator view. It
plans the request with the planner ``NAME`` names, prepares the result, executes it to
completion, and writes the trace, a run bundle, and ``run.json`` to the new directory
``DIR``. It also asks the same planner for a pose goal in the same snapshot, the
backend-specific refusal a comparison needs, and records the typed outcome.

``PLANNERS`` is the only code that knows which planner runs: it maps each name to the
planner and the processor its results need. Nothing else branches on the planner.

``python -m planner_comparison compare RUN RUN --out DIR`` reads two such runs, one per
planner, verifies each run bundle, and writes their semantic comparison,
``comparison.json``, beside the snapshot and request both runs used: the same snapshot
and request, and for each planner its result's provenance, status, evidence,
preparation and execution, never its path or timings. Equal inputs give byte-identical
comparisons. See README.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import ssrobot
from ssrobot import (
    CapabilityError,
    ConfigurationGoal,
    ExecutionState,
    Planner,
    PlanResult,
    PoseGoal,
    TraceKind,
    TrajectoryProcessor,
)
from ssrobot.demo import example_files
from ssrobot.mujoco import MujocoRuntime
from ssrobot.planning_contracts import planned

__all__ = ["PLANNERS", "compare", "main", "run"]

SCENE = Path(__file__).resolve().parent / "pillar.xml"
MANIPULATOR = "arm"

HALF_PI = 1.5707963267948966
GOAL = (1.0, -HALF_PI, HALF_PI, -HALF_PI, -HALF_PI, 0.0)
"""Home turned 1 rad toward the pillar's far side (``AROUND_GOAL`` in
``ssrobot.planner_conformance``). The arm starts at home, so the straight line between
them passes through ``THROUGH`` with the hand in the pillar."""

THROUGH = (0.5, *GOAL[1:])
"""The straight line's midpoint: the hand inside the pillar."""

CLEARANCE_M = 0.005
"""The clearance the motion keeps. Not 20 mm: at every configuration the ur5_like base is
within 7.2 mm of the shoulder housing, which MuJoCo does not parent-filter."""

SEED = 0
TIMEOUT_S = 10.0
VELOCITY_SCALING = 0.5
GOAL_TOLERANCE = 0.01
"""The runtime's goal tolerance, rad: how close each joint must end to the command's last
waypoint for the execution to succeed, and to the goal for ``reached_goal``."""
POSE_TOLERANCES = (1e-3, 1e-2)
"""The pose goal's position (m) and rotation (rad) tolerances."""
MAX_TICKS = 20_000
SHARED = ("snapshot.json", "request.json")
"""The files every run writes that must be byte-identical: the snapshot and the request."""


def _sscbirrt(package: ssrobot.RobotPackage) -> tuple[Planner, TrajectoryProcessor | None]:
    from sscbirrt import CBiRRTConfig

    from ssrobot.planning import CBiRRT

    # sscbirrt times its own motion, so it needs no processor.
    return CBiRRT.from_package(package, MANIPULATOR, config=CBiRRTConfig()), None


def _ssompl(package: ssrobot.RobotPackage) -> tuple[Planner, TrajectoryProcessor | None]:
    from ompl import util as ou
    from ssompl import OmplOptions, OmplPlanner

    from ssrobot.planning import RestToRestProcessor

    ou.setLogLevel(ou.LOG_WARN)  # OMPL logs each plan's progress to stdout by default
    options = OmplOptions(planner="RRTConnect", simplify="reduce", resolution=0.01)
    # ssompl returns a geometric path; the rest-to-rest processor times it.
    return OmplPlanner(package.description, options), RestToRestProcessor()


PLANNERS: dict[str, Callable[[ssrobot.RobotPackage], tuple[Planner, TrajectoryProcessor | None]]]
PLANNERS = {"sscbirrt": _sscbirrt, "ssompl": _ssompl}
"""Adapter construction and its explicit configuration: the application's only
planner-specific code."""


def run(name: str, out: Path) -> dict[str, Any]:
    """Plan, prepare and execute the request with the planner ``name``, into the new
    directory ``out``, and return ``run.json``."""
    package_dir, _ = example_files("ur5_like")
    package = ssrobot.load_package(package_dir)
    planner, processor = PLANNERS[name](package)
    runtime = MujocoRuntime(package, scene=SCENE, goal_tolerance=GOAL_TOLERANCE)

    out.mkdir(parents=True)
    trace_path = out / "trace.jsonl"
    with (
        ssrobot.JsonlTrace(trace_path) as trace,
        ssrobot.RobotContext(package.description, runtime, sinks=[trace]) as ctx,
    ):
        arm = ctx.manipulator(MANIPULATOR)
        snapshot = ctx.snapshot()
        options: dict[str, Any] = {
            "snapshot": snapshot,
            "clearance_m": CLEARANCE_M,
            "seed": SEED,
            "timeout_s": TIMEOUT_S,
            "velocity_scaling": VELOCITY_SCALING,
        }
        goal = ConfigurationGoal(configurations=(GOAL,))
        request = arm.request(goal, **options)
        scene = ctx.planning_scene(snapshot, arm.group, clearance_m=CLEARANCE_M)
        straight_line_blocked = not scene.is_valid(THROUGH)

        # The backend-specific refusal, asked before anything moves, in the same snapshot:
        # the goal configuration's tool pose, as a pose goal.
        assert arm.frame is not None  # the ur5_like arm's hand has a frame
        pose = scene.forward_kinematics(GOAL, arm.frame)
        pose_goal = PoseGoal(
            pose=pose, position_tolerance=POSE_TOLERANCES[0], rotation_tolerance=POSE_TOLERANCES[1]
        )
        pose_request = arm.request(pose_goal, **options)
        pose_probe = {
            "request": pose_request.fingerprint(),
            "declared_goals": sorted(str(g) for g in planner.capabilities(pose_request).goals),
            "context_plan": _attempt(
                lambda: ctx.plan(
                    pose_request, snapshot=snapshot, planner=planner, processor=processor
                )
            ),
            "adapter_plan": _attempt(lambda: planned(planner, pose_request, scene)),
        }

        result = ctx.plan(request, snapshot=snapshot, planner=planner, processor=processor)
        if not result.succeeded:
            raise ssrobot.SsrobotError("plan_failed", f"the plan {result.status.value}")
        prepared = ctx.prepare(result, planner=planner, processor=processor)
        execution = ctx.execute(result, planner=planner, processor=processor)
        status = ctx.run_until(execution, max_ticks=MAX_TICKS)
        final = ctx.snapshot()

    bundle_path = out / "bundle"
    ssrobot.write_bundle(
        bundle_path,
        trace=trace_path,
        package=package,
        model="mjcf",
        scene=SCENE,
        scene_root=SCENE.parent,
    )
    (out / "snapshot.json").write_text(ssrobot.dumps(snapshot) + "\n", encoding="utf-8")
    (out / "request.json").write_text(ssrobot.dumps(request) + "\n", encoding="utf-8")
    (out / "result.json").write_text(ssrobot.dumps(result) + "\n", encoding="utf-8")
    joints = request.joints
    reached = max(
        abs(final.positions[final.joints.index(j)] - g) for j, g in zip(joints, GOAL, strict=True)
    )
    report: dict[str, Any] = {
        "planner": name,
        "robot": package.description.name,
        "scene_sha256": _sha256(SCENE),
        "snapshot": snapshot.fingerprint(),
        "request": {
            "fingerprint": request.fingerprint(),
            "goal": [list(q) for q in goal.configurations],
            "clearance_m": request.clearance_m,
            "seed": request.seed,
            "timeout_s": request.timeout_s,
            "velocity_scaling": VELOCITY_SCALING,
        },
        "straight_line_blocked": straight_line_blocked,
        "result": _result(result),
        "processor": None if processor is None else type(processor).__name__,
        "preparation": {
            "fingerprint": _fingerprint(prepared),
            "checks": [{"name": c.name, "passed": c.passed} for c in prepared.checks],
            "source_valid": prepared.source_validation.valid,
            "command_valid": prepared.compiled_validation.valid,
            "geometry_preserved": prepared.geometry_preserved,
        },
        "execution": {
            "state": status.state.value,
            "goal_tolerance": GOAL_TOLERANCE,
            "largest_joint_error": reached,
            "reached_goal": reached <= GOAL_TOLERANCE,
        },
        "pose_goal": pose_probe,
        "trace_sha256": _sha256(trace_path),
        "bundle_manifest_sha256": _sha256(bundle_path / "bundle.json"),
    }
    (out / "run.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _attempt(plan: Callable[[], PlanResult]) -> dict[str, Any]:
    """How one planning call ended: a result's status and first diagnostic that is not a
    backend's options (namespaced, as ``compare`` reads them), or the refusal the
    contract raises before planning."""
    try:
        result = plan()
    except CapabilityError as e:
        return {"outcome": "refused", "error": type(e).__name__, "code": e.code}
    first = next((d.code for d in result.diagnostics if "." not in d.code), None)
    return {"outcome": "result", "status": result.status.value, "code": first}


def _result(result: PlanResult) -> dict[str, Any]:
    """What a result records about itself, without its motion's shape."""
    return {
        "planner": result.planner,
        "backend": result.backend,
        "status": result.status.value,
        "diagnostics": [{"code": d.code, "message": d.message} for d in result.diagnostics],
        "path": result.path is not None,
        "trajectory": result.trajectory is not None,
        "validation": [
            {
                "subject": v.subject.value,
                "valid": v.valid,
                "validator": v.validator.implementation,
                "policy": v.validator.policy.name,
                "guarantee": v.validator.policy.guarantee.value,
            }
            for v in result.validation
        ],
    }


def compare(runs: Sequence[Path]) -> dict[str, Any]:
    """The semantic comparison of one run per planner. Each run's bundle is verified, and
    its trace must show the run's own snapshot and request compiled, submitted, and
    succeeded."""
    reports = [json.loads((r / "run.json").read_text(encoding="utf-8")) for r in runs]
    names = sorted(r["planner"] for r in reports)
    if names != sorted(PLANNERS):
        raise SystemExit(f"expected one run per planner, {sorted(PLANNERS)}; got {names}")
    for name in SHARED:
        if len({(r / name).read_bytes() for r in runs}) != 1:
            raise SystemExit(f"the runs' {name} differ")
    common = ("robot", "scene_sha256", "snapshot", "request", "straight_line_blocked")
    first = reports[0]
    per_planner: dict[str, Any] = {}
    for path, report in sorted(zip(runs, reports, strict=True), key=lambda p: p[1]["planner"]):
        for key in common:
            if report[key] != first[key]:
                raise SystemExit(f"{path}: its {key} differs from {runs[0]}'s")
        result = report["result"]
        per_planner[report["planner"]] = {
            "planner": result["planner"],
            "backend": result["backend"],
            "options": [d for d in result["diagnostics"] if "." in d["code"]],
            "status": result["status"],
            "motion": {"path": result["path"], "trajectory": result["trajectory"]},
            "validation": result["validation"],
            "processor": report["processor"],
            "preparation": {k: v for k, v in report["preparation"].items() if k != "fingerprint"},
            "execution": {
                k: v for k, v in report["execution"].items() if k != "largest_joint_error"
            },
            "bundle": _bundle(path / "bundle", report),
            "pose_goal": {k: v for k, v in report["pose_goal"].items() if k != "request"},
        }
    return {
        "robot": first["robot"],
        "scene_sha256": first["scene_sha256"],
        "snapshot": first["snapshot"],
        "request": first["request"],
        "pose_request": _same([r["pose_goal"]["request"] for r in reports], "pose request"),
        "straight_line_blocked": first["straight_line_blocked"],
        "planners": per_planner,
    }


def _bundle(path: Path, report: dict[str, Any]) -> dict[str, Any]:
    """What the run bundle itself shows, read back after verifying it."""
    bundle = ssrobot.open_bundle(path)
    snapshots = [r.payload for r in bundle.records if r.kind is TraceKind.SNAPSHOT]
    compiled = [r.payload for r in bundle.records if r.kind is TraceKind.COMPILED]
    submitted = [r.payload for r in bundle.records if r.kind is TraceKind.SUBMITTED]
    statuses = [r.payload for r in bundle.records if r.kind is TraceKind.STATUS]
    if len(compiled) != 1 or len(submitted) != 1:
        raise SystemExit(f"{path}: expected one compiled and one submitted record")
    prepared, submission = compiled[0], submitted[0]
    assert isinstance(prepared, ssrobot.PreparedTrajectory)
    assert isinstance(submission, ssrobot.Submission)
    terminal = [s for s in statuses if isinstance(s, ssrobot.ExecutionStatus)][-1]
    return {
        "verifies": True,  # open_bundle raises otherwise
        "snapshot_recorded": any(
            isinstance(s, ssrobot.SceneSnapshot) and s.fingerprint() == report["snapshot"]
            for s in snapshots
        ),
        "compiled_request_matches": prepared.request.fingerprint()
        == report["request"]["fingerprint"],
        "compiled_is_the_preparation": _fingerprint(prepared)
        == report["preparation"]["fingerprint"],
        "submission_names_it": submission.prepared == _fingerprint(prepared)
        and submission.snapshot == report["snapshot"],
        "terminal_state": terminal.state.value,
    }


def _same(values: list[str], what: str) -> str:
    if len(set(values)) != 1:
        raise SystemExit(f"the runs' {what}s differ: {values}")
    return values[0]


def _fingerprint(record: ssrobot.PreparedTrajectory) -> str:
    """A record's fingerprint as ssrobot computes it, for a record that has no
    ``fingerprint()``: SHA-256 of its canonical JSON, keys sorted, no spaces."""
    canonical = json.dumps(json.loads(ssrobot.dumps(record)), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m planner_comparison", description=__doc__.split("\n\n")[0]
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="plan, execute and record with one planner")
    run_parser.add_argument("--planner", choices=sorted(PLANNERS), required=True)
    run_parser.add_argument("--out", type=Path, required=True, help="a new directory")
    compare_parser = commands.add_parser("compare", help="compare one run per planner")
    compare_parser.add_argument("runs", type=Path, nargs=2)
    compare_parser.add_argument(
        "--out", type=Path, required=True, help="the directory for the comparison"
    )
    args = parser.parse_args(argv)

    if args.command == "run":
        try:
            report = run(args.planner, args.out)
        except ssrobot.SsrobotError as e:
            print(f"error {e.code}: {e.message}", file=sys.stderr)
            return 1
        execution = report["execution"]
        print(
            f"{args.planner}: {report['result']['status']}, executed {execution['state']}, "
            f"reached the goal: {execution['reached_goal']}; see {args.out}"
        )
        succeeded = execution["state"] == ExecutionState.SUCCEEDED.value
        return 0 if succeeded and execution["reached_goal"] else 1

    comparison = compare(args.runs)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "comparison.json").write_text(
        json.dumps(comparison, indent=2) + "\n", encoding="utf-8"
    )
    for name in SHARED:
        (args.out / name).write_bytes((args.runs[0] / name).read_bytes())
    print(f"wrote {', '.join(['comparison.json', *SHARED])} to {args.out}")
    return 0

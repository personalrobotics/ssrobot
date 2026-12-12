"""The planted-failure matrix: does the corpus catch what it claims to catch?

Each case runs the development split with sscbirrt, honest except for one planted fault
in one record, or plants the fault in the files a run left behind, and must change that
record, and flag it, and nothing else:

1. ``collision``: a path through the pillar, with a forged valid report.
2. ``constraint``: a path that tilts the tool past the path constraint, forged valid.
3. ``stale_request``: a result planned for an earlier snapshot, with the crate
   elsewhere: a request that is not the problem's.
4. ``stale_world``: a copy of the corpus with one byte of a scene changed.
5. ``over_velocity``: a trajectory timed at ten times the velocity limits, forged
   valid, which ssrobot's preparation refuses.
6. ``tampered_prepared``: a stored prepared command replaced by one compiled from
   another timing of the same path, so it does not sample the result's trajectory;
   ``verify`` must catch it.

A wrapper planner plants 1, 2, 3 and 5, as the planner conformance kit's tests do. The
honest run's own flagged records are the baseline; a case is caught when exactly its
target records differ from the baseline, and each of them is flagged.
"""

from __future__ import annotations

import dataclasses
import json
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ssrobot import (
    EffectiveLimits,
    GeometricPath,
    MotionValidation,
    ObjectState,
    PlanningRequest,
    PlanResult,
    PlanStatus,
    Pose,
    RobotPackage,
    dumps,
    loads,
)
from ssrobot.mujoco import MujocoRuntime
from ssrobot.planning import RestToRestProcessor
from ssrobot.planning_contracts import (
    PathInterpolation,
    Planner,
    ValidationSubject,
    path_identity,
    trajectory_identity,
)
from ssrobot.preparation import prepare
from ssrobot_planning_corpus._corpus import Corpus, Problem, read_corpus
from ssrobot_planning_corpus._run import (
    PREPARED,
    RECORDS,
    RESULT,
    SEMANTIC,
    Adapter,
    load,
    run,
    verify,
)

INNER = "ssrobot.planning._cbirrt:conformance_adapter"
SPLIT = "development"
FLAGGED = ("incorrect", "invalid_problem")
TARGETS = {
    "collision": ("dev-free-space", 0),
    "constraint": ("dev-constrained-cartesian", 0),
    "stale_request": ("dev-clutter", 0),
    "stale_world": ("dev-clutter", None),
    "over_velocity": ("dev-held-object", 0),
    "tampered_prepared": ("dev-continuous-joint", 0),
}
"""Each case's target: a problem, and one seed, or None for every seed."""

STALE_CRATE = (0.62, -0.3, 0.05)
"""Where the crate was in the earlier snapshot of ``stale_request``."""


def _home(pan: float, **joints: float) -> tuple[float, ...]:
    names = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")
    q = [
        pan,
        -1.5707963267948966,
        1.5707963267948966,
        -1.5707963267948966,
        -1.5707963267948966,
        0.0,
    ]
    for name, value in joints.items():
        q[names.index(name)] = value
    return tuple(q)


class Planted:
    """An honest planner, unchanged except for its answer to one problem's request at
    one seed."""

    def __init__(self, inner: Planner, target: PlanningRequest, corrupt: Callable[..., PlanResult]):
        self.inner, self.target, self.corrupt = inner, target, corrupt

    @property
    def name(self) -> str:
        return str(self.inner.name)

    def capabilities(self, request: PlanningRequest) -> Any:
        return self.inner.capabilities(request)

    def validator(self, request: PlanningRequest, scene: Any) -> Any:
        return self.inner.validator(request, scene)

    def plan(self, request: PlanningRequest, scene: Any, *, abort: Any = None) -> PlanResult:
        if request == self.target:
            return self.corrupt(self.inner, request, scene)
        return self.inner.plan(request, scene, abort=abort)


def _claimed_valid(
    inner: Planner, request: PlanningRequest, scene: Any, *waypoints: tuple[float, ...]
) -> PlanResult:
    """A success along ``waypoints`` with a forged report that the path is valid, from
    the planner's own validator identity."""
    path = GeometricPath(group=request.group, joints=request.joints, waypoints=waypoints)
    report = MotionValidation(
        subject=ValidationSubject.PATH,
        motion=path_identity(path),
        interpolation=PathInterpolation.LINEAR,
        intervals=len(waypoints) - 1,
        validator=inner.validator(request, scene).identity,
        valid=True,
        checks=1,
    )
    return PlanResult(
        request=request,
        planner=str(inner.name),
        backend="planted",
        status=PlanStatus.SUCCEEDED,
        path=path,
        validation=(report,),
    )


def _goal(request: PlanningRequest) -> tuple[float, ...]:
    return request.goal.configurations[0]  # type: ignore[union-attr]


def _through_pillar(inner: Planner, request: PlanningRequest, scene: Any) -> PlanResult:
    return _claimed_valid(inner, request, scene, request.start, _home(0.5), _goal(request))


def _tilted(inner: Planner, request: PlanningRequest, scene: Any) -> PlanResult:
    # The start with wrist_1 turned 0.3 rad: the tool pitched 0.3 rad from straight down,
    # six times the 0.05 rad the constraint allows, and otherwise clear of everything.
    tilted = (*request.start[:3], request.start[3] + 0.3, *request.start[4:])
    return _claimed_valid(inner, request, scene, request.start, tilted, _goal(request))


def _stale(problem: Problem) -> Callable[..., PlanResult]:
    def corrupt(inner: Planner, request: PlanningRequest, scene: Any) -> PlanResult:
        objects = tuple(
            ObjectState(
                name=o.name, pose=Pose(position=STALE_CRATE, quat_wxyz=(1.0, 0.0, 0.0, 0.0))
            )
            if o.name == "crate"
            else o
            for o in problem.snapshot.objects
        )
        earlier = dataclasses.replace(problem.snapshot, objects=objects)
        package = problem.package()
        runtime = MujocoRuntime(package, scene=problem.scene)
        runtime.open(package.description)
        try:
            stale_scene = runtime.planning_scene(
                earlier, request.group, clearance_m=request.clearance_m
            )
            stale = dataclasses.replace(request, snapshot=earlier.fingerprint())
            return inner.plan(stale, stale_scene)
        finally:
            runtime.close()

    return corrupt


def _over_velocity(inner: Planner, request: PlanningRequest, scene: Any) -> PlanResult:
    honest = inner.plan(request, scene)
    assert honest.path is not None, "the inner planner returns a path"
    limits = request.limits
    fast = EffectiveLimits(
        joints=limits.joints,
        velocity=tuple(10 * v for v in limits.effective_velocity),
        acceleration=tuple(10 * a for a in limits.effective_acceleration),
        velocity_scaling=1.0,
        acceleration_scaling=1.0,
        effective_velocity=tuple(10 * v for v in limits.effective_velocity),
        effective_acceleration=tuple(10 * a for a in limits.effective_acceleration),
    )
    timed = RestToRestProcessor().process(honest.path, fast)
    timed = dataclasses.replace(timed, validated=request.constraints, producer="planted")
    object.__setattr__(timed, "limits", limits)  # the forgery: it claims the request's limits
    report = MotionValidation(
        subject=ValidationSubject.TRAJECTORY,
        motion=trajectory_identity(timed),
        law=timed.law,
        intervals=len(timed.pieces),
        duration_s=timed.duration,
        validator=inner.validator(request, scene).identity,
        valid=True,
        checks=1,
    )
    return PlanResult(
        request=request,
        planner=str(inner.name),
        backend="planted",
        status=PlanStatus.SUCCEEDED,
        trajectory=timed,
        validation=(report,),
    )


def _tamper(directory: Path, problem: Problem, seed: int) -> None:
    """Replace one stored prepared command with one compiled, for the same request, from
    the rest-to-rest timing of the result's path rather than its own trajectory."""
    record = directory / RECORDS / problem.id / str(seed)
    result = loads((record / RESULT).read_bytes(), PlanResult)
    assert result.path is not None and result.trajectory is not None
    path_only = dataclasses.replace(result, trajectory=None, validation=result.validation[:1])
    package = problem.package()
    planner = load(INNER, {})(package, problem.manipulator)
    runtime = MujocoRuntime(package, scene=problem.scene)
    runtime.open(package.description)
    try:
        request = result.request
        scene = runtime.planning_scene(
            problem.snapshot, request.group, clearance_m=request.clearance_m
        )
        prepared = prepare(
            path_only,
            scene,
            validator=planner.validator(request, scene),
            description=package.description,
            contract=problem.policy.contract,
            processor=RestToRestProcessor(),
        )
    finally:
        runtime.close()
    (record / PREPARED).write_text(dumps(prepared) + "\n", encoding="utf-8")


def _records(directory: Path) -> dict[tuple[str, int], dict[str, Any]]:
    data = json.loads((directory / SEMANTIC).read_text(encoding="utf-8"))
    return {(r["problem"], r["seed"]): r for r in data["records"]}


def _codes(record: dict[str, Any]) -> list[str]:
    oracle, preparation = record["oracle"], record["preparation"]
    codes = [
        record["problem_error"],
        record["result_contract"]["code"],
        record["result_contract"]["wire_code"],
        oracle["code"],
        *(
            f"oracle_{v}"
            for m in ("path", "trajectory", "command")
            if oracle[m]
            for v in oracle[m]["violations"]
        ),
        None if preparation["prepared"] is not False else f"not_prepared:{preparation['code']}",
        *(f"failed_check:{c}" for c in preparation["failed_checks"]),
    ]
    return sorted({c for c in codes if c})


def _entry(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "problem": record["problem"],
        "seed": record["seed"],
        "verdict": record["verdict"],
        "codes": _codes(record),
    }


def _targets(case: str, baseline: dict[tuple[str, int], dict[str, Any]]) -> list[tuple[str, int]]:
    problem, seed = TARGETS[case]
    return sorted(k for k in baseline if k[0] == problem and (seed is None or k[1] == seed))


def _adapter(factory: Callable[[RobotPackage, str], Planner]) -> Adapter:
    return Adapter("sscbirrt", factory, "rest_to_rest", RestToRestProcessor(), "ssrobot")


def _run_case(
    case: str,
    corrupt: Callable[..., PlanResult],
    corpus: Corpus,
    baseline: dict[tuple[str, int], dict[str, Any]],
    tmp: Path,
) -> dict[str, Any]:
    problem_id, seed = TARGETS[case]
    assert seed is not None
    target = dataclasses.replace(corpus.problem(problem_id).request, seed=seed)
    inner = load(INNER, {})

    def factory(package: RobotPackage, manipulator: str) -> Planner:
        return Planted(inner(package, manipulator), target, corrupt)

    out = tmp / case
    run(_adapter(factory), out, split=SPLIT, corpus=corpus)
    return _compare(case, baseline, _records(out))


def _compare(
    case: str,
    baseline: dict[tuple[str, int], dict[str, Any]],
    planted: dict[tuple[str, int], dict[str, Any]],
) -> dict[str, Any]:
    targets = _targets(case, baseline)
    changed = sorted(k for k in baseline if planted.get(k) != baseline[k])
    flagged = all(planted[k]["verdict"] in FLAGGED for k in targets)
    return {
        "case": case,
        "target": [{"problem": p, "seed": s} for p, s in targets],
        "changed": [_entry(planted[k]) for k in changed],
        "caught": changed == targets and flagged,
    }


def planted(out: Path) -> int:
    """Run the matrix and write ``planted.json`` into ``out``, a new directory. Returns 0
    if every case was caught, exactly."""
    corpus = read_corpus()
    out.mkdir(parents=True)
    cases = []
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        honest = tmp / "honest"
        run(Adapter.resolve("sscbirrt"), honest, split=SPLIT, corpus=corpus)
        baseline = _records(honest)
        baseline_verify = verify(honest, corpus)
        for case, corrupt in (
            ("collision", _through_pillar),
            ("constraint", _tilted),
            ("stale_request", _stale(corpus.problem(TARGETS["stale_request"][0]))),
        ):
            cases.append(_run_case(case, corrupt, corpus, baseline, tmp))

        # A copy of the corpus with one byte of the clutter scene changed.
        copy = tmp / "corpus"
        shutil.copytree(corpus.root, copy)
        scene = copy / "scenes" / "clutter" / "scene.xml"
        data = bytearray(scene.read_bytes())
        at = data.index(b"clutter scene")
        data[at] = ord("C")
        scene.write_bytes(bytes(data))
        stale_world = tmp / "stale_world"
        run(Adapter.resolve("sscbirrt"), stale_world, split=SPLIT, corpus=read_corpus(copy))
        cases.append(_compare("stale_world", baseline, _records(stale_world)))

        cases.append(_run_case("over_velocity", _over_velocity, corpus, baseline, tmp))

        problem_id, seed = TARGETS["tampered_prepared"]
        assert seed is not None
        _tamper(honest, corpus.problem(problem_id), seed)
        problems = verify(honest, corpus)
        caught = sorted({tuple(p.split(":")[0].rsplit(" seed ", 1)) for p in problems})
        targets = _targets("tampered_prepared", baseline)
        cases.append(
            {
                "case": "tampered_prepared",
                "target": [{"problem": p, "seed": s} for p, s in targets],
                "verify": problems,
                "caught": caught == [(p, str(s)) for p, s in targets],
            }
        )
    report = {
        "schema": "ssrobot_planning_corpus.Planted",
        "schema_version": 1,
        "corpus": corpus.version,
        "corpus_manifest_sha256": corpus.manifest_sha256,
        "adapter": "sscbirrt",
        "split": SPLIT,
        "baseline": {
            "flagged": [_entry(r) for k, r in sorted(baseline.items()) if r["verdict"] in FLAGGED],
            "verify": baseline_verify,
        },
        "cases": cases,
        "passed": not baseline_verify and all(c["caught"] for c in cases),
    }
    (out / "planted.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    for c in cases:
        print(f"{'caught' if c['caught'] else 'MISSED':>7}  {c['case']}")
    print(f"wrote {out / 'planted.json'}")
    return 0 if report["passed"] else 1

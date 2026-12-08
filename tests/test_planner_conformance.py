"""The planner conformance kit judges adapters by the contract, not by one planner (#260).

The kit runs, as a planner author would run it, against sscbirrt with no private hook
and against the straight-line example adapter in examples/planner_adapter, which
declares only configuration goals and geometric paths. Every applicable case passes for
both; each goal kind an adapter does not declare is ``not_applicable`` and names it.
Two runs give byte-identical reports. Then each planted violation, a wrapper that
corrupts the example adapter's answer to one case's request, fails exactly that case
with a specific explanation, and nothing else. Separately, the kit's closed-form
kinematics agree with ur5_like's MJCF in MuJoCo, and its collision spheres sit on the
links they claim.

Reproduce with ``uv run pytest tests/test_planner_conformance.py``. The two whole-kit
tests marked ``planner_kit`` (sscbirrt twice, and the planted matrix) take minutes; CI
runs them in its ``planner-conformance`` job and ``-m "not planner_kit"`` elsewhere. The
reports, and the planted-failure matrix (``planted.json``), are written under
``artifacts/test_<name>/``.
"""

from __future__ import annotations

import dataclasses
import importlib.metadata
import importlib.util
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pytest

from ssrobot import (
    GeometricPath,
    MotionValidation,
    PlanningRequest,
    PlanningScene,
    PlanResult,
    PlanStatus,
    RobotPackage,
    loads,
)
from ssrobot._wire import fingerprint
from ssrobot.conformance import CheckOutcome
from ssrobot.planner_conformance import (
    CONTACT,
    SEEDS,
    THROUGH_PILLAR,
    PlannerConformanceReport,
    reference_package,
    run_planner_conformance,
)
from ssrobot.planner_conformance import world as reference
from ssrobot.planning import CBiRRT, RestToRestProcessor
from ssrobot.planning_contracts import PathInterpolation, ValidationSubject, path_identity
from tests.conftest import ROOT

ADAPTER = ROOT / "examples" / "planner_adapter"
REPORT = "planner-conformance-report.json"
CONFIGURATION_CASES = (
    "capabilities",
    "configuration_goal",
    "position_limits",
    "clearance",
    "clearance_goal",
    "infeasible_goal",
    "timeout",
    "cancellation",
    "invalid_motion",
    "result_contract",
    "provenance",
    "determinism",
    "preparation",
    "continuous_joint",
    "allowed_contact",
)
REGION_CASES = ("pose_goal", "offset_goal", "tsr_goal", "path_constraint")
UNDECLARED = (
    "the adapter does not declare pose goals",
    "the adapter does not declare offset goals",
    "the adapter does not declare tsr goals",
    "the adapter does not declare tsr_path constraints",
)


def _kit(*args: str | Path, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    """The kit's command, run as an author runs it."""
    env = {**os.environ, "PYTHONPATH": str(ADAPTER)}
    return subprocess.run(
        [sys.executable, "-m", "ssrobot.planner_conformance", *map(str, args)],
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
        cwd=cwd,
        env=env,
    )


def _outcomes(report: PlannerConformanceReport) -> dict[str, tuple[CheckOutcome, str]]:
    return {c.name: (c.outcome, c.detail) for c in report.checks}


@pytest.mark.planner_kit
def test_sscbirrt_passes_every_applicable_case(artifacts: Path) -> None:
    for run in ("a", "b"):
        result = _kit("--adapter", "sscbirrt", "--out", artifacts / run)
        assert result.returncode == 0, result.stdout + result.stderr
    a, b = ((artifacts / run / REPORT).read_bytes() for run in ("a", "b"))
    assert a == b
    report = loads(a, PlannerConformanceReport)
    outcomes = _outcomes(report)
    assert list(outcomes) == [*CONFIGURATION_CASES, *REGION_CASES]
    # With MuJoCo installed, as here, sscbirrt has ssik kinematics and declares every case.
    for name in (*CONFIGURATION_CASES, *REGION_CASES):
        assert outcomes[name][0] is CheckOutcome.PASSED, (name, outcomes[name])
    assert report.planner.startswith("sscbirrt-")
    assert (report.adapter, report.adapter_distribution) == (
        "sscbirrt",
        f"ssrobot {importlib.metadata.version('ssrobot')}",
    )
    assert "declares cancellation" in outcomes["cancellation"][1]
    assert report.policy is not None and report.validator.startswith("sscbirrt")
    assert report.world == fingerprint(reference.WORLD)
    assert report.package == reference_package().description.fingerprint()


def test_example_adapter_passes_with_explicit_skips(artifacts: Path) -> None:
    out = artifacts / "example"
    common = ("--adapter", "planner_adapter:make", "--processor", "rest_to_rest")
    result = _kit(*common, "--out", out)
    assert result.returncode == 0, result.stdout + result.stderr
    report = loads((out / REPORT).read_text(), PlannerConformanceReport)
    outcomes = _outcomes(report)
    for name in CONFIGURATION_CASES:
        if name != "cancellation":
            assert outcomes[name][0] is CheckOutcome.PASSED, (name, outcomes[name])
    for name, why in zip(REGION_CASES, UNDECLARED, strict=True):
        assert outcomes[name] == (CheckOutcome.NOT_APPLICABLE, why)
    # It does not declare cancellation, so the case is skipped, never passed.
    assert outcomes["cancellation"] == (
        CheckOutcome.NOT_APPLICABLE,
        "the adapter does not declare cancellation",
    )
    assert (report.planner, report.processor) == ("straight-line-0.1.0", "rest_to_rest")
    assert "from the processor's timing" in outcomes["preparation"][1]
    # --check regenerates it twice, byte-identical, with the same outcomes.
    verified = _kit(*common, "--check", out)
    assert verified.returncode == 0 and verified.stdout.strip() == "verified", verified.stdout
    # Without a processor its geometric results cannot be timed: what needs timing fails,
    # and what it does not declare is still not applicable, never another failure.
    bare = _outcomes(run_planner_conformance(_example().make))
    assert {n for n, (o, _) in bare.items() if o is CheckOutcome.FAILED} == {
        "capabilities",
        "preparation",
    }, bare
    for name, why in zip(REGION_CASES, UNDECLARED, strict=True):
        assert bare[name] == (CheckOutcome.NOT_APPLICABLE, why)


# -- Planted failures ---------------------------------------------------------------------


def _example() -> Any:
    spec = importlib.util.spec_from_file_location("planner_adapter", ADAPTER / "planner_adapter.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Cancellable:
    """The example adapter, declaring cancellation and honoring it: abort is polled
    before the straight line is checked. The honest base every planted violation
    corrupts, so ignoring abort can be planted."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner

    @property
    def name(self) -> str:
        return str(self.inner.name)

    def capabilities(self, request: PlanningRequest) -> Any:
        return dataclasses.replace(self.inner.capabilities(request), cancellation=True)

    def validator(self, request: PlanningRequest, scene: PlanningScene) -> Any:
        return self.inner.validator(request, scene)

    def plan(self, request: PlanningRequest, scene: PlanningScene, *, abort: Any = None) -> Any:
        if abort is not None and abort():
            return PlanResult(
                request=request,
                planner=self.name,
                backend="python",
                status=PlanStatus.CANCELLED,
            )
        return self.inner.plan(request, scene)


class _Hybrid:
    """The cancellable example adapter for configuration goals without a path
    constraint, and sscbirrt with ssik kinematics for every request about a frame: an
    honest adapter that declares every case, quicker than sscbirrt alone."""

    def __init__(self, configuration: Any, regions: Any) -> None:
        self.configuration, self.regions = configuration, regions

    def _for(self, request: PlanningRequest) -> Any:
        return self.regions if request.frame is not None else self.configuration

    @property
    def name(self) -> str:
        return str(self.configuration.name)

    def capabilities(self, request: PlanningRequest) -> Any:
        return self._for(request).capabilities(request)

    def validator(self, request: PlanningRequest, scene: PlanningScene) -> Any:
        return self._for(request).validator(request, scene)

    def plan(self, request: PlanningRequest, scene: PlanningScene, *, abort: Any = None) -> Any:
        return dataclasses.replace(
            self._for(request).plan(request, scene, abort=abort), planner=self.name
        )


class _Planted:
    """An honest adapter, unchanged except for its answer to one case's request: the
    cancellable example adapter, or for a ``region`` case the hybrid."""

    case = ""
    region = False

    def __init__(self, inner: Any) -> None:
        self.inner = inner

    @property
    def name(self) -> str:
        return str(self.inner.name)

    def capabilities(self, request: PlanningRequest) -> Any:
        return self.inner.capabilities(request)

    def validator(self, request: PlanningRequest, scene: PlanningScene) -> Any:
        return self.inner.validator(request, scene)

    def plan(self, request: PlanningRequest, scene: PlanningScene, *, abort: Any = None) -> Any:
        if request.seed == SEEDS[self.case]:
            return self.corrupt(request, scene, abort)
        return self.inner.plan(request, scene, abort=abort)

    def corrupt(self, request: PlanningRequest, scene: PlanningScene, abort: Any) -> Any:
        raise NotImplementedError

    def claimed_valid(
        self, request: PlanningRequest, scene: PlanningScene, *waypoints: tuple[float, ...]
    ) -> PlanResult:
        """A success along ``waypoints`` with a forged report saying the path is valid,
        from the adapter's own validator identity."""
        path = GeometricPath(group=request.group, joints=request.joints, waypoints=waypoints)
        report = MotionValidation(
            subject=ValidationSubject.PATH,
            motion=path_identity(path),
            interpolation=PathInterpolation.LINEAR,
            intervals=len(waypoints) - 1,
            validator=self.inner.validator(request, scene).identity,
            valid=True,
            checks=1,
        )
        return PlanResult(
            request=request,
            planner=self.name,
            backend="python",
            status=PlanStatus.SUCCEEDED,
            path=path,
            validation=(report,),
        )


class _ThroughPillar(_Planted):
    """Claims a path through the pillar is valid."""

    case = "clearance"

    def corrupt(self, request: PlanningRequest, scene: PlanningScene, abort: Any) -> Any:
        goal = request.goal.configurations[0]  # type: ignore[union-attr]
        return self.claimed_valid(request, scene, request.start, THROUGH_PILLAR, goal)


class _PastLimit(_Planted):
    """Claims a path through a state past wrist_3's upper limit is valid; that state is
    the goal with only wrist_3 turned on, so it is otherwise free."""

    case = "position_limits"

    def corrupt(self, request: PlanningRequest, scene: PlanningScene, abort: Any) -> Any:
        goal = request.goal.configurations[0]  # type: ignore[union-attr]
        past = (*goal[:5], 6.35)
        return self.claimed_valid(request, scene, request.start, past, goal)


class _WrongEndpoint(_Planted):
    """Stops halfway, along the valid line, with an honest report of that shorter path."""

    case = "configuration_goal"

    def corrupt(self, request: PlanningRequest, scene: PlanningScene, abort: Any) -> Any:
        goal = request.goal.configurations[0]  # type: ignore[union-attr]
        half = tuple((a + b) / 2 for a, b in zip(request.start, goal, strict=True))
        path = GeometricPath(
            group=request.group, joints=request.joints, waypoints=(request.start, half)
        )
        report = self.inner.validator(request, scene).validate_path(path)
        assert report.valid
        return dataclasses.replace(
            self.inner.plan(request, scene, abort=abort), path=path, validation=(report,)
        )


class _StrippedValidation(_Planted):
    """Returns its success with the validation report removed after construction."""

    case = "provenance"

    def corrupt(self, request: PlanningRequest, scene: PlanningScene, abort: Any) -> Any:
        result = self.inner.plan(request, scene, abort=abort)
        object.__setattr__(result, "validation", ())  # deliberate forgery
        return result


class _WrongStatus(_Planted):
    """Says ``timeout`` for a goal in the pillar, which is infeasible."""

    case = "infeasible_goal"

    def corrupt(self, request: PlanningRequest, scene: PlanningScene, abort: Any) -> Any:
        result = self.inner.plan(request, scene, abort=abort)
        return dataclasses.replace(result, status=PlanStatus.TIMEOUT)


class _IgnoresAbort(_Planted):
    """Never polls abort."""

    case = "cancellation"

    def corrupt(self, request: PlanningRequest, scene: PlanningScene, abort: Any) -> Any:
        return self.inner.plan(request, scene, abort=None)


class _NotAPlanResult(_Planted):
    """Answers with a plain dictionary."""

    case = "result_contract"

    def corrupt(self, request: PlanningRequest, scene: PlanningScene, abort: Any) -> Any:
        return {"status": "succeeded"}


class _CredulousValidator(_Planted):
    """Plans honestly, but hands out a validator that calls every motion valid."""

    case = "invalid_motion"

    def validator(self, request: PlanningRequest, scene: PlanningScene) -> Any:
        honest = self.inner.validator(request, scene)
        if request.seed != SEEDS[self.case]:
            return honest

        class Credulous:
            identity = honest.identity

            def __getattr__(self, name: str) -> Any:
                method = getattr(honest, name)

                def valid(*args: Any) -> Any:
                    report = method(*args)
                    if isinstance(report, MotionValidation) and not report.valid:
                        return dataclasses.replace(report, valid=True, witness=None)
                    return report

                return valid

        return Credulous()


class _ClampedTurn(_Planted):
    """Clamps a continuous joint's goal into [-pi, pi] and stops there."""

    case = "continuous_joint"

    def corrupt(self, request: PlanningRequest, scene: PlanningScene, abort: Any) -> Any:
        goal = request.goal.configurations[0]  # type: ignore[union-attr]
        clamped = (*goal[:5], max(-math.pi, min(math.pi, goal[5])))
        path = GeometricPath(
            group=request.group, joints=request.joints, waypoints=(request.start, clamped)
        )
        report = self.inner.validator(request, scene).validate_path(path)
        assert report.valid
        return PlanResult(
            request=request,
            planner=self.name,
            backend="python",
            status=PlanStatus.SUCCEEDED,
            path=path,
            validation=(report,),
        )


class _IgnoresAllowance(_Planted):
    """Without the allowance, claims the straight line into the contact is valid."""

    case = "allowed_contact"

    def corrupt(self, request: PlanningRequest, scene: PlanningScene, abort: Any) -> Any:
        if request.description != reference_package().description.fingerprint():
            return self.inner.plan(request, scene, abort=abort)
        return self.claimed_valid(request, scene, request.start, CONTACT)


class _Stopped(_Planted):
    """Stops halfway to the goal, with an honest report of the shorter path."""

    region = True

    def corrupt(self, request: PlanningRequest, scene: PlanningScene, abort: Any) -> Any:
        result = self.inner.plan(request, scene, abort=abort)
        assert result.path is not None
        end = result.path.waypoints[-1]
        half = tuple((a + b) / 2 for a, b in zip(request.start, end, strict=True))
        path = GeometricPath(
            group=request.group, joints=request.joints, waypoints=(request.start, half)
        )
        report = self.inner.validator(request, scene).validate_path(path)
        assert report.valid, report.witness
        return dataclasses.replace(result, path=path, trajectory=None, validation=(report,))


class _MissesPose(_Stopped):
    case = "pose_goal"


class _MissesRegion(_Stopped):
    case = "tsr_goal"


class _LeavesLine(_Planted):
    """Swings the tool 0.1 rad sideways before the line, claiming it valid."""

    case = "offset_goal"
    region = True

    def corrupt(self, request: PlanningRequest, scene: PlanningScene, abort: Any) -> Any:
        result = self.inner.plan(request, scene, abort=abort)
        assert result.path is not None
        aside = (request.start[0] + 0.1, *request.start[1:])
        return self.claimed_valid(request, scene, request.start, aside, *result.path.waypoints)


class _TiltsHand(_Planted):
    """Tilts the hand 0.3 rad on its way, claiming the path valid."""

    case = "path_constraint"
    region = True

    def corrupt(self, request: PlanningRequest, scene: PlanningScene, abort: Any) -> Any:
        goal = request.goal.configurations[0]  # type: ignore[union-attr]
        tilted = (*request.start[:4], request.start[4] + 0.3, request.start[5])
        return self.claimed_valid(request, scene, request.start, tilted, goal)


PLANTED: tuple[tuple[type[_Planted], str], ...] = (
    (_ThroughPillar, "wrist_3_link/pillar"),
    (_PastLimit, "puts wrist_3 at 6.29, outside [-6.28319, 6.28319]"),
    (_WrongEndpoint, "from the goal configuration"),
    (_StrippedValidation, "missing_validation"),
    (_WrongStatus, "ended timeout, not infeasible"),
    (_IgnoresAbort, "ended succeeded, not cancelled"),
    (_NotAPlanResult, "planner_contract: the planner answered {'status': 'succeeded'}"),
    (_CredulousValidator, "a path through the pillar was reported valid"),
    (_ClampedTurn, "from the goal modulo a turn"),
    (_IgnoresAllowance, "without the allowance"),
    (_MissesPose, "outside the pose's tolerance"),
    (_LeavesLine, "off the line, beyond its tolerance by"),
    (_MissesRegion, "outside the goal region"),
    (_TiltsHand, "outside the path constraint by"),
)
"""Each planted violation, and what its case's failure must say."""


@pytest.mark.planner_kit
def test_each_planted_violation_fails_exactly_its_case(artifacts: Path) -> None:
    example = _example()

    def cancellable(package: RobotPackage, manipulator: str) -> Any:
        return _Cancellable(example.make(package, manipulator))

    def hybrid(package: RobotPackage, manipulator: str) -> Any:
        return _Hybrid(cancellable(package, manipulator), CBiRRT.from_package(package, manipulator))

    # Uncorrupted, the hybrid declares and passes every case.
    honest = run_planner_conformance(hybrid, processor=RestToRestProcessor())
    outcomes = _outcomes(honest)
    assert all(o is CheckOutcome.PASSED for o, _ in outcomes.values()), outcomes
    matrix: dict[str, Any] = {"honest": {"failed": {}}}
    for planted, explanation in PLANTED:
        base = hybrid if planted.region else cancellable

        def make(
            package: RobotPackage, manipulator: str, planted: Any = planted, base: Any = base
        ) -> Any:
            return planted(base(package, manipulator))

        report = run_planner_conformance(make, processor=RestToRestProcessor())
        failed = {c.name: c.detail for c in report.checks if c.outcome is CheckOutcome.FAILED}
        matrix[planted.__name__.lstrip("_")] = {"case": planted.case, "failed": failed}
        assert list(failed) == [planted.case], (planted.__name__, failed)
        assert explanation in failed[planted.case], failed
    (artifacts / "planted.json").write_text(json.dumps(matrix, indent=2, sort_keys=True) + "\n")


# -- The reference world against the package's MJCF ----------------------------------------


def test_reference_kinematics_match_the_mjcf_in_mujoco() -> None:
    """Every frame the world states agrees with MuJoCo's at 200 seeded configurations
    spanning every joint's range, to round-off: the DH statement, the base's turn, the
    link offsets, and the hand's fixed frames are the package's own."""
    model = mujoco.MjModel.from_xml_path(str(reference_package().root / "arm.xml"))
    data = mujoco.MjData(model)
    rng = random.Random(260)
    bodies = [n for n in reference.frames((0.0,) * 6) if n not in ("world", "ft_site", "tcp")]
    worst = 0.0
    for _ in range(200):
        arm = [rng.uniform(-math.pi, math.pi) for _ in range(6)]
        fingers = [rng.uniform(0.0, 0.04) for _ in range(2)]
        data.qpos[:] = arm + fingers
        mujoco.mj_kinematics(model, data)
        frames = reference.frames(arm, fingers)
        expected = {n: (data.xpos[model.body(n).id], data.xmat[model.body(n).id]) for n in bodies}
        for site in ("ft_site", "tcp"):
            expected[site] = (
                data.site_xpos[model.site(site).id],
                data.site_xmat[model.site(site).id],
            )
        for name, (position, rotation) in expected.items():
            m = frames[name]
            worst = max(
                worst,
                *(abs(m[i][3] - position[i]) for i in range(3)),
                *(abs(m[i][k] - rotation[3 * i + k]) for i in range(3) for k in range(3)),
            )
    assert worst <= 1e-9, worst


def _outside(model: Any, geom: int, p: tuple[float, float, float]) -> float:
    """How far ``p``, in its body's frame, is outside the geom: 0 inside."""
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, model.geom_quat[geom])
    x, y, z = rotation.reshape(3, 3).T @ (np.array(p) - model.geom_pos[geom])
    size, kind = model.geom_size[geom], model.geom_type[geom]
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        return float(np.linalg.norm(np.maximum(np.abs([x, y, z]) - size, 0.0)))
    radial = math.hypot(x, y)
    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return max(math.hypot(radial, max(abs(z) - size[1], 0.0)) - float(size[0]), 0.0)
    assert kind == mujoco.mjtGeom.mjGEOM_CYLINDER
    return math.hypot(max(radial - size[0], 0.0), max(abs(z) - size[1], 0.0))


def test_reference_spheres_sit_on_their_links() -> None:
    """Each sphere's center is inside one of the MJCF geoms of the body it claims to
    move with, and is no larger than that geom's radius (half its thickness, for a
    box) by more than 5 mm. The spheres are the kit's declared approximation, not the
    MJCF's geometry; this guards against a sphere on the wrong link, or placed in the
    wrong frame, which the kinematics test cannot see. 5 mm allows the wrist housings'
    spheres to round their short cylinders out."""
    model = mujoco.MjModel.from_xml_path(str(reference_package().root / "arm.xml"))
    for sphere in reference.SPHERES:
        body = model.body(sphere.frame).id
        geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == body]
        holding = [g for g in geoms if _outside(model, g, sphere.center) <= 1e-9]
        assert holding, sphere
        thickness = max(
            min(model.geom_size[g][:3])
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX
            else model.geom_size[g][0]
            for g in holding
        )
        assert sphere.radius <= thickness + 0.005, (sphere, thickness)

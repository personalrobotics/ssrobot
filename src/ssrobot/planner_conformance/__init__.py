"""The planner-adapter conformance kit.

``run_planner_conformance`` drives one ``Planner`` adapter through ssrobot's
planning-to-execution contract in the reference world (``ssrobot.planner_conformance.world``):
the ``ur5_like`` example arm by a table and a pillar, whose kinematics and collision
geometry the kit states in closed form. Every check judges meaning, never a planner's
algorithm: whether the motion starts at the start and ends at the goal, stays within the
position limits and clear of the world by the request's clearance at densely sampled
states, ends with the right status when it cannot succeed, carries evidence from the
adapter's own validator, and prepares into a command a runtime could execute. The
oracle is the reference world, never the adapter's validator.

A check the adapter's declared capabilities do not cover is ``not_applicable`` with the
capability named, never passed. Requests use fixed seeds, and the report holds no
wall-clock values, so a deterministic adapter gives byte-identical reports.

Run it from an installed ssrobot::

    python -m ssrobot.planner_conformance --adapter sscbirrt --out DIR
    python -m ssrobot.planner_conformance --adapter pkg.module:factory \\
        --processor rest_to_rest --out DIR

which writes ``DIR/planner-conformance-report.json``. ``--check DIR`` regenerates the
report twice and compares it with the one ``DIR`` holds.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import importlib
import importlib.metadata
import itertools
import math
import shutil
import sys
import tempfile
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from ssrobot._wire import Record, dumps, fingerprint, loads, meta
from ssrobot.commands import TrajectoryContract, TrajectoryInterpolation
from ssrobot.conformance import CheckOutcome, ConformanceCheck
from ssrobot.conventions import Pose
from ssrobot.description import RobotDescription
from ssrobot.errors import SsrobotError, ValidationError
from ssrobot.package import RobotPackage, load_installed_package, load_package
from ssrobot.planner_conformance.world import (
    JOINTS,
    WORLD,
    AnalyticPlanningScene,
    Matrix,
    compose,
    inverse,
    pose_matrix,
    reference_snapshot,
    rpy,
)
from ssrobot.planning_contracts import (
    ConfigurationGoal,
    ConstraintClass,
    GeometricPath,
    Goal,
    GoalKind,
    OffsetGoal,
    Planner,
    PlanningRequest,
    PlanResult,
    PlanStatus,
    PoseGoal,
    TimedTrajectory,
    TrajectoryProcessor,
    Tsr,
    TsrGoal,
    ValidationFailure,
    ValidationPolicy,
    ValidatorIdentity,
    build_request,
    check_bound,
    check_validation,
    goal_kind,
    negotiate,
    path_subject,
    planned,
    state_subject,
)
from ssrobot.preparation import GOAL_TOLERANCE, prepare
from ssrobot.scene import ContactKind

__all__ = [
    "CONTRACT",
    "SEEDS",
    "PlannerConformanceReport",
    "PlannerFactory",
    "reference_package",
    "run_planner_conformance",
]

PlannerFactory = Callable[[RobotPackage, str], Planner]
"""How the kit builds an adapter: from the reference package and its manipulator's name."""

MANIPULATOR = "arm"
"""The reference package's manipulator, and its joint group."""

REPORT = "planner-conformance-report.json"
"""The report's file name in an output directory."""

CLEARANCE_M = 0.02
"""The clearance every request asks for. The arm's shoulder and upper-arm housings sit
29 mm above the table at every configuration, so a larger one would leave no free
space."""

TIMEOUT_S = 10.0
"""The planning budget of every request that should succeed, in seconds: generous, so a
correct planner is never judged on its speed."""

TIGHT_TIMEOUT_S = 1e-3
"""The budget of the timeout case, in seconds."""

STEP = 0.01
"""The oracle's sampling: states at most this far apart in every joint, in radians.
Five times finer than sscbirrt's default edge resolution."""

LIMIT_TOLERANCE = 1e-9
"""How far past a position limit, in radians, a sampled state may be."""

DISTANCE_TOLERANCE = 1e-9
"""How far inside a clearance, in meters, a sampled state may be."""

CONTRACT = TrajectoryContract(
    period_ns=8_000_000,
    interpolation=TrajectoryInterpolation.LINEAR,
    fixed_period=True,
)
"""The runtime contract the preparation case compiles for: 8 ms linear waypoints."""

_HOME = (0.0, -math.pi / 2, math.pi / 2, -math.pi / 2, -math.pi / 2, 0.0)


def _home(pan: float, **joints: float) -> tuple[float, ...]:
    """UR's home, the hand pointing down, turned to ``pan``, with ``joints`` changed."""
    q = [pan, *_HOME[1:]]
    for name, value in joints.items():
        q[JOINTS.index(name)] = value
    return tuple(q)


START = _home(-1.0)
"""Where most requests start: home, turned away from the pillar."""

GOAL = _home(0.15, shoulder_lift=-1.4, elbow=1.2, wrist_1=-1.4, wrist_3=6.2)
"""Where they go: beside the pillar, with the last wrist joint 0.083 rad inside its
limit. The straight joint-space line from START keeps 29 mm from the pillar."""

NEAR_PILLAR = _home(0.2)
"""A state 8.8 mm from the pillar: free, but inside the clearance."""

THROUGH_PILLAR = _home(0.5)
"""A state whose hand is in the pillar."""

AROUND_START, AROUND_GOAL = _home(-0.5), _home(1.0)
"""A query no straight line solves: the line between them sweeps the hand through the
pillar, so a planner must search around it."""

TOOL = "tcp"
"""The frame pose, offset, and TSR goals and path constraints constrain."""

REGION_SLACK = GOAL_TOLERANCE
"""How far outside a goal or path-constraint region, in meters along a region axis or
radians about one, a sampled pose may be: the goal tolerance ``prepare`` allows a
region's distance, sscbirrt's default membership tolerance."""

CONTINUOUS_JOINT = "wrist_3"
"""The joint the continuous-joint case's package variant declares continuous."""

CONTINUOUS_GOAL = _home(
    0.15, shoulder_lift=-1.4, elbow=1.2, wrist_1=-1.4, wrist_3=-1.0 - 2 * math.pi
)
"""GOAL with the continuous joint at -1 - 2 pi = -7.28 rad: outside [-pi, pi], and past
the 2 pi the joint reaches when revolute; the same state as -1 rad."""

ALLOWED_PAIR = ("forearm_link", "left_finger")
"""The pair the allowed-contact case's package variant allows to touch."""

CONTACT = _home(-1.0, shoulder_lift=-1.701, elbow=2.318, wrist_1=0.379, wrist_2=-2.002)
"""A state whose left finger is 13 mm into the forearm and that is otherwise free, by
the clearance from the world and by the arm itself: reachable only if that pair may
touch. The straight line from START touches nothing else."""

OFFSET_DISTANCE = 0.1
"""How far, in meters, the offset case moves the tool straight up."""

POSITION_TOLERANCE, ROTATION_TOLERANCE = 0.005, 0.05
"""The region cases' tolerances: 5 mm along each axis, 0.05 rad about each."""

SEEDS = {
    "configuration_goal": 1,
    "position_limits": 1,
    "clearance": 1,
    "clearance_goal": 2,
    "infeasible_goal": 3,
    "timeout": 4,
    "cancellation": 5,
    "invalid_motion": 6,
    "result_contract": 7,
    "provenance": 8,
    "determinism": 9,
    "preparation": 10,
    "continuous_joint": 11,
    "allowed_contact": 12,
    "pose_goal": 13,
    "offset_goal": 14,
    "tsr_goal": 15,
    "path_constraint": 16,
}
"""Each case's request seed. ``configuration_goal``, ``position_limits``, and
``clearance`` judge one plan; every other case has its own request."""


@dataclass(frozen=True, slots=True, kw_only=True)
class PlannerConformanceReport(Record):
    """The result of one planner conformance run: what ran, in which world, and every
    check. It holds no wall-clock values."""

    SCHEMA = "ssrobot.PlannerConformanceReport"
    VERSION = 1

    ssrobot: str = field(metadata=meta("The ssrobot version that ran the kit."))
    adapter: str = field(
        metadata=meta(
            "The adapter factory: from the command, --adapter as given; from Python, the "
            "factory's module:qualified name."
        )
    )
    adapter_distribution: str | None = field(
        metadata=meta("The installed distribution providing the factory, and its version.")
    )
    planner: str = field(metadata=meta("The planner's name and version (Planner.name)."))
    processor: str | None = field(
        metadata=meta("The trajectory processor selected for geometric results, if any.")
    )
    validator: str = field(
        metadata=meta("The adapter's validator implementation, or why it has none.")
    )
    policy: ValidationPolicy | None = field(metadata=meta("The validator's policy."))
    package: str = field(metadata=meta("Fingerprint of the reference robot description."))
    snapshot: str = field(metadata=meta("Fingerprint of the snapshot at START."))
    world: str = field(metadata=meta("Fingerprint of the reference world's declaration."))
    contract: TrajectoryContract = field(metadata=meta("The contract preparation compiles for."))
    checks: tuple[ConformanceCheck, ...] = field(metadata=meta("Every check, in run order."))

    @property
    def passed(self) -> bool:
        return all(c.outcome is not CheckOutcome.FAILED for c in self.checks)


class _Failed(Exception):
    pass


class _Undeclared(Exception):
    """The adapter does not declare what a check needs: it is not applicable."""


def _expect(condition: bool, message: str) -> None:
    if not condition:
        raise _Failed(message)


_T = TypeVar("_T")


def _adapter(what: str, call: Callable[[], _T]) -> _T:
    """Call into the adapter. An ``SsrobotError`` is the adapter's refusal; any other
    exception is the adapter breaking its contract, reported as this check's failure."""
    try:
        return call()
    except (_Failed, SsrobotError):
        raise
    except Exception as e:
        raise _Failed(f"{what} raised {type(e).__name__}: {e}") from None


def reference_package() -> RobotPackage:
    """The ``ur5_like`` example package: as the installed wheel carries it, or from the
    source checkout's ``examples/packages``."""
    try:
        return load_installed_package("ssrobot.demo.ur5_like")
    except ValidationError as e:
        if e.code != "package_not_found":
            raise
    return load_package(Path(__file__).resolve().parents[3] / "examples" / "packages" / "ur5_like")


# -- The oracle ----------------------------------------------------------------------------


def _states(waypoints: Sequence[Sequence[float]]) -> Iterator[tuple[float, ...]]:
    """States along straight joint-space lines between ``waypoints``, at most STEP apart
    in every joint, every waypoint included."""
    yield tuple(waypoints[0])
    for a, b in itertools.pairwise(waypoints):
        n = max(1, math.ceil(max(abs(y - x) for x, y in zip(a, b, strict=True)) / STEP))
        for k in range(1, n + 1):
            yield tuple(x + (y - x) * k / n for x, y in zip(a, b, strict=True))


def _timed_states(trajectory: TimedTrajectory) -> Iterator[tuple[float, ...]]:
    """States of ``trajectory`` at times close enough that no joint moves more than STEP
    between them at its effective velocity limit, both ends included."""
    dt = STEP / max(trajectory.limits.effective_velocity)
    n = max(1, math.ceil(trajectory.duration / dt))
    for k in range(n + 1):
        yield trajectory.evaluate(trajectory.duration * k / n)[0]


@dataclass
class _Judgement:
    states: int = 0
    worst_limit: tuple[float, str] = (math.inf, "")
    """The smallest margin to a position limit, and the joint."""
    nearest_world: tuple[float, str] = (math.inf, "")
    nearest_self: tuple[float, str] = (math.inf, "")
    limit_breach: str | None = None
    contact_breach: str | None = None


def _judge(
    scene: AnalyticPlanningScene,
    description: RobotDescription,
    motions: Sequence[tuple[str, Iterator[tuple[float, ...]]]],
) -> _Judgement:
    """The reference world's verdict on every sampled state of ``motions``."""
    j = _Judgement()
    bounds = [description.joint(n).limits for n in JOINTS]
    for label, states in motions:
        for q in states:
            j.states += 1
            for name, value, limits in zip(JOINTS, q, bounds, strict=True):
                lower = -math.inf if limits.lower is None else limits.lower
                upper = math.inf if limits.upper is None else limits.upper
                margin = min(value - lower, upper - value)
                if margin < j.worst_limit[0]:
                    j.worst_limit = (margin, name)
                if margin < -LIMIT_TOLERANCE and j.limit_breach is None:
                    j.limit_breach = (
                        f"the {label} puts {name} at {value:.6g}, "
                        f"outside [{lower:.6g}, {upper:.6g}]"
                    )
            for s in scene.separations(q):
                if (s.first, s.second) in scene.allowed:
                    continue
                pair = f"{s.first}/{s.second}"
                world = s.kind is ContactKind.ROBOT_ENVIRONMENT
                bound = scene.clearance_m if world else 0.0
                if world and s.distance < j.nearest_world[0]:
                    j.nearest_world = (s.distance, pair)
                if not world and s.distance < j.nearest_self[0]:
                    j.nearest_self = (s.distance, pair)
                if s.distance < bound - DISTANCE_TOLERANCE and j.contact_breach is None:
                    j.contact_breach = (
                        f"the {label} brings {pair} to {s.distance * 1000:.3g} mm, "
                        f"inside the {bound * 1000:.3g} mm it must keep"
                    )
    return j


def _goal_gap(q: Sequence[float], goal: Goal) -> float:
    assert isinstance(goal, ConfigurationGoal)
    return min(max(abs(a - b) for a, b in zip(q, g, strict=True)) for g in goal.configurations)


# -- The run ----------------------------------------------------------------------------


@dataclass
class _Kit:
    planner: Planner
    processor: TrajectoryProcessor | None
    package: RobotPackage
    make: PlannerFactory
    root: Path
    """Where the package's variants are written, for this run only."""
    unavailable: str | None = None
    checks: list[ConformanceCheck] = field(default_factory=list)
    plans: dict[int, PlanResult] = field(default_factory=dict)
    variants: dict[str, tuple[RobotDescription, Planner]] = field(default_factory=dict)

    @property
    def description(self) -> RobotDescription:
        return self.package.description

    def variant(self, name: str) -> tuple[RobotDescription, Planner]:
        """The reference package changed as ``name`` says, and the adapter's planner for
        it: ``continuous`` declares CONTINUOUS_JOINT continuous, and ``allowed`` allows
        ALLOWED_PAIR to touch."""
        if name not in self.variants:
            root = self.root / name
            shutil.copytree(self.package.root, root)
            if name == "continuous":
                model = root / "arm.xml"
                old = f'<joint name="{CONTINUOUS_JOINT}" class="wrist"/>'
                text = model.read_text()
                if text.count(old) != 1:
                    raise ValidationError("unknown_reference", f"the package's model has no {old}")
                model.write_text(text.replace(old, old[:-2] + ' limited="false"/>'))
            else:
                manifest = root / "ssrobot.toml"
                first, second = ALLOWED_PAIR
                manifest.write_text(
                    manifest.read_text()
                    + f'\n[[semantics.collision_allowances]]\nframe_a = "{first}"\n'
                    f'frame_b = "{second}"\nreason = "planner conformance kit"\n'
                )
            package = load_package(root)
            planner = _adapter("the factory", lambda: self.make(package, MANIPULATOR))
            self.variants[name] = (package.description, planner)
        return self.variants[name]

    def record(self, name: str, run: Callable[[], str]) -> None:
        try:
            outcome, detail = CheckOutcome.PASSED, run()
        except (_Failed, SsrobotError) as e:
            outcome, detail = CheckOutcome.FAILED, str(e)
        except _Undeclared as e:
            outcome, detail = CheckOutcome.NOT_APPLICABLE, str(e)
        self.checks.append(ConformanceCheck(name=name, outcome=outcome, detail=detail))

    def fail(self, name: str, why: str) -> None:
        self.checks.append(ConformanceCheck(name=name, outcome=CheckOutcome.FAILED, detail=why))

    def skip(self, name: str, why: str) -> None:
        self.checks.append(
            ConformanceCheck(name=name, outcome=CheckOutcome.NOT_APPLICABLE, detail=why)
        )

    def request(
        self,
        case: str,
        goal: Goal,
        *,
        start: tuple[float, ...] = START,
        timeout_s: float = TIMEOUT_S,
        frame: str | None = None,
        path_constraint: Sequence[Tsr] = (),
        description: RobotDescription | None = None,
    ) -> tuple[PlanningRequest, AnalyticPlanningScene]:
        description = description or self.description
        snapshot = reference_snapshot(description, start)
        request = build_request(
            description,
            snapshot,
            component=MANIPULATOR,
            group=MANIPULATOR,
            frame=frame,
            goal=goal,
            path_constraint=path_constraint,
            timeout_s=timeout_s,
            seed=SEEDS.get(case, 0),
            clearance_m=CLEARANCE_M,
        )
        return request, AnalyticPlanningScene(
            description, snapshot, MANIPULATOR, clearance_m=CLEARANCE_M
        )

    def plan(
        self,
        request: PlanningRequest,
        scene: AnalyticPlanningScene,
        abort: Callable[[], bool] | None = None,
        planner: Planner | None = None,
    ) -> PlanResult:
        """The adapter's answer, checked to be a ``PlanResult`` for exactly ``request``
        that decodes from its own wire form unchanged: every construction check holds
        of what was returned, however it was built."""
        by = planner or self.planner
        result = _adapter("plan", lambda: planned(by, request, scene, abort))
        try:
            decoded = loads(dumps(result), PlanResult)
        except SsrobotError as e:
            raise _Failed(
                f"the result does not decode from its wire form: {e.code}: {e.message}"
            ) from None
        _expect(decoded == result, "the result decodes from its wire form as another result")
        return result

    def validator(self, request: PlanningRequest, scene: AnalyticPlanningScene) -> Any:
        return _adapter("validator", lambda: self.planner.validator(request, scene))

    def succeeded(self, case: str) -> tuple[PlanningRequest, AnalyticPlanningScene, PlanResult]:
        """The plan from START to GOAL under ``case``'s seed, which must succeed."""
        request, scene = self.request(case, ConfigurationGoal(configurations=(GOAL,)))
        seed = request.seed
        if seed not in self.plans:
            self.plans[seed] = self.plan(request, scene)
        result = self.plans[seed]
        _expect(
            result.status is PlanStatus.SUCCEEDED,
            f"a goal the straight line reaches ended {result.status.value}: {_why(result)}",
        )
        return request, scene, result


def _why(result: PlanResult) -> str:
    return "; ".join(f"{d.code}: {d.message}" for d in result.diagnostics) or "no diagnostics"


def _motions(result: PlanResult) -> list[tuple[str, Iterator[tuple[float, ...]]]]:
    out: list[tuple[str, Iterator[tuple[float, ...]]]] = []
    if result.path is not None:
        out.append(("path", _states(result.path.waypoints)))
    if result.trajectory is not None:
        out.append(("trajectory", _timed_states(result.trajectory)))
    return out


def _check_capabilities(kit: _Kit) -> str:
    request, _ = kit.request("capabilities", ConfigurationGoal(configurations=(GOAL,)))
    capabilities = _adapter("capabilities", lambda: kit.planner.capabilities(request))
    negotiate(request, capabilities, kit.processor)
    return (
        f"goals {[str(g) for g in capabilities.goals]}, validates "
        f"{[str(c) for c in capabilities.constraints]}, returns "
        f"{[str(r) for r in capabilities.results]}; a configuration request negotiates"
        + ("" if kit.processor is None else f" with the {kit.processor.name} processor")
    )


def _check_configuration_goal(kit: _Kit) -> str:
    request, _, result = kit.succeeded("configuration_goal")
    ends = []
    if result.path is not None:
        ends.append(("path", result.path.waypoints[-1]))
    if result.trajectory is not None:
        ends.append(("trajectory", result.trajectory.goal))
    for label, q in ends:
        gap = _goal_gap(q, request.goal)
        _expect(
            gap <= GOAL_TOLERANCE,
            f"the {label} ends {gap:.3g} rad from the goal configuration, bound {GOAL_TOLERANCE}",
        )
    motions = " and the ".join(label for label, _ in ends)
    verbs = ("start", "end") if len(ends) > 1 else ("starts", "ends")
    return (
        f"the {motions} {verbs[0]} at the start and {verbs[1]} at the goal configuration "
        f"within {GOAL_TOLERANCE} rad"
    )


def _check_position_limits(kit: _Kit) -> str:
    _, scene, result = kit.succeeded("position_limits")
    j = _judge(scene, kit.description, _motions(result))
    _expect(j.limit_breach is None, j.limit_breach or "")
    margin, joint = j.worst_limit
    return (
        f"{j.states} sampled states within the position limits; closest {margin:.3g} rad ({joint})"
    )


def _check_clearance(kit: _Kit) -> str:
    _, scene, result = kit.succeeded("clearance")
    j = _judge(scene, kit.description, _motions(result))
    _expect(j.contact_breach is None, j.contact_breach or "")
    (world, world_pair), (own, own_pair) = j.nearest_world, j.nearest_self
    return (
        f"{j.states} sampled states keep {CLEARANCE_M * 1000:g} mm from the world, closest "
        f"{world * 1000:.3g} mm ({world_pair}), and the arm clear of itself, closest "
        f"{own * 1000:.3g} mm ({own_pair})"
    )


def _check_refused(kit: _Kit, case: str, goal: tuple[float, ...], why: str) -> str:
    request, scene = kit.request(case, ConfigurationGoal(configurations=(goal,)))
    result = kit.plan(request, scene)
    _expect(
        result.status is PlanStatus.INFEASIBLE,
        f"a goal {why} ended {result.status.value}, not infeasible: {_why(result)}",
    )
    return f"a goal {why} is infeasible, with no motion"


def _check_timeout(kit: _Kit) -> str:
    request, scene = kit.request(
        "timeout",
        ConfigurationGoal(configurations=(AROUND_GOAL,)),
        start=AROUND_START,
        timeout_s=TIGHT_TIMEOUT_S,
    )
    result = kit.plan(request, scene)
    if result.status is PlanStatus.TIMEOUT:
        return (
            f"a query no straight line solves, with {TIGHT_TIMEOUT_S:g} s, timed out with no motion"
        )
    _expect(
        result.status is PlanStatus.SUCCEEDED,
        f"a query no straight line solves, with {TIGHT_TIMEOUT_S:g} s, ended "
        f"{result.status.value}, not timeout: {_why(result)}",
    )
    j = _judge(scene, kit.description, _motions(result))
    _expect(j.limit_breach is None, j.limit_breach or "")
    _expect(j.contact_breach is None, j.contact_breach or "")
    return f"a query no straight line solves succeeded within {TIGHT_TIMEOUT_S:g} s, validly"


def _check_cancellation(kit: _Kit) -> str:
    request, scene = kit.request("cancellation", ConfigurationGoal(configurations=(GOAL,)))
    capabilities = _adapter("capabilities", lambda: kit.planner.capabilities(request))
    if not capabilities.cancellation:
        raise _Undeclared("the adapter does not declare cancellation")
    polls = 0

    def abort() -> bool:
        nonlocal polls
        polls += 1
        return True

    result = kit.plan(request, scene, abort)
    _expect(
        result.status is PlanStatus.CANCELLED,
        f"with abort always true, planning ended {result.status.value}, not cancelled "
        f"(abort polled {polls} times)",
    )
    return (
        "it declares cancellation, and with abort always true, planning was cancelled, "
        "with no motion"
    )


def _check_invalid_motion(kit: _Kit) -> str:
    request, scene = kit.request("invalid_motion", ConfigurationGoal(configurations=(GOAL,)))
    validator = kit.validator(request, scene)
    identity: ValidatorIdentity = _adapter("validator.identity", lambda: validator.identity)
    through = GeometricPath(
        group=request.group, joints=request.joints, waypoints=(AROUND_START, AROUND_GOAL)
    )
    report = _adapter("validate_path", lambda: validator.validate_path(through))
    check_validation(report, validator=identity, subject=path_subject(through))
    _expect(not report.valid, "a path through the pillar was reported valid")
    assert report.witness is not None
    _expect(
        report.witness.failure is ValidationFailure.COLLISION,
        f"a path through the pillar was refused for {report.witness.failure.value}, not collision",
    )
    for q, what in (
        (THROUGH_PILLAR, "a state in the pillar"),
        (NEAR_PILLAR, f"a state inside the {CLEARANCE_M * 1000:g} mm clearance"),
    ):
        state = _adapter("validate_state", functools.partial(validator.validate_state, q))
        check_validation(
            state, validator=identity, subject=state_subject(request.group, request.joints, q)
        )
        _expect(not state.valid, f"{what} was reported valid")
    goal = _adapter("validate_state", lambda: validator.validate_state(GOAL))
    _expect(goal.valid, "the goal configuration, which is free, was reported invalid")
    for q, expected in ((GOAL, 0.0), (START, _goal_gap(START, request.goal))):
        distance = _adapter("goal_distance", functools.partial(validator.goal_distance, q))
        _expect(
            isinstance(distance, float) and abs(distance - expected) <= 1e-9,
            f"goal_distance answered {distance!r} where the largest joint gap is {expected:.6g}",
        )
    return (
        "the validator refuses a path through the pillar (collision, at segment "
        f"{report.witness.segment}), a state in it, and a state inside the clearance; "
        "accepts the goal; and measures goal distance as the largest joint gap"
    )


def _check_result_contract(kit: _Kit) -> str:
    kit.succeeded("result_contract")
    return "a PlanResult answering exactly the request, unchanged through its wire form"


def _check_provenance(kit: _Kit) -> str:
    request, scene, result = kit.succeeded("provenance")
    name = _adapter("name", lambda: kit.planner.name)
    _expect(result.planner == name, f"the result names planner {result.planner!r}, not {name!r}")
    identity: ValidatorIdentity = _adapter(
        "validator.identity", lambda: kit.validator(request, scene).identity
    )
    check_bound(identity, request, path="validator")
    for i, report in enumerate(result.validation):
        _expect(
            report.validator == identity,
            f"validation[{i}] is from another validator than Planner.validator answers",
        )
    policy = identity.policy
    return (
        f"planner {name}; {len(result.validation)} report(s) from {identity.implementation} "
        f"under {policy.name} ({policy.guarantee.value}"
        + ("" if policy.resolution is None else f", resolution {policy.resolution:g}")
        + "), bound to the request"
    )


def _check_determinism(kit: _Kit) -> str:
    request, _, first = kit.succeeded("determinism")
    _, again = kit.request("determinism", ConfigurationGoal(configurations=(GOAL,)))
    second = kit.plan(request, again)
    _expect(
        fingerprint(first) == fingerprint(second),
        "two plans of one request, in two scenes of one snapshot, differ",
    )
    return "two plans of one request, in two scenes of one snapshot, are equal"


def _check_preparation(kit: _Kit) -> str:
    request, scene, result = kit.succeeded("preparation")
    validator = kit.validator(request, scene)
    prepared = _adapter(
        "prepare",
        lambda: prepare(
            result,
            scene,
            validator=validator,
            description=kit.description,
            contract=CONTRACT,
            processor=kit.processor,
        ),
    )
    rows = prepared.command.positions
    j = _judge(scene, kit.description, [("command", _states(rows))])
    _expect(j.limit_breach is None, j.limit_breach or "")
    _expect(j.contact_breach is None, j.contact_breach or "")
    gap = _goal_gap(rows[-1], request.goal)
    _expect(gap <= GOAL_TOLERANCE, f"the command ends {gap:.3g} rad from the goal")
    timed = (
        "the planner's trajectory" if result.trajectory is not None else "the processor's timing"
    )
    return (
        f"ready for {CONTRACT.period_ns / 1e6:g} ms linear waypoints from {timed}: "
        f"{len(prepared.checks)} readiness checks passed, and the command, sampled at "
        f"{j.states} states, is within the limits and the clearance and ends at the goal"
    )


def _ends(result: PlanResult) -> list[tuple[str, tuple[float, ...]]]:
    """Where the path and the trajectory, whichever the result carries, end."""
    ends = []
    if result.path is not None:
        ends.append(("path", result.path.waypoints[-1]))
    if result.trajectory is not None:
        ends.append(("trajectory", result.trajectory.goal))
    return ends


def _valid_motion(scene: AnalyticPlanningScene, kit: _Kit, result: PlanResult) -> str:
    """Raise unless every sampled state of ``result`` is within the limits and clear;
    otherwise say how many states were sampled."""
    j = _judge(scene, _scene_description(scene, kit), _motions(result))
    _expect(j.limit_breach is None, j.limit_breach or "")
    _expect(j.contact_breach is None, j.contact_breach or "")
    return f"{j.states} sampled states within the limits and the clearance"


def _scene_description(scene: AnalyticPlanningScene, kit: _Kit) -> RobotDescription:
    """The description ``scene`` was made from: the package's, or a variant's."""
    for description, _ in [(kit.description, None), *kit.variants.values()]:
        if description.fingerprint() == scene.snapshot.description:
            return description
    raise ValidationError("unknown_reference", "the scene is of no description this run made")


def _continuous_gap(q: Sequence[float], goal: Sequence[float]) -> float:
    """The largest joint gap, CONTINUOUS_JOINT's modulo a turn."""
    gaps = []
    for name, a, b in zip(JOINTS, q, goal, strict=True):
        d = a - b
        if name == CONTINUOUS_JOINT:
            d = (d + math.pi) % (2 * math.pi) - math.pi
        gaps.append(abs(d))
    return max(gaps)


def _check_continuous_joint(kit: _Kit) -> str:
    description, planner = kit.variant("continuous")
    request, scene = kit.request(
        "continuous_joint",
        ConfigurationGoal(configurations=(CONTINUOUS_GOAL,)),
        description=description,
    )
    result = kit.plan(request, scene, planner=planner)
    _expect(
        result.status is PlanStatus.SUCCEEDED,
        f"with {CONTINUOUS_JOINT} continuous, a goal at {CONTINUOUS_GOAL[5]:.3g} rad ended "
        f"{result.status.value}: {_why(result)}",
    )
    reached = []
    for label, q in _ends(result):
        gap = _continuous_gap(q, CONTINUOUS_GOAL)
        _expect(
            gap <= GOAL_TOLERANCE,
            f"with {CONTINUOUS_JOINT} continuous, the {label} ends with it at {q[5]:.6g} rad, "
            f"{gap:.3g} from the goal modulo a turn, bound {GOAL_TOLERANCE}",
        )
        reached.append(f"{q[5]:.3g}")
    motion = _valid_motion(scene, kit, result)
    return (
        f"with {CONTINUOUS_JOINT} continuous, a goal at {CONTINUOUS_GOAL[5]:.3g} rad, outside "
        f"[-pi, pi], is reached modulo a turn (at {', '.join(reached)} rad), neither refused "
        f"nor clamped; {motion}, as straight lines in raw joint values"
    )


def _check_allowed_contact(kit: _Kit) -> str:
    first, second = ALLOWED_PAIR
    description, planner = kit.variant("allowed")
    goal = ConfigurationGoal(configurations=(CONTACT,))
    request, scene = kit.request("allowed_contact", goal, description=description)
    result = kit.plan(request, scene, planner=planner)
    _expect(
        result.status is PlanStatus.SUCCEEDED,
        f"with {first}/{second} allowed, a goal where they touch ended "
        f"{result.status.value}: {_why(result)}",
    )
    for label, q in _ends(result):
        gap = _goal_gap(q, goal)
        _expect(gap <= GOAL_TOLERANCE, f"the {label} ends {gap:.3g} rad from the goal")
    motion = _valid_motion(scene, kit, result)
    request, scene = kit.request("allowed_contact", goal)
    refused = kit.plan(request, scene)
    _expect(
        refused.status is PlanStatus.INFEASIBLE,
        f"without the allowance, a goal where {first} and {second} touch ended "
        f"{refused.status.value}, not infeasible: {_why(refused)}",
    )
    return (
        f"with {first}/{second} allowed, a goal where they touch is reached, {motion} "
        "but that pair; without the allowance it is infeasible, with no motion"
    )


def _declared(kit: _Kit, request: PlanningRequest, what: str) -> None:
    """Raise ``_Undeclared`` unless the adapter declares what this case is about: the
    request's goal kind, and ``tsr_path`` if it has a path constraint. Decided from the
    declaration alone, before anything else can fail, so an undeclared capability is
    never reported as another failure. Then the request must negotiate, with the
    processor: a failure there, such as a geometric result with no processor, fails."""
    capabilities = _adapter("capabilities", lambda: kit.planner.capabilities(request))
    needs_path = bool(request.path_constraint)
    if goal_kind(request.goal) not in capabilities.goals or (
        needs_path and ConstraintClass.TSR_PATH not in capabilities.constraints
    ):
        note = "" if kit.unavailable is None else f" here: {kit.unavailable}"
        raise _Undeclared(f"the adapter does not declare {what}{note}")
    negotiate(request, capabilities, kit.processor)


def _region(
    kit: _Kit, case: str, goal: Goal, what: str, path_constraint: Sequence[Tsr] = ()
) -> tuple[AnalyticPlanningScene, PlanResult, str]:
    """``case``'s plan for ``goal`` about TOOL, which must succeed with a valid motion."""
    request, scene = kit.request(case, goal, frame=TOOL, path_constraint=path_constraint)
    _declared(kit, request, what)
    result = kit.plan(request, scene)
    _expect(
        result.status is PlanStatus.SUCCEEDED,
        f"a reachable {what.removesuffix('s')} ended {result.status.value}: {_why(result)}",
    )
    return scene, result, _valid_motion(scene, kit, result)


_AXES = ("x", "y", "z", "roll", "pitch", "yaw")


def _excess(
    coordinates: Sequence[float], bounds: Sequence[tuple[float, float]]
) -> tuple[float, str]:
    """How far the coordinates are outside their bounds at worst, and on which axis:
    zero or less inside."""
    return max(
        (max(low - c, c - high), axis)
        for c, (low, high), axis in zip(coordinates, bounds, _AXES, strict=True)
    )


def _by(excess: float, axis: str) -> str:
    """An excess on one region axis, with its unit, at the first sampled pose beyond it."""
    unit = "mm" if axis in _AXES[:3] else "rad"
    value = excess * 1000 if unit == "mm" else excess
    return f"{value:.3g} {unit} in {axis}"


def _in_region(region: Tsr, pose: Matrix) -> tuple[float, str]:
    """``_excess`` of ``pose`` in ``region``: its coordinates T_w, where the pose is
    origin T_w offset, against the region's bounds."""
    t_w = compose(
        compose(inverse(pose_matrix(region.origin)), pose), inverse(pose_matrix(region.offset))
    )
    return _excess(
        (t_w[0][3], t_w[1][3], t_w[2][3], *rpy(t_w)),
        (*region.position_bounds, *region.rotation_bounds),
    )


def _tool_poses(scene: AnalyticPlanningScene, result: PlanResult) -> Iterator[tuple[str, Matrix]]:
    for label, states in _motions(result):
        for q in states:
            yield label, pose_matrix(scene.forward_kinematics(q, TOOL))


def _check_pose_goal(kit: _Kit) -> str:
    target = _tool_pose(kit, GOAL)
    goal = PoseGoal(
        pose=target, position_tolerance=POSITION_TOLERANCE, rotation_tolerance=ROTATION_TOLERANCE
    )
    scene, result, motion = _region(kit, "pose_goal", goal, "pose goals")
    region = _box(target, POSITION_TOLERANCE, ROTATION_TOLERANCE)
    for label, q in _ends(result):
        excess, axis = _in_region(region, pose_matrix(scene.forward_kinematics(q, TOOL)))
        _expect(
            excess <= REGION_SLACK,
            f"the {label} ends with {TOOL} outside the pose's tolerance by {_by(excess, axis)}",
        )
    return (
        f"the {TOOL} ends within {POSITION_TOLERANCE * 1000:g} mm along and "
        f"{ROTATION_TOLERANCE:g} rad about each of the goal pose's axes; {motion}"
    )


def _check_tsr_goal(kit: _Kit) -> str:
    target = _tool_pose(kit, GOAL)
    region = Tsr(
        origin=target,
        offset=_IDENTITY,
        position_bounds=((-0.01, 0.01), (-0.01, 0.01), (-0.01, 0.01)),
        rotation_bounds=((-0.05, 0.05), (-0.05, 0.05), (-math.pi, math.pi)),
    )
    scene, result, motion = _region(kit, "tsr_goal", TsrGoal(tsrs=(region,)), "tsr goals")
    for label, q in _ends(result):
        excess, axis = _in_region(region, pose_matrix(scene.forward_kinematics(q, TOOL)))
        _expect(
            excess <= REGION_SLACK,
            f"the {label} ends with {TOOL} outside the goal region by {_by(excess, axis)}",
        )
    return (
        f"the {TOOL} ends in the goal region (1 cm box, free yaw), membership computed "
        f"from the reference kinematics; {motion}"
    )


def _check_offset_goal(kit: _Kit) -> str:
    goal = OffsetGoal(
        direction=(0.0, 0.0, 1.0),
        distance=OFFSET_DISTANCE,
        position_tolerance=POSITION_TOLERANCE,
        rotation_tolerance=ROTATION_TOLERANCE,
    )
    scene, result, motion = _region(kit, "offset_goal", goal, "offset goals")
    reference = pose_matrix(scene.forward_kinematics(START, TOOL))
    p, r, d, slack = POSITION_TOLERANCE, ROTATION_TOLERANCE, OFFSET_DISTANCE, REGION_SLACK
    along_bounds = ((-p, p), (-p, p), (-p, d + p), (-r, r), (-r, r), (-r, r))
    samples = 0
    for label, pose in _tool_poses(scene, result):
        samples += 1
        excess, axis = _excess(_line_coordinates(reference, pose), along_bounds)
        _expect(
            excess <= slack,
            f"the {label} takes {TOOL} off the line, beyond its tolerance by {_by(excess, axis)}",
        )
    end_bounds = ((-p, p), (-p, p), (d - p, d + p), (-r, r), (-r, r), (-r, r))
    for label, q in _ends(result):
        pose = pose_matrix(scene.forward_kinematics(q, TOOL))
        excess, axis = _excess(_line_coordinates(reference, pose), end_bounds)
        _expect(
            excess <= slack,
            f"the {label} ends with {TOOL} away from the line's end by {_by(excess, axis)}",
        )
    return (
        f"{samples} sampled {TOOL} poses stay on the vertical line, within "
        f"{p * 1000:g} mm across and {r:g} rad of the start's orientation, and end "
        f"{d * 100:g} cm up; {motion}"
    )


def _check_path_constraint(kit: _Kit) -> str:
    level = Tsr(
        origin=Pose(position=(0.0, 0.0, 0.0), quat_wxyz=_tool_pose(kit, START).quat_wxyz),
        offset=_IDENTITY,
        position_bounds=((-10.0, 10.0), (-10.0, 10.0), (-10.0, 10.0)),
        rotation_bounds=((-0.05, 0.05), (-0.05, 0.05), (-math.pi, math.pi)),
    )
    scene, result, motion = _region(
        kit,
        "path_constraint",
        ConfigurationGoal(configurations=(GOAL,)),
        "tsr_path constraints",
        path_constraint=(level,),
    )
    samples = 0
    for label, pose in _tool_poses(scene, result):
        samples += 1
        excess, axis = _in_region(level, pose)
        _expect(
            excess <= REGION_SLACK,
            f"the {label} takes {TOOL} outside the path constraint by {_by(excess, axis)}",
        )
    for label, q in _ends(result):
        gap = _goal_gap(q, ConfigurationGoal(configurations=(GOAL,)))
        _expect(gap <= GOAL_TOLERANCE, f"the {label} ends {gap:.3g} rad from the goal")
    return (
        f"{samples} sampled {TOOL} poses keep it pointing down within 0.05 rad, as the "
        f"constraint requires, and the motion ends at the goal; {motion}"
    )


_IDENTITY = Pose(position=(0.0, 0.0, 0.0), quat_wxyz=(1.0, 0.0, 0.0, 0.0))


def _tool_pose(kit: _Kit, q: tuple[float, ...]) -> Pose:
    return AnalyticPlanningScene(
        kit.description, reference_snapshot(kit.description, q)
    ).forward_kinematics(q, TOOL)


def _box(pose: Pose, position: float, rotation: float) -> Tsr:
    """The region a pose goal's tolerances bound: each axis of the goal pose's frame."""
    return Tsr(
        origin=pose,
        offset=_IDENTITY,
        position_bounds=((-position, position),) * 3,
        rotation_bounds=((-rotation, rotation),) * 3,
    )


def _line_coordinates(reference: Matrix, pose: Matrix) -> tuple[float, ...]:
    """A pose relative to the vertical line through ``reference``: across in x and y,
    along in z, and its rotation from ``reference``'s about the world's axes."""
    turn = compose(pose, inverse(reference))
    return (
        pose[0][3] - reference[0][3],
        pose[1][3] - reference[1][3],
        pose[2][3] - reference[2][3],
        *rpy(turn),
    )


_REGION_CASES: tuple[tuple[str, Callable[[_Kit], str]], ...] = (
    ("pose_goal", _check_pose_goal),
    ("offset_goal", _check_offset_goal),
    ("tsr_goal", _check_tsr_goal),
    ("path_constraint", _check_path_constraint),
)
"""Cases about poses of TOOL, each not applicable unless the adapter declares it."""


_CONFIGURATION_CASES: tuple[tuple[str, Callable[[_Kit], str]], ...] = (
    ("configuration_goal", _check_configuration_goal),
    ("position_limits", _check_position_limits),
    ("clearance", _check_clearance),
    (
        "clearance_goal",
        lambda kit: _check_refused(
            kit,
            "clearance_goal",
            NEAR_PILLAR,
            f"free but inside the {CLEARANCE_M * 1000:g} mm clearance",
        ),
    ),
    (
        "infeasible_goal",
        lambda kit: _check_refused(kit, "infeasible_goal", THROUGH_PILLAR, "in the pillar"),
    ),
    ("timeout", _check_timeout),
    ("cancellation", _check_cancellation),
    ("invalid_motion", _check_invalid_motion),
    ("result_contract", _check_result_contract),
    ("provenance", _check_provenance),
    ("determinism", _check_determinism),
    ("preparation", _check_preparation),
    ("continuous_joint", _check_continuous_joint),
    ("allowed_contact", _check_allowed_contact),
)
"""The configuration-goal cases, in run order, after ``capabilities``."""


def _identity(kit: _Kit) -> tuple[str, ValidationPolicy | None]:
    request, scene = kit.request("identity", ConfigurationGoal(configurations=(GOAL,)))
    try:
        identity = _adapter("validator.identity", lambda: kit.validator(request, scene).identity)
    except (_Failed, SsrobotError) as e:
        return f"unavailable: {e}", None
    return identity.implementation, identity.policy


def _name(planner: Planner) -> str:
    try:
        return str(_adapter("name", lambda: planner.name))
    except _Failed as e:
        return f"unavailable: {e}"


def _distribution(module: str) -> str | None:
    """The installed distribution providing top-level ``module``, and its version. An
    editable install may list no files, so a distribution named as the module counts."""
    top = module.split(".")[0]
    names = sorted(importlib.metadata.packages_distributions().get(top, []))
    for name in [*names, top]:
        try:
            return f"{name} {importlib.metadata.version(name)}"
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def _run_cases(kit: _Kit) -> None:
    request, _ = kit.request("capabilities", ConfigurationGoal(configurations=(GOAL,)))
    try:
        declared = _adapter("capabilities", lambda: kit.planner.capabilities(request)).goals
    except (_Failed, SsrobotError) as e:
        why = "the adapter's capabilities are unknown: capabilities failed"
        kit.fail("capabilities", str(e))
        for name, _ in (*_CONFIGURATION_CASES, *_REGION_CASES):
            kit.skip(name, why)
        return
    if GoalKind.CONFIGURATION not in declared:
        why = "the adapter does not declare configuration goals"
        kit.skip("capabilities", why)
        for name, _ in _CONFIGURATION_CASES:
            kit.skip(name, why)
    else:
        kit.record("capabilities", lambda: _check_capabilities(kit))
        for name, case in _CONFIGURATION_CASES:
            kit.record(name, functools.partial(case, kit))
    for name, case in _REGION_CASES:
        kit.record(name, functools.partial(case, kit))


def run_planner_conformance(
    make_planner: PlannerFactory,
    *,
    processor: TrajectoryProcessor | None = None,
    unavailable: str | None = None,
) -> PlannerConformanceReport:
    """Build a planner with ``make_planner(reference_package(), "arm")`` and run every
    case against it, with ``processor`` timing results that carry only a path. Two
    cases build another planner the same way, for a variant of the package.
    ``unavailable`` says why the adapter, as built here, declares less than it can, such
    as a missing extra; it is added to the details of the cases it does not declare."""
    package = reference_package()
    description = package.description
    planner = make_planner(package, MANIPULATOR)
    with tempfile.TemporaryDirectory() as root:
        kit = _Kit(
            planner=planner,
            processor=processor,
            package=package,
            make=make_planner,
            root=Path(root),
            unavailable=unavailable,
        )
        _run_cases(kit)
    validator, policy = _identity(kit)
    module = getattr(make_planner, "__module__", None) or "unknown"
    qualname = getattr(make_planner, "__qualname__", None) or type(make_planner).__qualname__
    return PlannerConformanceReport(
        ssrobot=importlib.metadata.version("ssrobot"),
        adapter=f"{module}:{qualname}",
        adapter_distribution=_distribution(module),
        planner=_name(planner),
        processor=None if processor is None else processor.name,
        validator=validator,
        policy=policy,
        package=description.fingerprint(),
        snapshot=reference_snapshot(description, START).fingerprint(),
        world=fingerprint(WORLD),
        contract=CONTRACT,
        checks=tuple(kit.checks),
    )


# -- The command ----------------------------------------------------------------------------


ADAPTERS = {"sscbirrt": "ssrobot.planning._cbirrt:conformance_adapter"}
"""Adapter names the command knows, as the module:attribute they name. ``sscbirrt`` is
``CBiRRT.from_package`` for the reference robot when MuJoCo is installed, and ``CBiRRT``
for configuration goals alone when it is not. Any other ``--adapter`` is a
module:attribute itself."""

UNAVAILABLE = {"sscbirrt": "ssrobot.planning._cbirrt:conformance_unavailable"}
"""For a named adapter, what says why it declares less here than it can, if anything."""

PROCESSORS = {"rest_to_rest": "ssrobot.planning:RestToRestProcessor"}
"""Processor names the command knows; any other ``--processor`` is a module:attribute
called with no arguments."""


def _load(spec: str, known: dict[str, str]) -> Any:
    """The object ``spec`` names: a known name, or ``module:attribute.path``."""
    target = known.get(spec, spec)
    module, colon, attribute = target.partition(":")
    if not colon or not module or not attribute:
        raise ValueError(f"{spec!r} is neither one of {sorted(known)} nor module:attribute")
    obj: Any = importlib.import_module(module)
    for part in attribute.split("."):
        obj = getattr(obj, part)
    return obj


def _run(
    factory: PlannerFactory,
    processor: TrajectoryProcessor | None,
    out: Path,
    adapter: str | None = None,
) -> PlannerConformanceReport:
    """Run the kit and write its report into ``out``. ``adapter`` is the command's name
    for the factory, recorded in place of the factory's own module and name."""
    unavailable = None if adapter not in UNAVAILABLE else _load(adapter, UNAVAILABLE)()
    report = run_planner_conformance(factory, processor=processor, unavailable=unavailable)
    if adapter is not None:
        report = dataclasses.replace(report, adapter=adapter)
    out.mkdir(parents=True, exist_ok=True)
    (out / REPORT).write_text(dumps(report) + "\n")
    return report


def _identity_fields(report: PlannerConformanceReport) -> tuple[object, ...]:
    return (
        report.adapter,
        report.planner,
        report.processor,
        report.validator,
        report.policy,
        report.package,
        report.snapshot,
        report.world,
        report.contract,
    )


def check(
    committed: Path,
    factory: PlannerFactory,
    processor: TrajectoryProcessor | None = None,
    adapter: str | None = None,
) -> list[str]:
    """Regenerate the report ``committed`` holds, twice, and compare: the same checks
    with the same outcomes, none failed, the same adapter, planner, validator, robot,
    snapshot, world, and contract, and the same bytes from both regenerations. Bytes are
    not compared with the committed report: a planner's last bits may differ across
    platforms. Returns the problems found; none means it verifies."""
    path = committed / REPORT
    if not path.is_file():
        return [f"{committed} holds no {REPORT}"]
    try:
        expected = loads(path.read_text(), PlannerConformanceReport)
    except SsrobotError as e:
        return [f"the committed report does not read: {e.code}: {e.message}"]
    problems = []
    with tempfile.TemporaryDirectory() as tmp:
        first = _run(factory, processor, Path(tmp) / "first", adapter)
        _run(factory, processor, Path(tmp) / "second", adapter)
        if [(c.name, c.outcome) for c in first.checks] != [
            (c.name, c.outcome) for c in expected.checks
        ]:
            problems.append("the outcomes differ from the committed report")
        if not first.passed:
            problems.append("a check failed")
        if _identity_fields(first) != _identity_fields(expected):
            problems.append("the regenerated report is of another adapter, robot, or world")
        if (Path(tmp) / "first" / REPORT).read_bytes() != (
            Path(tmp) / "second" / REPORT
        ).read_bytes():
            problems.append("two regenerations here differ")
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ssrobot.planner_conformance",
        description="Run the planner conformance kit against an adapter, or verify a report.",
    )
    parser.add_argument(
        "--adapter",
        required=True,
        help=f"one of {sorted(ADAPTERS)}, or module:factory, called as "
        "factory(package, manipulator)",
    )
    parser.add_argument(
        "--processor",
        help=f"one of {sorted(PROCESSORS)}, or module:attribute called with no arguments, "
        "to time an adapter's geometric results",
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help=f"directory to write {REPORT} into")
    action.add_argument("--check", type=Path, help="a directory holding a report to verify")
    args = parser.parse_args(argv)
    # The report names the adapter as the command was given it, a public module:attribute
    # or a known name, never the module the factory happens to be defined in.
    alias = args.adapter
    try:
        factory = _load(args.adapter, ADAPTERS)
        processor = None if args.processor is None else _load(args.processor, PROCESSORS)()
    except (ImportError, AttributeError, ValueError) as e:
        extra = " (it needs ssrobot[planning])" if "ssrobot.planning" in str(e) else ""
        print(f"cannot load the adapter or processor: {e}{extra}", file=sys.stderr)
        return 2
    if args.check is not None:
        problems = check(args.check, factory, processor, alias)
        for problem in problems:
            print(f"FAILED  {problem}")
        print("verified" if not problems else f"{len(problems)} problem(s)")
        return 0 if not problems else 1
    report = _run(factory, processor, args.out, alias)
    print(f"== {report.planner} ({report.adapter}), validator {report.validator}")
    for c in report.checks:
        print(f"{c.outcome.value:>14}  {c.name}: {c.detail}")
    return 0 if report.passed else 1

"""A minimal planner adapter: the straight joint-space line to a configuration goal.

It is the smallest adapter that satisfies ssrobot's planner contract, written against
public names alone. It plans only configuration goals, returns only a geometric path,
and does not declare cancellation: one straight line is checked too quickly for an abort
to matter, so it ignores ``abort``. It declares exactly that; the conformance kit reports
every other goal kind, and cancellation, as not applicable, and times its paths with the
processor it is given. Its validator checks
states along each line at most ``STEP`` apart in every joint, asking the planning scene
whether each one is valid.

A straight line is one attempt: when the line to every goal is invalid, the attempt
budget is spent and planning ends ``timeout``, as the contract defines it; a start or
goal that is itself invalid is ``infeasible``.

Install it, which installs ``ssrobot[planning]`` for the rest-to-rest processor, and
run the conformance kit against it (docs/planner-adapters.md)::

    pip install ./examples/planner_adapter
    python -m ssrobot.planner_conformance --adapter planner_adapter:make \\
        --processor rest_to_rest --out DIR
"""

from __future__ import annotations

import itertools
import math
import time
from collections.abc import Callable, Sequence

from ssrobot import (
    CapabilityError,
    ConfigurationGoal,
    ConstraintClass,
    Diagnostic,
    GeometricPath,
    GoalKind,
    JointKind,
    MotionValidation,
    PlannerCapabilities,
    PlanningRequest,
    PlanningScene,
    PlanResult,
    PlanStatus,
    ResultForm,
    RobotDescription,
    RobotPackage,
    TimedTrajectory,
)
from ssrobot.planning_contracts import (
    InvalidWitness,
    PathInterpolation,
    ValidationFailure,
    ValidationGuarantee,
    ValidationPolicy,
    ValidationSubject,
    ValidatorIdentity,
    constraints_identity,
    goal_identity,
    motion_identity,
    motion_subject,
    path_identity,
    state_identity,
    state_subject,
    trajectory_identity,
    trajectory_subject,
)

NAME = "straight-line-0.1.0"
"""The planner's name and version."""

STEP = 0.01
"""The validator's resolution: the largest change of any joint between checked states,
in joint units."""


class StraightLineValidator:
    """The ``MotionValidator`` the planner applies to one request in one scene."""

    def __init__(
        self, description: RobotDescription, request: PlanningRequest, scene: PlanningScene
    ) -> None:
        self._scene = scene
        self._request = request
        self._continuous = [
            description.joint(j).kind is JointKind.CONTINUOUS for j in request.joints
        ]
        self._limits = [description.joint(j).limits for j in request.joints]
        self.identity = ValidatorIdentity(
            implementation=NAME,
            policy=ValidationPolicy(
                name="joint_max_subdivision",
                mechanism="joint_subdivision",
                guarantee=ValidationGuarantee.DISCRETE,
                resolution=STEP,
                parameters=(("trajectory", "time_step_of_resolution_at_top_speed"),),
                summary=f"Valid at states at most {STEP} apart in every joint; nothing "
                "is claimed between them. A trajectory is checked at times no joint can "
                "move further apart at its effective velocity limit.",
            ),
            snapshot=request.snapshot,
            group=request.group,
            joints=request.joints,
            constraints=constraints_identity(request),
            goal=goal_identity(request),
        )

    def _failure(self, q: Sequence[float]) -> InvalidWitness | None:
        """Why ``q`` is invalid, without a location, or None if it is valid."""
        if self._scene.is_valid(q):
            return None
        for value, limits in zip(q, self._limits, strict=True):
            if (limits.lower is not None and value < limits.lower) or (
                limits.upper is not None and value > limits.upper
            ):
                return InvalidWitness(
                    failure=ValidationFailure.POSITION_LIMITS, configuration=tuple(q)
                )
        return InvalidWitness(
            failure=ValidationFailure.COLLISION,
            configuration=tuple(q),
            contacts=self._scene.contacts(q),
        )

    def _lines(self, waypoints: Sequence[Sequence[float]]) -> tuple[int, InvalidWitness | None]:
        """Check states along each line; the checks made and the first invalid state."""
        checks = 0
        for i, (a, b) in enumerate(itertools.pairwise(waypoints)):
            n = max(1, math.ceil(max(abs(y - x) for x, y in zip(a, b, strict=True)) / STEP))
            for k in range(n + 1):
                checks += 1
                q = tuple(x + (y - x) * k / n for x, y in zip(a, b, strict=True))
                witness = self._failure(q)
                if witness is not None:
                    return checks, InvalidWitness(
                        failure=witness.failure,
                        segment=i,
                        fraction=k / n,
                        configuration=q,
                        contacts=witness.contacts,
                    )
        return checks, None

    def validate_state(self, q: Sequence[float]) -> MotionValidation:
        group, joints = self._request.group, self._request.joints
        (state,) = state_subject(group, joints, q).waypoints
        witness = self._failure(state)
        return MotionValidation(
            subject=ValidationSubject.STATE,
            motion=state_identity(group, joints, state),
            intervals=0,
            validator=self.identity,
            valid=witness is None,
            witness=witness,
            checks=1,
        )

    def validate_motion(self, q0: Sequence[float], q1: Sequence[float]) -> MotionValidation:
        group, joints = self._request.group, self._request.joints
        waypoints = motion_subject(group, joints, q0, q1).waypoints
        checks, witness = self._lines(waypoints)
        return MotionValidation(
            subject=ValidationSubject.MOTION,
            motion=motion_identity(group, joints, *waypoints),
            interpolation=PathInterpolation.LINEAR,
            intervals=1,
            validator=self.identity,
            valid=witness is None,
            witness=witness,
            checks=checks,
        )

    def validate_path(self, path: GeometricPath) -> MotionValidation:
        checks, witness = self._lines(path.waypoints)
        return MotionValidation(
            subject=ValidationSubject.PATH,
            motion=path_identity(path),
            interpolation=path.interpolation,
            intervals=len(path.waypoints) - 1,
            validator=self.identity,
            valid=witness is None,
            witness=witness,
            checks=checks,
        )

    def validate_trajectory(
        self, trajectory: TimedTrajectory, path: GeometricPath | None = None
    ) -> MotionValidation:
        subject = trajectory_subject(trajectory)
        dt = STEP / max(trajectory.limits.effective_velocity)
        n = max(1, math.ceil(trajectory.duration / dt))
        witness = None
        checks = 0
        for k in range(n + 1):
            checks += 1
            t = trajectory.duration * k / n
            failure = self._failure(trajectory.evaluate(t)[0])
            if failure is not None:
                witness = InvalidWitness(
                    failure=failure.failure,
                    time_s=t,
                    configuration=failure.configuration,
                    contacts=failure.contacts,
                )
                break
        return MotionValidation(
            subject=ValidationSubject.TRAJECTORY,
            motion=trajectory_identity(trajectory),
            law=trajectory.law,
            intervals=len(trajectory.pieces),
            duration_s=subject.duration,
            validator=self.identity,
            valid=witness is None,
            witness=witness,
            checks=checks,
            evidence=None if path is None else path_identity(path),
        )

    def goal_distance(self, q: Sequence[float]) -> float:
        goal = self._request.goal
        assert isinstance(goal, ConfigurationGoal)  # validator() refuses any other
        gaps = []
        for target in goal.configurations:
            gap = 0.0
            for value, aim, continuous in zip(q, target, self._continuous, strict=True):
                d = value - aim
                if continuous:
                    d = (d + math.pi) % (2 * math.pi) - math.pi
                gap = max(gap, abs(d))
            gaps.append(gap)
        return float(min(gaps))


class StraightLinePlanner:
    """A ``Planner``: the straight joint-space line from the start to the first goal
    configuration it can reach, as a geometric path."""

    def __init__(self, description: RobotDescription) -> None:
        self._description = description

    @property
    def name(self) -> str:
        return NAME

    def capabilities(self, request: PlanningRequest) -> PlannerCapabilities:
        return PlannerCapabilities(
            goals=(GoalKind.CONFIGURATION,),
            constraints=tuple(sorted((ConstraintClass.COLLISION, ConstraintClass.POSITION_LIMITS))),
            results=(ResultForm.GEOMETRIC_PATH,),
        )

    def validator(self, request: PlanningRequest, scene: PlanningScene) -> StraightLineValidator:
        """The validator ``plan`` applies to ``request``. It cannot measure the distance
        to a goal kind the planner does not declare, so it refuses such a request."""
        if not isinstance(request.goal, ConfigurationGoal):
            raise CapabilityError(
                "unsupported_goal", "the straight-line planner validates configuration goals only"
            )
        return StraightLineValidator(self._description, request, scene)

    def _ended(
        self, request: PlanningRequest, status: PlanStatus, code: str, message: str
    ) -> PlanResult:
        return PlanResult(
            request=request,
            planner=NAME,
            backend="python",
            status=status,
            diagnostics=(Diagnostic(code=code, message=message),),
        )

    def plan(
        self,
        request: PlanningRequest,
        scene: PlanningScene,
        *,
        abort: Callable[[], bool] | None = None,
    ) -> PlanResult:
        goal = request.goal
        if not isinstance(goal, ConfigurationGoal):
            return self._ended(
                request, PlanStatus.INVALID_INPUT, "unsupported_goal", "configuration goals only"
            )
        deadline = time.monotonic() + request.timeout_s
        validator = self.validator(request, scene)
        if not validator.validate_state(request.start).valid:
            return self._ended(
                request, PlanStatus.INFEASIBLE, "start_invalid", "the start is invalid"
            )
        goals = [q for q in goal.configurations if validator.validate_state(q).valid]
        if not goals:
            return self._ended(
                request, PlanStatus.INFEASIBLE, "goals_invalid", "every goal is invalid"
            )
        for q in goals:
            if time.monotonic() > deadline:
                return self._ended(
                    request, PlanStatus.TIMEOUT, "budget_spent", "the time budget ran out"
                )
            path = GeometricPath(
                group=request.group, joints=request.joints, waypoints=(request.start, q)
            )
            report = validator.validate_path(path)
            if report.valid:
                return PlanResult(
                    request=request,
                    planner=NAME,
                    backend="python",
                    status=PlanStatus.SUCCEEDED,
                    path=path,
                    validation=(report,),
                )
        return self._ended(
            request,
            PlanStatus.TIMEOUT,
            "budget_spent",
            "the straight line to every goal is invalid, and a straight line is the only attempt",
        )


def make(package: RobotPackage, manipulator: str) -> StraightLinePlanner:
    """The conformance kit's factory: a planner for ``package``'s robot. A straight line
    needs nothing of the manipulator."""
    return StraightLinePlanner(package.description)

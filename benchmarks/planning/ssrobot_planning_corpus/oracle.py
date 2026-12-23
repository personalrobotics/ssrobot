"""The corpus's own judge of a motion, independent of every adapter's validator.

Planner adapters validate through the planning scene, and ssrobot's MuJoCo planning
scene checks contacts with sscbirrt's ``NativeCollisionChecker``. The oracle uses
neither. It compiles its own MuJoCo model of the problem's world with
``ssrobot.mujoco.materialize_world_from``, which refuses files that are not the world
the snapshot names (``world_mismatch``), puts the snapshot into it, and then, at states
along a motion at most ``Policy.oracle_step_rad`` apart in every joint:

- runs ``mujoco.mj_kinematics``, with each held object placed at its end effector's
  pose composed with the attachment's transform;
- measures ``mujoco.mj_geomDistance`` for every pair of geoms MuJoCo's own contact
  filter admits (``contype``/``conaffinity``, ``<exclude>``, a body welded to itself or
  to its parent) that the motion can change, less the description's collision
  allowances and each attachment's ``allow``. A pair with one geom moving (the group's
  bodies, everything below them, and what they hold) and one not is an environment pair,
  which must keep the request's ``clearance_m``; a pair with both moving is the robot's
  own, which must not overlap. Two moving bodies with no group joint between them in the
  kinematic tree, a held object counting as part of its end effector frame's body, are
  rigid relative to each other: the motion cannot change their pair, which is left out;
- checks every group joint against its position limits;
- measures each path-constraint region from the frame's MuJoCo site or body pose, with
  its own transforms, not ssik's or sstsr's.

What it reports are findings, never a verdict; ``Findings.violations`` names each rule a
motion broke.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np

from ssrobot import (
    ConfigurationGoal,
    GeometricPath,
    JointKind,
    PlanningRequest,
    Pose,
    RobotPackage,
    SceneSnapshot,
    TimedTrajectory,
    Tsr,
)
from ssrobot.mujoco import materialize_world_from
from ssrobot_planning_corpus._corpus import Policy, Problem

_BODY = mujoco.mjtObj.mjOBJ_BODY
_SITE = mujoco.mjtObj.mjOBJ_SITE
_JOINT = mujoco.mjtObj.mjOBJ_JOINT
_AXES = ("x", "y", "z", "roll", "pitch", "yaw")
DISTANCE_HORIZON_M = 1.0
"""Separations beyond this are reported as this: no rule depends on them."""


class OracleError(Exception):
    """The oracle cannot judge: a frame, goal, or object it cannot resolve."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


def _matrix(pose: Pose) -> np.ndarray:
    m = np.eye(4)
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, np.asarray(pose.quat_wxyz, dtype=float))
    m[:3, :3] = rotation.reshape(3, 3)
    m[:3, 3] = pose.position
    return m


def _inverse(m: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = m[:3, :3].T
    out[:3, 3] = -m[:3, :3].T @ m[:3, 3]
    return out


def _rpy(m: np.ndarray) -> tuple[float, float, float]:
    """Roll, pitch, and yaw about fixed x, y, z: R = Rz(yaw) Ry(pitch) Rx(roll), as
    ``Tsr`` bounds them."""
    return (
        math.atan2(m[2, 1], m[2, 2]),
        math.atan2(-m[2, 0], math.hypot(m[0, 0], m[1, 0])),
        math.atan2(m[1, 0], m[0, 0]),
    )


def region_excess(region: Tsr, pose: np.ndarray) -> tuple[float, str]:
    """How far ``pose`` is outside ``region`` at worst, and on which axis: its
    coordinates T_w, where pose = origin . T_w . offset, against the bounds. Zero or
    less inside."""
    t_w = _inverse(_matrix(region.origin)) @ pose @ _inverse(_matrix(region.offset))
    coordinates = (t_w[0, 3], t_w[1, 3], t_w[2, 3], *_rpy(t_w))
    bounds = (*region.position_bounds, *region.rotation_bounds)
    return max(
        (max(low - c, c - high), axis)
        for c, (low, high), axis in zip(coordinates, bounds, _AXES, strict=True)
    )


def states(waypoints: Sequence[Sequence[float]], step: float) -> Iterator[tuple[float, ...]]:
    """States along straight joint-space lines between ``waypoints``, at most ``step``
    apart in every joint, every waypoint included."""
    yield tuple(float(v) for v in waypoints[0])
    for a, b in itertools.pairwise(waypoints):
        n = max(1, math.ceil(max(abs(y - x) for x, y in zip(a, b, strict=True)) / step))
        for k in range(1, n + 1):
            yield tuple(x + (y - x) * k / n for x, y in zip(a, b, strict=True))


def timed_states(trajectory: TimedTrajectory, step: float) -> Iterator[tuple[float, ...]]:
    """States of ``trajectory`` at times close enough that no joint moves more than
    ``step`` between them at its effective velocity limit, both ends included."""
    dt = step / max(trajectory.limits.effective_velocity)
    n = max(1, math.ceil(trajectory.duration / dt))
    for k in range(n + 1):
        yield trajectory.evaluate(trajectory.duration * k / n)[0]


@dataclass
class Findings:
    """What the oracle measured over one motion."""

    samples: int = 0
    goal_gap: float | None = None
    """The motion's end from the nearest goal configuration, largest joint gap,
    continuous joints modulo a turn."""
    limit_margin: float = math.inf
    limit_joint: str = ""
    environment_pair: str = ""
    """The closest environment pair: one geom moving, one not."""
    environment_distance: float = math.inf
    self_pair: str = ""
    """The closest pair of two moving geoms not rigid relative to each other."""
    self_distance: float = math.inf
    constraint_excess: float | None = None
    constraint_axis: str = ""
    violations: list[str] = field(default_factory=list)

    def environment_margin(self, clearance: float) -> float:
        return self.environment_distance - clearance

    def semantic(self) -> dict[str, Any]:
        return {
            "goal_reached": None if self.goal_gap is None else "goal" not in self.violations,
            "within_limits": "limits" not in self.violations,
            "collision_free": "collision" not in self.violations,
            "constraint_satisfied": (
                None if self.constraint_excess is None else "constraint" not in self.violations
            ),
            "violations": sorted(self.violations),
        }

    def report(self) -> dict[str, Any]:
        def finite(v: float) -> float | None:
            return v if math.isfinite(v) else None

        return {
            **self.semantic(),
            "samples": self.samples,
            "goal_gap": self.goal_gap,
            "limit_margin": finite(self.limit_margin),
            "limit_joint": self.limit_joint,
            "environment_pair": self.environment_pair,
            "environment_distance_m": finite(self.environment_distance),
            "self_pair": self.self_pair,
            "self_distance_m": finite(self.self_distance),
            "constraint_excess": self.constraint_excess,
            "constraint_axis": self.constraint_axis,
        }


@dataclass(frozen=True)
class _Pair:
    first: int
    second: int
    name: str
    environment: bool


class Oracle:
    """One problem's world, compiled independently, with one snapshot in it."""

    def __init__(
        self,
        package: RobotPackage,
        scene: Any,
        snapshot: SceneSnapshot,
        request: PlanningRequest,
        policy: Policy,
    ) -> None:
        world = materialize_world_from(package, world=snapshot.model, scene=scene)
        if world.description != package.description.fingerprint():
            raise OracleError("world_mismatch", "the world is of another description")
        self.description = package.description
        self.policy = policy
        self.request = request
        self.world = world.world
        model = world.model
        self._model = model
        self._data = world.data()
        world.mapping.apply(snapshot, self._data)
        mujoco.mj_kinematics(model, self._data)

        def body(name: str) -> int:
            i = int(mujoco.mj_name2id(model, _BODY, name))
            if i >= 0:
                return i
            site = int(mujoco.mj_name2id(model, _SITE, name))
            if site >= 0:
                return int(model.site_bodyid[site])
            raise OracleError("unknown_frame", f"the model has no body or site {name!r}")

        self._body = body
        self._addresses = [
            int(model.jnt_qposadr[int(mujoco.mj_name2id(model, _JOINT, j))]) for j in request.joints
        ]
        first = {
            int(model.jnt_bodyid[int(mujoco.mj_name2id(model, _JOINT, j))]) for j in request.joints
        }

        def carrier(b: int) -> int:
            """The nearest body at or above ``b`` that a group joint moves, or -1: two
            moving bodies with the same carrier have no group joint between them."""
            while b > 0:
                if b in first:
                    return b
                b = int(model.body_parentid[b])
            return -1

        anchor = {b: carrier(b) for b in range(model.nbody)}
        # Each held object, carried by its end effector's frame, and what it may touch.
        self._held: list[tuple[int, int, np.ndarray, int]] = []
        allowed: set[frozenset[int]] = set()
        objects = dict(world.mapping.objects)
        for attachment in snapshot.attachments:
            frame = self.description.end_effector(attachment.end_effector).frame
            obj = body(attachment.object)
            self._held.append(
                (obj, objects[attachment.object], _matrix(attachment.transform), self._frame(frame))
            )
            anchor[obj] = anchor[body(frame)]
            allowed |= {frozenset((obj, body(name))) for name in attachment.allow}
        for allowance in self.description.collision_allowances:
            allowed.add(frozenset((body(allowance.frame_a), body(allowance.frame_b))))
        excluded = {frozenset((int(s) >> 16, int(s) & 0xFFFF)) for s in model.exclude_signature}
        parent_filter = not (model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)
        weld = [int(w) for w in model.body_weldid]
        pairs, rigid = [], []
        for g1, g2 in itertools.combinations(range(model.ngeom), 2):
            b1, b2 = int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])
            if not (
                model.geom_contype[g1] & model.geom_conaffinity[g2]
                or model.geom_contype[g2] & model.geom_conaffinity[g1]
            ):
                continue
            w1, w2 = weld[b1], weld[b2]
            if w1 == w2:
                continue
            p1, p2 = weld[int(model.body_parentid[w1])], weld[int(model.body_parentid[w2])]
            if parent_filter and w1 and w2 and (w1 == p2 or w2 == p1):
                continue
            if frozenset((b1, b2)) in excluded or frozenset((b1, b2)) in allowed:
                continue
            a1, a2 = anchor[b1], anchor[b2]
            names = sorted(str(mujoco.mj_id2name(model, _BODY, b) or b) for b in (b1, b2))
            if a1 == a2:  # both still, or rigid relative to each other
                if a1 >= 0:
                    rigid.append(_Pair(g1, g2, "/".join(names), False))
                continue
            pairs.append(_Pair(g1, g2, "/".join(names), a1 < 0 or a2 < 0))
        self._pairs = pairs
        self._rigid = rigid
        self._regions = request.path_constraint
        self._region_frame = None if request.frame is None else self._frame(request.frame)
        self._continuous = [
            self.description.joint(j).kind is JointKind.CONTINUOUS for j in request.joints
        ]
        self._bounds = []
        for j in request.joints:
            limits = self.description.joint(j).limits
            self._bounds.append(
                (
                    -math.inf if limits.lower is None else limits.lower,
                    math.inf if limits.upper is None else limits.upper,
                )
            )

    @property
    def pairs(self) -> int:
        return len(self._pairs)

    def _frame(self, name: str) -> int:
        """A frame as a signed index: a site's id + 1, or a body's -(id + 1)."""
        site = int(mujoco.mj_name2id(self._model, _SITE, name))
        if site >= 0:
            return site + 1
        b = int(mujoco.mj_name2id(self._model, _BODY, name))
        if b >= 0:
            return -(b + 1)
        raise OracleError("unknown_frame", f"the model has no body or site {name!r}")

    def _pose(self, frame: int) -> np.ndarray:
        d = self._data
        m = np.eye(4)
        if frame > 0:
            m[:3, :3] = d.site_xmat[frame - 1].reshape(3, 3)
            m[:3, 3] = d.site_xpos[frame - 1]
        else:
            m[:3, :3] = d.xmat[-frame - 1].reshape(3, 3)
            m[:3, 3] = d.xpos[-frame - 1]
        return m

    def place(self, q: Sequence[float]) -> None:
        """Put the group at ``q``, and every held object where its end effector holds it."""
        m, d = self._model, self._data
        for address, value in zip(self._addresses, q, strict=True):
            d.qpos[address] = value
        mujoco.mj_kinematics(m, d)
        if self._held:
            for _, address, transform, frame in self._held:
                pose = self._pose(frame) @ transform
                quat = np.empty(4)
                mujoco.mju_mat2Quat(quat, pose[:3, :3].flatten())
                d.qpos[address : address + 3] = pose[:3, 3]
                d.qpos[address + 3 : address + 7] = quat
            mujoco.mj_kinematics(m, d)

    def frame_pose(self, q: Sequence[float], frame: str) -> np.ndarray:
        self.place(q)
        return self._pose(self._frame(frame))

    def separations(self, q: Sequence[float]) -> list[tuple[float, str, bool]]:
        """Each checked pair's signed distance at ``q``, its name, and whether it is an
        environment pair, which must keep the request's clearance, not the robot's own,
        which must not overlap."""
        self.place(q)
        return [
            (
                float(
                    mujoco.mj_geomDistance(
                        self._model, self._data, p.first, p.second, DISTANCE_HORIZON_M, None
                    )
                ),
                p.name,
                p.environment,
            )
            for p in self._pairs
        ]

    def rigid_separations(self, q: Sequence[float]) -> list[tuple[float, str]]:
        """Each pair left out as rigid, two moving geoms with no group joint between
        them, with its signed distance at ``q``: the same at every state of a motion."""
        self.place(q)
        return [
            (
                float(
                    mujoco.mj_geomDistance(
                        self._model, self._data, p.first, p.second, DISTANCE_HORIZON_M, None
                    )
                ),
                p.name,
            )
            for p in self._rigid
        ]

    def goal_gap(self, q: Sequence[float]) -> float:
        goal = self.request.goal
        if not isinstance(goal, ConfigurationGoal):
            raise OracleError("unsupported_goal", "the oracle judges configuration goals only")

        def gap(target: Sequence[float]) -> float:
            worst = 0.0
            for a, b, continuous in zip(q, target, self._continuous, strict=True):
                d = a - b
                if continuous:
                    d = math.remainder(d, 2 * math.pi)
                worst = max(worst, abs(d))
            return worst

        return min(gap(g) for g in goal.configurations)

    def judge(self, waypoints: Iterator[tuple[float, ...]], end: Sequence[float]) -> Findings:
        """The findings over every state ``waypoints`` yields, ending at ``end``."""
        policy = self.policy
        f = Findings()
        for q in waypoints:
            f.samples += 1
            for value, (lower, upper), name in zip(
                q, self._bounds, self.request.joints, strict=True
            ):
                margin = min(value - lower, upper - value)
                if margin < f.limit_margin:
                    f.limit_margin, f.limit_joint = margin, name
            for distance, pair, environment in self.separations(q):
                if environment:
                    if distance < f.environment_distance:
                        f.environment_distance, f.environment_pair = distance, pair
                elif distance < f.self_distance:
                    f.self_distance, f.self_pair = distance, pair
            if self._regions and self._region_frame is not None:
                pose = self._pose(self._region_frame)
                for region in self._regions:
                    excess, axis = region_excess(region, pose)
                    if f.constraint_excess is None or excess > f.constraint_excess:
                        f.constraint_excess, f.constraint_axis = excess, axis
        f.goal_gap = self.goal_gap(end)
        if f.goal_gap > policy.goal_tolerance:
            f.violations.append("goal")
        if f.limit_margin < -policy.limit_tolerance:
            f.violations.append("limits")
        tolerance = policy.distance_tolerance
        if (
            f.environment_margin(self.request.clearance_m) < -tolerance
            or f.self_distance < -tolerance
        ):
            f.violations.append("collision")
        if f.constraint_excess is not None and f.constraint_excess > policy.region_slack:
            f.violations.append("constraint")
        return f

    def path(self, path: GeometricPath) -> Findings:
        return self.judge(states(path.waypoints, self.policy.oracle_step_rad), path.waypoints[-1])

    def trajectory(self, trajectory: TimedTrajectory) -> Findings:
        return self.judge(timed_states(trajectory, self.policy.oracle_step_rad), trajectory.goal)

    def command(self, positions: Sequence[Sequence[float]]) -> Findings:
        """A runtime command, as the linear path between its waypoints it executes."""
        return self.judge(states(positions, self.policy.oracle_step_rad), positions[-1])


def oracle_for(problem: Problem, request: PlanningRequest | None = None) -> Oracle:
    """The oracle of ``problem``'s world and snapshot, for its request or ``request``."""
    return Oracle(
        problem.package(),
        problem.scene,
        problem.snapshot,
        problem.request if request is None else request,
        problem.policy,
    )

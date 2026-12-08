"""The planner conformance kit's reference world: a UR5 arm by a table and a pillar.

Everything a planner is judged against is stated here, in closed form, independent of
any simulator or collision library:

- **Kinematics.** UR5's standard Denavit-Hartenberg parameters (``UR5_DH``), with the
  arm mounted as ssrobot's ``ur5_like`` example package mounts it: its base at the world
  origin, turned half a turn about z. Each link's frame is UR5's physical link frame,
  world-aligned at q = 0 on its joint's axis, at the offsets ``LINK_ORIGINS`` states. The
  flange is DH frame 6; the gripper and tcp frames, and the fingers, are fixed to it.
- **Collision geometry.** Spheres along each link that the arm moves (``SPHERES``), and
  two axis-aligned boxes: a table whose top is the base's mount, and a pillar
  (``BOXES``). Signed distances are closed-form: sphere to box, and sphere to sphere.
- **Rules.** The moving links keep ``clearance_m`` from the environment, the table and
  the pillar. They keep no clearance from each other, as sscbirrt's clearance does
  not, and only the pairs in ``SELF_PAIRS`` are checked: links two or more apart in
  the chain, except the wrist's links and the hand, which are close-packed by design.
  A pair the description allows (``RobotDescription.collision_allowances``) is never
  counted.

``AnalyticPlanningScene`` is a ``PlanningScene`` over this world, with no native
checker, so a planner adapter must plan through ``is_valid`` and
``forward_kinematics``. The world is a declaration, not a model of the package's MJCF
geometry: the spheres are the kit's own approximation of the links, and the package's
MuJoCo model is checked against the kinematics, not the other way round.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from ssrobot._wire import Value, fingerprint, meta
from ssrobot.conventions import Pose, Timestamp
from ssrobot.description import RobotDescription
from ssrobot.errors import ValidationError
from ssrobot.scene import Contact, ContactKind, SceneSnapshot

Matrix = tuple[tuple[float, ...], ...]
"""A 4x4 homogeneous transform, row by row."""

UR5_DH = (
    # (d, a, alpha) for joints 1 to 6, in meters and radians: Universal Robots' published
    # UR5 parameters, as in ur_description.
    (0.089159, 0.0, math.pi / 2),
    (0.0, -0.425, 0.0),
    (0.0, -0.39225, 0.0),
    (0.10915, 0.0, math.pi / 2),
    (0.09465, 0.0, -math.pi / 2),
    (0.0823, 0.0, 0.0),
)
"""UR5's DH parameters: joint i rotates about DH frame i-1's z axis by q_i, and
frame i = frame i-1 . Rz(q_i) . Tz(d_i) . Tx(a_i) . Rx(alpha_i)."""

BASE_YAW = math.pi
"""The base frame's turn about the world's z axis: Universal Robots mount the arm so
that it reaches along +x at home, as ``ur5_like`` does."""

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")
"""The arm's joints, in DH order, as ``ur5_like`` names them."""

LINK_ORIGINS = (
    ("shoulder_link", (0.0, 0.0, 0.089159)),
    ("upper_arm_link", (0.0, -0.13585, 0.089159)),
    ("forearm_link", (-0.425, -0.01615, 0.089159)),
    ("wrist_1_link", (-0.81725, -0.01615, 0.089159)),
    ("wrist_2_link", (-0.81725, -0.10915, 0.089159)),
    ("wrist_3_link", (-0.81725, -0.10915, -0.005491)),
)
"""Each link frame's origin in the base frame at q = 0, where every link frame is
aligned with the base. Link i is moved by joint i, and its origin lies on that joint's
axis: UR5's shoulder offset d4 = 0.10915 is split over three origins as on the real arm
(0.13585 - 0.1197 + 0.093), which moves no axis."""

TCP_OFFSET = 0.065
"""The tcp frame's distance from the flange along the flange's z axis, in meters."""

FINGER_ORIGIN = (0.0, 0.006, 0.03)
"""The left finger's frame in the gripper frame at zero opening; the right finger's is
mirrored in y. Each finger slides outward along y by its joint's position."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Sphere(Value):
    """A collision sphere fixed to one frame of the arm."""

    frame: str = field(metadata=meta("The frame it moves with."))
    center: tuple[float, float, float] = field(metadata=meta("Its center in that frame.", unit="m"))
    radius: float = field(metadata=meta("Its radius.", unit="m"))


@dataclass(frozen=True, slots=True, kw_only=True)
class Box(Value):
    """An axis-aligned box of the environment."""

    name: str = field(metadata=meta("Its name: a fixture of the reference snapshot."))
    center: tuple[float, float, float] = field(metadata=meta("Its center in the world.", unit="m"))
    half_extents: tuple[float, float, float] = field(
        metadata=meta("Half its size along x, y, and z.", unit="m")
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class ReferenceWorld(Value):
    """The declared world: the robot it is for, the kinematics it states, its spheres,
    its boxes, and the self-collision pairs it checks. Its fingerprint identifies it in
    a conformance report."""

    robot: str = field(metadata=meta("The robot description's name."))
    kinematics: str = field(metadata=meta("How the frames are computed."))
    dh: tuple[tuple[float, float, float], ...] = field(
        metadata=meta("UR5's (d, a, alpha) per joint; see UR5_DH.")
    )
    spheres: tuple[Sphere, ...] = field(metadata=meta("The moving links' spheres."))
    boxes: tuple[Box, ...] = field(metadata=meta("The environment."))
    self_pairs: tuple[tuple[str, str], ...] = field(
        metadata=meta("Pairs of frames whose spheres may not overlap.")
    )


def _sphere(frame: str, x: float, y: float, z: float, r: float) -> Sphere:
    return Sphere(frame=frame, center=(x, y, z), radius=r)


SPHERES = (
    # The shoulder housing, about its pan axis.
    _sphere("shoulder_link", 0.0, 0.0, 0.0, 0.06),
    # The upper arm: its joint housing, its length along -x, and the elbow housing.
    _sphere("upper_arm_link", 0.0, 0.0, 0.0, 0.06),
    *(_sphere("upper_arm_link", -x, 0.0, 0.0, 0.045) for x in (0.06, 0.12, 0.18, 0.24, 0.30)),
    _sphere("upper_arm_link", -0.365, 0.0, 0.0, 0.045),
    _sphere("upper_arm_link", -0.425, 0.0, 0.0, 0.05),
    # The forearm: its elbow housing and its length along -x.
    _sphere("forearm_link", 0.0, 0.0, 0.0, 0.045),
    *(_sphere("forearm_link", -x, 0.0, 0.0, 0.035) for x in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3)),
    _sphere("forearm_link", -0.35, 0.0, 0.0, 0.035),
    # The wrist housings.
    _sphere("wrist_1_link", 0.0, -0.01, 0.0, 0.04),
    _sphere("wrist_2_link", 0.0, 0.0, -0.01, 0.04),
    _sphere("wrist_3_link", 0.0, -0.02, 0.0, 0.0375),
    _sphere("wrist_3_link", 0.0, -0.06, 0.0, 0.0375),
    # The palm, across the fingers' opening, and each finger's pad.
    *(_sphere("gripper", 0.0, y, 0.015, 0.02) for y in (-0.035, 0.0, 0.035)),
    *(
        _sphere(f, 0.0, 0.0, z, 0.01)
        for f in ("left_finger", "right_finger")
        for z in (0.015, 0.035)
    ),
)
"""The kit's collision spheres, in their frames' coordinates."""

BOXES = (
    Box(name="pillar", center=(0.45, 0.3, 0.4), half_extents=(0.05, 0.05, 0.4)),
    Box(name="table", center=(0.0, 0.0, -0.05), half_extents=(1.0, 1.0, 0.05)),
)
"""The environment, sorted by name: a 10 cm square pillar 0.8 m tall, and a 2 m square
table 10 cm thick whose top, at z = 0, is the base's mount."""

_CHAIN = (
    ("shoulder_link",),
    ("upper_arm_link",),
    ("forearm_link",),
    ("wrist_1_link",),
    ("wrist_2_link",),
    ("wrist_3_link",),
    ("gripper", "left_finger", "right_finger"),
)
_WRIST = 3
"""Links from this index on are the wrist and the hand."""

SELF_PAIRS = tuple(
    sorted(
        (a, b) if a < b else (b, a)
        for i, first in enumerate(_CHAIN)
        for j, second in enumerate(_CHAIN)
        if j >= i + 2 and not (i >= _WRIST and j >= _WRIST)
        for a in first
        for b in second
    )
)
"""Frames whose spheres are checked against each other."""

WORLD = ReferenceWorld(
    robot="ur5_like",
    kinematics="UR5 DH from the world, base turned BASE_YAW about z; link frames at LINK_ORIGINS",
    dh=UR5_DH,
    spheres=SPHERES,
    boxes=BOXES,
    self_pairs=SELF_PAIRS,
)


# -- Transforms ------------------------------------------------------------------------


def _mul(a: Matrix, b: Matrix) -> Matrix:
    return tuple(
        tuple(sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)) for i in range(4)
    )


def _rz(t: float) -> Matrix:
    c, s = math.cos(t), math.sin(t)
    return ((c, -s, 0.0, 0.0), (s, c, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))


def _rx(t: float) -> Matrix:
    c, s = math.cos(t), math.sin(t)
    return ((1.0, 0.0, 0.0, 0.0), (0.0, c, -s, 0.0), (0.0, s, c, 0.0), (0.0, 0.0, 0.0, 1.0))


def _translation(x: float, y: float, z: float) -> Matrix:
    return ((1.0, 0.0, 0.0, x), (0.0, 1.0, 0.0, y), (0.0, 0.0, 1.0, z), (0.0, 0.0, 0.0, 1.0))


def _inverse(m: Matrix) -> Matrix:
    r = [[m[j][i] for j in range(3)] for i in range(3)]
    t = [-sum(r[i][k] * m[k][3] for k in range(3)) for i in range(3)]
    return (
        (r[0][0], r[0][1], r[0][2], t[0]),
        (r[1][0], r[1][1], r[1][2], t[1]),
        (r[2][0], r[2][1], r[2][2], t[2]),
        (0.0, 0.0, 0.0, 1.0),
    )


def _point(m: Matrix, p: Sequence[float]) -> tuple[float, float, float]:
    return (
        m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
        m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
        m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
    )


def _pose(m: Matrix) -> Pose:
    """The pose of a homogeneous transform, its quaternion with w >= 0."""
    r = m
    trace = r[0][0] + r[1][1] + r[2][2]
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        q = (0.25 * s, (r[2][1] - r[1][2]) / s, (r[0][2] - r[2][0]) / s, (r[1][0] - r[0][1]) / s)
    elif r[0][0] > r[1][1] and r[0][0] > r[2][2]:
        s = 2.0 * math.sqrt(1.0 + r[0][0] - r[1][1] - r[2][2])
        q = ((r[2][1] - r[1][2]) / s, 0.25 * s, (r[0][1] + r[1][0]) / s, (r[0][2] + r[2][0]) / s)
    elif r[1][1] > r[2][2]:
        s = 2.0 * math.sqrt(1.0 + r[1][1] - r[0][0] - r[2][2])
        q = ((r[0][2] - r[2][0]) / s, (r[0][1] + r[1][0]) / s, 0.25 * s, (r[1][2] + r[2][1]) / s)
    else:
        s = 2.0 * math.sqrt(1.0 + r[2][2] - r[0][0] - r[1][1])
        q = ((r[1][0] - r[0][1]) / s, (r[0][2] + r[2][0]) / s, (r[1][2] + r[2][1]) / s, 0.25 * s)
    norm = math.sqrt(sum(v * v for v in q))
    sign = -1.0 if q[0] < 0.0 else 1.0
    w, x, y, z = (sign * v / norm for v in q)
    return Pose(position=(m[0][3], m[1][3], m[2][3]), quat_wxyz=(w, x, y, z))


def pose_matrix(pose: Pose) -> Matrix:
    """The homogeneous transform of ``pose``."""
    w, x, y, z = pose.quat_wxyz
    px, py, pz = pose.position
    return (
        (1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), px),
        (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), py),
        (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y), pz),
        (0.0, 0.0, 0.0, 1.0),
    )


def compose(a: Matrix, b: Matrix) -> Matrix:
    """The transform ``a`` then ``b``: their product."""
    return _mul(a, b)


def inverse(m: Matrix) -> Matrix:
    """The inverse of a rigid transform."""
    return _inverse(m)


def rpy(m: Matrix) -> tuple[float, float, float]:
    """Roll, pitch, and yaw of ``m``'s rotation about fixed x, y, z axes:
    R = Rz(yaw) Ry(pitch) Rx(roll), as ``Tsr`` defines its rotation bounds."""
    return (
        math.atan2(m[2][1], m[2][2]),
        math.atan2(-m[2][0], math.hypot(m[0][0], m[1][0])),
        math.atan2(m[1][0], m[0][0]),
    )


def _dh_frames(q: Sequence[float]) -> list[Matrix]:
    """DH frames 0 to 6 in the world at ``q``."""
    frames = [_rz(BASE_YAW)]
    for (d, a, alpha), angle in zip(UR5_DH, q, strict=True):
        step = _mul(_mul(_rz(angle), _translation(a, 0.0, d)), _rx(alpha))
        frames.append(_mul(frames[-1], step))
    return frames


_ZERO = _dh_frames((0.0,) * 6)


def frames(arm: Sequence[float], fingers: Sequence[float] = (0.0, 0.0)) -> dict[str, Matrix]:
    """Every frame of ``ur5_like`` in the world: ``arm`` is the six arm joints in
    ``JOINTS`` order, ``fingers`` the left and right finger joints."""
    if len(arm) != 6:
        raise ValidationError("shape_mismatch", f"{len(arm)} values for 6 arm joints")
    dh = _dh_frames(arm)
    out: dict[str, Matrix] = {
        "world": _translation(0.0, 0.0, 0.0),
        "base": dh[0],
    }
    for i, (name, origin) in enumerate(LINK_ORIGINS):
        # Link i+1 turns with joint i+1 about DH frame i's z axis; at q = 0 it is the
        # base-aligned frame at its origin.
        fixed = _mul(_inverse(_ZERO[i]), _mul(_ZERO[0], _translation(*origin)))
        out[name] = _mul(_mul(dh[i], _rz(arm[i])), fixed)
    flange = dh[6]
    left, right = fingers
    out["flange"] = flange
    out["ft_site"] = flange
    out["gripper"] = flange
    out["tcp"] = _mul(flange, _translation(0.0, 0.0, TCP_OFFSET))
    x, y, z = FINGER_ORIGIN
    out["left_finger"] = _mul(flange, _translation(x, y + left, z))
    out["right_finger"] = _mul(flange, _translation(x, -y - right, z))
    return out


# -- Distances --------------------------------------------------------------------------


def _box_distance(p: Sequence[float], box: Box) -> float:
    """The signed distance from point ``p`` to ``box``: negative inside."""
    d = [abs(p[i] - box.center[i]) - box.half_extents[i] for i in range(3)]
    outside = math.sqrt(sum(max(v, 0.0) ** 2 for v in d))
    return outside + min(max(d), 0.0)


@dataclass(frozen=True, slots=True)
class Separation:
    """The smallest signed distance between two named parts at one configuration."""

    kind: ContactKind
    first: str
    second: str
    distance: float


def separations(arm: Sequence[float], fingers: Sequence[float] = (0.0, 0.0)) -> list[Separation]:
    """Every checked pair's signed distance at this configuration: each moving frame
    against each box, and each pair in ``SELF_PAIRS``, sorted by kind and names."""
    poses = frames(arm, fingers)
    centers: dict[str, list[tuple[tuple[float, float, float], float]]] = {}
    for s in SPHERES:
        centers.setdefault(s.frame, []).append((_point(poses[s.frame], s.center), s.radius))
    out = []
    for frame in sorted(centers):
        for box in BOXES:
            d = min(_box_distance(c, box) - r for c, r in centers[frame])
            out.append(Separation(ContactKind.ROBOT_ENVIRONMENT, frame, box.name, d))
    for a, b in SELF_PAIRS:
        d = min(
            math.dist(ca, cb) - ra - rb for ca, ra in centers.get(a, ()) for cb, rb in centers[b]
        )
        out.append(Separation(ContactKind.SELF_COLLISION, a, b, d))
    return sorted(out, key=lambda s: (s.kind.value, s.first, s.second))


def disallowed(
    separations: Sequence[Separation],
    clearance_m: float,
    allowed: frozenset[tuple[str, str]] = frozenset(),
) -> list[Separation]:
    """The separations that are disallowed contacts: within ``clearance_m`` of the
    environment, or overlapping between the arm's own links, unless the pair is in
    ``allowed`` (frame pairs, the smaller name first, as ``CollisionAllowance`` stores
    them)."""
    return [
        s
        for s in separations
        if s.distance < (clearance_m if s.kind is ContactKind.ROBOT_ENVIRONMENT else 0.0)
        and (s.first, s.second) not in allowed
    ]


# -- The planning scene ------------------------------------------------------------------


RUNTIME = "planner_conformance"
"""The runtime name recorded in the reference snapshots."""


def reference_snapshot(
    description: RobotDescription, arm: Sequence[float], fingers: Sequence[float] = (0.04, 0.04)
) -> SceneSnapshot:
    """A snapshot of ``description`` (``ur5_like``) in the reference world, with the arm
    at ``arm`` and the fingers at ``fingers``: built by hand, so a request built from it
    and ``description`` is accepted where the description and snapshot are checked."""
    if description.name != WORLD.robot:
        raise ValidationError(
            "unknown_reference",
            f"the reference world is for {WORLD.robot!r}, not {description.name!r}",
        )
    values = dict(zip(JOINTS, arm, strict=True))
    values.update(zip(("left_finger_joint", "right_finger_joint"), fingers, strict=True))
    joints = tuple(j.name for j in description.joints)
    return SceneSnapshot(
        description=description.fingerprint(),
        runtime=RUNTIME,
        model=f"{RUNTIME}:{fingerprint(WORLD)}",
        stamp=Timestamp(clock=RUNTIME, time_ns=0),
        revision=0,
        joints=joints,
        positions=tuple(float(values[j]) for j in joints),
        fixtures=tuple(b.name for b in BOXES),
    )


class AnalyticPlanningScene:
    """A ``PlanningScene`` for the arm in the reference world, from a reference snapshot:
    closed-form forward kinematics and signed distances, and no native checker."""

    def __init__(
        self,
        description: RobotDescription,
        snapshot: SceneSnapshot,
        group: str = "arm",
        *,
        clearance_m: float = 0.0,
    ) -> None:
        if snapshot.model != f"{RUNTIME}:{fingerprint(WORLD)}":
            raise ValidationError("snapshot_mismatch", "the snapshot is not of the reference world")
        if description.component_joints(group) != JOINTS:
            raise ValidationError("joint_mismatch", f"{group!r} is not the arm's six joints")
        self._description = description
        self._snapshot = snapshot
        self._group = group
        self._clearance_m = float(clearance_m)
        self._allowed = frozenset((a.frame_a, a.frame_b) for a in description.collision_allowances)
        self._fingers = (
            snapshot.position("left_finger_joint"),
            snapshot.position("right_finger_joint"),
        )
        limits = [description.joint(j).limits for j in JOINTS]
        self._bounds = [
            (
                -math.inf if lim.lower is None else lim.lower,
                math.inf if lim.upper is None else lim.upper,
            )
            for lim in limits
        ]

    @property
    def group(self) -> str:
        return self._group

    @property
    def joints(self) -> tuple[str, ...]:
        return JOINTS

    @property
    def snapshot(self) -> SceneSnapshot:
        return self._snapshot

    @property
    def clearance_m(self) -> float:
        return self._clearance_m

    def _configuration(self, q: Sequence[float]) -> tuple[float, ...]:
        values = tuple(float(v) for v in q)
        if len(values) != len(JOINTS) or not all(math.isfinite(v) for v in values):
            raise ValidationError("shape_mismatch", "one finite value per arm joint", path="q")
        return values

    def forward_kinematics(self, q: Sequence[float], frame: str) -> Pose:
        poses = frames(self._configuration(q), self._fingers)
        if frame not in poses:
            raise ValidationError("unknown_reference", f"unknown frame {frame!r}", path="frame")
        return _pose(poses[frame])

    def within_limits(self, q: Sequence[float]) -> bool:
        """Whether ``q`` is within the description's position limits."""
        return all(
            lo <= v <= hi for v, (lo, hi) in zip(self._configuration(q), self._bounds, strict=True)
        )

    @property
    def allowed(self) -> frozenset[tuple[str, str]]:
        """The description's collision allowances: frame pairs never counted."""
        return self._allowed

    def separations(self, q: Sequence[float]) -> list[Separation]:
        """Every checked pair's signed distance at ``q``."""
        return separations(self._configuration(q), self._fingers)

    def contacts(self, q: Sequence[float]) -> tuple[Contact, ...]:
        return tuple(
            Contact(kind=s.kind, first=s.first, second=s.second, distance=s.distance)
            for s in disallowed(self.separations(q), self._clearance_m, self._allowed)
        )

    def is_valid(self, q: Sequence[float]) -> bool:
        return self.within_limits(q) and not self.contacts(q)

    def native(self) -> None:
        return None

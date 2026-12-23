"""Freeze the planning corpus: write ``ssrobot_planning_corpus/data`` from its sources.

The corpus is authored here and committed frozen; the package only ever reads the
frozen copy. Every ur5_like package file is copied verbatim from
``examples/packages/ur5_like`` (two problems use a variant, changed as the planner
conformance kit changes it), every ur5_like scene from ``tools/scenes`` or the planner
comparison, and each snapshot and request is built from those files and the
declarations below. Geodude's and ADA's worlds, their scenes and the license texts in
``licenses/`` are captured from their pinned sources by
``benchmarks/planning/capture/geodude_world.py`` and
``benchmarks/planning/capture/ada_world.py``, which need Geodude or ADA's assets installed, and are
committed once, in the corpus: this script copies them from the committed corpus
verbatim, and each capture script's ``check`` captures them again to compare. This script
writes ``licenses/NOTICE.md`` from the worlds' ``provenance.json``. Run from the
repository root, with ssrobot-planning-corpus installed::

    python benchmarks/planning/tools/freeze.py --out DIR   # write a corpus into the new DIR
    python benchmarks/planning/tools/freeze.py --check     # rebuild it, compare with the committed

The committed corpus was frozen on Linux x86-64, and ``--check`` reproduces its bytes
there. Elsewhere files may differ in their last bits: the held objects' poses and the
path constraint's orientation are MuJoCo's forward kinematics, whose round-off differs
on macOS arm64 (components of order 1e-17, and one ulp).

Every problem's start must be valid by the oracle, and its goal valid if the problem is
feasible and in collision if it is not; a problem whose straight line is declared
blocked must be, by what it names. No pair the oracle leaves out as rigid may overlap
at a start, so leaving it out hides no collision. Freezing fails otherwise.

A frozen corpus is immutable: a changed problem is a new corpus version, and its
reports are generated again.
"""

from __future__ import annotations

import argparse
import filecmp
import hashlib
import json
import math
import shutil
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from ssrobot_planning_corpus._corpus import Policy
from ssrobot_planning_corpus.oracle import Oracle, states

from ssrobot import (
    Attachment,
    ConfigurationGoal,
    JointKind,
    ObjectState,
    Pose,
    RobotPackage,
    SceneSnapshot,
    Timestamp,
    Tsr,
    dumps,
    load_package,
)
from ssrobot.mujoco import MujocoRuntime, materialize_world_from
from ssrobot.planning_contracts import build_request

REPO = Path(__file__).resolve().parents[3]
CORPUS = REPO / "benchmarks" / "planning" / "ssrobot_planning_corpus" / "data"
VERSION = "0.4.0"
"""The corpus version. Its minor number moves whenever a problem is added, changed or
dropped, and the reports are generated again; see the README."""
SCENES = {
    "pillar": REPO / "examples" / "planner_comparison" / "planner_comparison" / "pillar.xml",
    "clutter": Path(__file__).resolve().parent / "scenes" / "clutter.xml",
    "held": Path(__file__).resolve().parent / "scenes" / "held.xml",
    "geodude-recycling": CORPUS / "scenes" / "geodude-recycling" / "scene.xml",
    "ada-cylinder": CORPUS / "scenes" / "ada-cylinder" / "scene.xml",
}
SOURCE_PACKAGE = REPO / "examples" / "packages" / "ur5_like"
WORLDS = ("geodude", "ada")
"""Captured worlds, each a package under ``worlds/``, copied from the committed corpus."""
CAPTURED = (*(f"worlds/{w}" for w in WORLDS), "licenses")
"""What ``benchmarks/planning/capture/`` writes, besides the scenes, copied verbatim; all but
``licenses/NOTICE.md``, which this script writes."""
NOTICE = "licenses/NOTICE.md"

MANIPULATOR = "arm"
SEEDS = (0, 1, 2, 3, 4)
TIME_BUDGET_S = 10.0
CLEARANCE_M = 0.005
"""The clearance every request keeps, as the planner comparison's: the ur5_like base is
7.2 mm from the shoulder housing at every configuration, and MuJoCo does not
parent-filter that pair."""
FINGERS = (0.04, 0.04)
"""The fingers, open, in every snapshot."""
READY = "ready"
"""Geodude's start: the keyframe its MuJoCo profile starts it at, every joint."""
POLICY = {
    "oracle_step_rad": 0.01,
    "limit_tolerance": 1e-9,
    "distance_tolerance": 1e-9,
    "goal_tolerance": 1e-3,
    "region_slack": 1e-3,
    "contract": {"period_ns": 8_000_000, "interpolation": "linear", "fixed_period": True},
}

_HOME = (0.0, -math.pi / 2, math.pi / 2, -math.pi / 2, -math.pi / 2, 0.0)
_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")


def home(pan: float, **joints: float) -> tuple[float, ...]:
    """UR's home, the hand pointing down, turned to ``pan``, with ``joints`` changed: the
    planner conformance kit's ``_home``."""
    q = [pan, *_HOME[1:]]
    for name, value in joints.items():
        q[_JOINTS.index(name)] = value
    return tuple(q)


# The planner conformance kit's states (ssrobot.planner_conformance), by value.
START = home(-1.0)
GOAL = home(0.15, shoulder_lift=-1.4, elbow=1.2, wrist_1=-1.4, wrist_3=6.2)
AROUND_START, AROUND_GOAL = home(-0.5), home(1.0)
THROUGH_PILLAR = home(0.5)
CONTINUOUS_GOAL = home(
    0.15, shoulder_lift=-1.4, elbow=1.2, wrist_1=-1.4, wrist_3=-1.0 - 2 * math.pi
)
CONTACT = (-1.0, -1.733, 2.281, 0.267, -2.27, 0.981)
"""The left finger 11 mm into the forearm, every other pair of the arm at least 11 mm
apart, and the world 77 mm away, in the MuJoCo model. The kit's own CONTACT puts the
palm into the forearm too in MuJoCo's geometry, so this state replaces it."""
ALLOWED_PAIR = ("forearm_link", "left_finger")
CONTINUOUS_JOINT = "wrist_3"

GEODUDE_ARM = "right_arm"
GEODUDE_CLEARANCE_M = 0.0
"""Geodude's requests keep no clearance, as ``GeodudeArm.move_to``'s do."""
GEODUDE_GOAL = (3.389, -2.145, -1.315, -0.98, 1.787, 0.038)
"""The right arm's goal in Geodude's planner comparison (personalrobotics/geodude@88fe6b3,
``scripts/planner_comparison.py``): its straight line from the start sweeps the right
wrist and gripper through the left arm, at rest at ``ready``."""
GEODUDE_INTO_BIN = (3.553, -0.17, -0.844, 1.015, 0.411, -0.643)
"""The right gripper pointing down over the right bin's centre, holding the can level
inside the bin, its centre 0.75 m up, its top 24 mm below the rim: a solution of the
arm's inverse kinematics, rounded. The straight line from ``ready`` sweeps the can
through the bin's front wall."""
GEODUDE_IN_LEFT_ARM = (3.013, -1.659, -1.632, 0.15, 1.699, 0.485)
"""The right gripper at the left arm's wrist_1 link, at rest at ``ready``, 46 mm into it."""
SQRT_HALF = math.sqrt(0.5)
CAN_GRASP = Pose(position=(0.0, 0.0, 0.04), quat_wxyz=(SQRT_HALF, 0.0, SQRT_HALF, 0.0))
"""The can in the right hand: its axis along the grasp frame's x, across the fingers'
opening, its centre 40 mm out along the approach, clear of the gripper's base."""
GEODUDE_FINGERS = tuple(
    sorted(
        f"right_ur5e/gripper/{side}_{link}"
        for side in ("left", "right")
        for link in ("follower", "pad")
    )
)

ADA_ARM = "arm"
ADA_CLEARANCE_M = 0.0
"""ADA's requests keep no clearance, as the reference robots' planning proof's do."""
ADA_FORK = "articutool/fork_tip"
LEVEL_FORK = (0.5, 0.5, 0.5, 0.5)
"""The fork level: its tine (the fork tip's z) along the world's x, horizontal, across the
user's front. The path constraint keeps the tine within 0.05 rad of it, free to turn
about it."""
ADA_LEVEL_START = (-0.862, 3.8, 1.425, -2.939, -2.779, 2.757)
"""The fork level (``LEVEL_FORK``), its tip 4 cm above where ``above_plate`` holds it,
over the plate on the table. Searched for: a solution of the arm's inverse kinematics
for that pose, from ``above_plate``, rounded."""
ADA_LEVEL_GOAL = (0.094, 4.333, 4.793, -6.021, -1.311, -1.866)
"""The fork level, its tip where ``staging`` holds it, in front of the user's mouth.
Searched for: a solution of the arm's inverse kinematics for that pose, from
``staging``, rounded."""
ADA_ABOVE_PLATE = "above_plate"
ADA_WRAPPED_GOAL = (-2.579 + 1.0 + 2 * math.pi, 3.01, 1.77, -2.076, -1.791, 2.858)
"""ADA's declared ``above_plate`` with joint_1, which has no range, turned 1 rad and a
turn more. The straight line in raw joint values, 1 + 2 pi rad of joint_1, sweeps the
wrist camera through the user's head; the line to the same goal modulo a turn, 1 rad, is
free."""


@dataclass(frozen=True)
class Held:
    """An object held in a problem's snapshot: by ``end_effector`` at ``transform``,
    touching only ``allow``."""

    object: str
    end_effector: str
    transform: Pose
    allow: tuple[str, ...]


@dataclass(frozen=True)
class Spec:
    id: str
    category: str
    split: str
    summary: str
    package: str
    scene: str
    start: tuple[float, ...] | str
    """The group's start, every other joint at zero but the fingers (``FINGERS``) or as
    ``keyframe`` sets it, or a keyframe of the package's model that sets every joint."""
    goal: tuple[float, ...]
    expected: str = "feasible"
    path_constraint: str | None = None
    """``level``: ur5_like's tcp pointing down; ``fork_level``: ADA's fork level
    (``LEVEL_FORK``)."""
    keyframe: str | None = None
    """For a start given by value: the package model's keyframe that sets every other
    joint."""
    time_budget_s: float = TIME_BUDGET_S
    objects: tuple[tuple[str, tuple[float, float, float]], ...] = ()
    """Scene objects posed here; any other, unless held, is where its scene puts it."""
    held: Held | None = None
    manipulator: str = MANIPULATOR
    clearance_m: float = CLEARANCE_M
    line_blocked_by: str | None = None
    """A name the closest environment pair on the start-to-goal straight line must
    include, that pair in collision."""
    wrapped_line_free: bool = False
    """The straight line to the goal, each continuous joint's moved to the turn nearest
    the start, must be valid."""
    goal_inside: str | None = None
    """For an infeasible problem: a name the goal's closest environment pair must
    include, that pair in collision."""


PROBLEMS = (
    Spec(
        id="eval-free-space",
        category="free_space",
        split="evaluation",
        summary="Home turned away from the pillar to beside it: the conformance kit's START "
        "to GOAL, whose straight joint-space line is free.",
        package="ur5_like",
        scene="pillar",
        start=START,
        goal=GOAL,
    ),
    Spec(
        id="eval-allowed-contact",
        category="allowed_contact",
        split="evaluation",
        summary="From the kit's START to a state where the left finger is 11 mm into the "
        "forearm, a pair the package variant allows to touch; otherwise free.",
        package="ur5_like-allowed",
        scene="pillar",
        start=START,
        goal=CONTACT,
    ),
    Spec(
        id="dev-free-space",
        category="free_space",
        split="development",
        summary="Home turned 1.5 rad past the pillar: the straight line sweeps the hand "
        "through it, so a planner must search around it.",
        package="ur5_like",
        scene="pillar",
        start=AROUND_START,
        goal=AROUND_GOAL,
    ),
    Spec(
        id="dev-clutter",
        category="clutter",
        split="development",
        summary="From the kit's START, home turned 2 rad, past a post, the pillar, a shelf "
        "overhead, and a crate on the table.",
        package="ur5_like",
        scene="clutter",
        start=START,
        goal=home(1.0),
        objects=(("crate", (0.32, 0.15, 0.05)),),
    ),
    Spec(
        id="dev-constrained-cartesian",
        category="constrained_cartesian",
        split="development",
        summary="START to GOAL with the tcp pointing down within 0.05 rad throughout: a "
        "TSR path constraint, yaw free.",
        package="ur5_like",
        scene="pillar",
        start=START,
        goal=GOAL,
        path_constraint="level",
    ),
    Spec(
        id="dev-held-object",
        category="held_object",
        split="development",
        summary="Around the pillar holding a 5 cm block between the open fingers, which "
        "moves with the hand and may touch only the hand.",
        package="ur5_like",
        scene="held",
        start=AROUND_START,
        goal=AROUND_GOAL,
        held=Held(
            object="block",
            end_effector="hand",
            transform=Pose(position=(0.0, 0.0, 0.0), quat_wxyz=(1.0, 0.0, 0.0, 0.0)),
            allow=("gripper", "left_finger", "right_finger"),
        ),
    ),
    Spec(
        id="dev-allowed-contact",
        category="allowed_contact",
        split="development",
        summary="From home turned to -0.5 rad to the state where the left finger is in the "
        "forearm, a pair the package variant allows to touch.",
        package="ur5_like-allowed",
        scene="pillar",
        start=AROUND_START,
        goal=CONTACT,
    ),
    Spec(
        id="dev-continuous-joint",
        category="continuous_joint",
        split="development",
        summary="START to GOAL with wrist_3 continuous and its goal at -1 - 2 pi rad, outside "
        "[-pi, pi]: the kit's continuous-joint case.",
        package="ur5_like-continuous",
        scene="pillar",
        start=START,
        goal=CONTINUOUS_GOAL,
    ),
    Spec(
        id="dev-infeasible",
        category="infeasible",
        split="development",
        summary="A goal with the hand inside the pillar: no valid motion reaches it.",
        package="ur5_like",
        scene="pillar",
        start=START,
        goal=THROUGH_PILLAR,
        expected="infeasible",
        goal_inside="pillar",
    ),
    Spec(
        id="eval-geodude-clutter",
        category="clutter",
        split="evaluation",
        summary="Geodude's right arm, in the recycling scene at seed 0 (one can on the "
        "worktop, a bin either side), from ready to the planner comparison's goal: the "
        "straight line sweeps the right wrist and gripper through the left arm.",
        package="geodude",
        scene="geodude-recycling",
        start=READY,
        goal=GEODUDE_GOAL,
        manipulator=GEODUDE_ARM,
        clearance_m=GEODUDE_CLEARANCE_M,
        line_blocked_by="left_ur5e/",
    ),
    Spec(
        id="eval-geodude-held-object",
        category="held_object",
        split="evaluation",
        summary="Geodude's right arm holding the can level in its gripper, which only the "
        "fingers may touch, from ready to lowering it into the right bin, in the recycling "
        "scene: the straight line sweeps the can through the bin's front wall.",
        package="geodude",
        scene="geodude-recycling",
        start=READY,
        goal=GEODUDE_INTO_BIN,
        held=Held(
            object="can_0",
            end_effector="right_hand",
            transform=CAN_GRASP,
            allow=GEODUDE_FINGERS,
        ),
        manipulator=GEODUDE_ARM,
        clearance_m=GEODUDE_CLEARANCE_M,
        line_blocked_by="can_0/",
    ),
    Spec(
        id="eval-geodude-infeasible",
        category="infeasible",
        split="evaluation",
        summary="Geodude's right arm to a goal with its gripper inside the left arm, at "
        "rest at ready: no valid motion reaches it.",
        package="geodude",
        scene="geodude-recycling",
        start=READY,
        goal=GEODUDE_IN_LEFT_ARM,
        expected="infeasible",
        manipulator=GEODUDE_ARM,
        clearance_m=GEODUDE_CLEARANCE_M,
        goal_inside="left_ur5e/",
    ),
    Spec(
        id="eval-ada-constrained-cartesian",
        category="constrained_cartesian",
        split="evaluation",
        summary="ADA's arm, the fork level throughout (its tine within 0.05 rad of "
        "horizontal, across the user's front: a TSR path constraint, free to turn about the "
        "tine), from over the plate on the table to in front of the user's mouth, where "
        "staging holds the fork tip.",
        package="ada",
        scene="ada-cylinder",
        start=ADA_LEVEL_START,
        keyframe=ADA_ABOVE_PLATE,
        goal=ADA_LEVEL_GOAL,
        path_constraint="fork_level",
        manipulator=ADA_ARM,
        clearance_m=ADA_CLEARANCE_M,
        time_budget_s=30.0,
    ),
    Spec(
        id="eval-ada-continuous-joint",
        category="continuous_joint",
        split="evaluation",
        summary="ADA's arm from above_plate to above_plate with joint_1, which has no "
        "range, turned 1 + 2 pi rad: 1 rad away modulo a turn. The straight line in raw "
        "joint values sweeps the wrist camera through the user's head; the line modulo a "
        "turn is free.",
        package="ada",
        scene="ada-cylinder",
        start=ADA_ABOVE_PLATE,
        goal=ADA_WRAPPED_GOAL,
        manipulator=ADA_ARM,
        clearance_m=ADA_CLEARANCE_M,
        line_blocked_by="head",
        wrapped_line_free=True,
    ),
)


def write_package(name: str, out: Path) -> None:
    """``examples/packages/ur5_like``, verbatim, or a variant of it."""
    source = load_package(SOURCE_PACKAGE)
    out.mkdir(parents=True)
    for f in source.files:
        (out / f.path).write_bytes((SOURCE_PACKAGE / f.path).read_bytes())
    if name == "ur5_like-continuous":
        model = out / "arm.xml"
        old = f'<joint name="{CONTINUOUS_JOINT}" class="wrist"/>'
        text = model.read_text(encoding="utf-8")
        assert text.count(old) == 1, old
        model.write_text(text.replace(old, old[:-2] + ' limited="false"/>'), encoding="utf-8")
    elif name == "ur5_like-allowed":
        manifest = out / "ssrobot.toml"
        first, second = ALLOWED_PAIR
        manifest.write_text(
            manifest.read_text(encoding="utf-8")
            + f'\n[[semantics.collision_allowances]]\nframe_a = "{first}"\nframe_b = "{second}"\n'
            'reason = "planning corpus: the hand may touch the forearm"\n',
            encoding="utf-8",
        )
    else:
        assert name == "ur5_like", name


def _pose(
    package: RobotPackage,
    scene: Path,
    world: str,
    joints: dict[str, float],
    site: str,
    transform: Pose | None = None,
) -> Pose:
    """The pose of ``site``, composed with ``transform``, with ``joints`` set and every
    other joint where the model puts it."""
    materialized = materialize_world_from(package, world=world, scene=scene)
    model, data = materialized.model, materialized.data()
    for joint, value in joints.items():
        data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)]] = (
            value
        )
    mujoco.mj_kinematics(model, data)
    i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site)
    rotation = data.site_xmat[i].reshape(3, 3)
    position = data.site_xpos[i]
    if transform is not None:
        local = np.empty(9)
        mujoco.mju_quat2Mat(local, np.asarray(transform.quat_wxyz, dtype=float))
        position = position + rotation @ np.asarray(transform.position, dtype=float)
        rotation = rotation @ local.reshape(3, 3)
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(rotation).flatten())
    if quat[0] < 0:
        quat = -quat
    x, y, z = (float(v) for v in position)
    w, i_, j, k = (float(v) for v in quat)
    return Pose(position=(x, y, z), quat_wxyz=(w, i_, j, k))


def _tcp(package: RobotPackage, scene: Path, world: str, q: Sequence[float]) -> Pose:
    return _pose(package, scene, world, dict(zip(_JOINTS, q, strict=True)), "tcp")


def _keyframe(package: RobotPackage, name: str) -> dict[str, float]:
    """Every description joint's position in the package model's keyframe ``name``."""
    entry = next(m for m in package.manifest.models if m.name == package.manifest.canonical_model)
    model = mujoco.MjModel.from_xml_path(str(package.root / entry.path))
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, name)
    assert key >= 0, name
    return {
        j.name: float(
            model.key_qpos[key][
                model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j.name)]
            ]
        )
        for j in package.description.joints
    }


def _scene_pose(package: RobotPackage, scene: Path, world: str, name: str) -> Pose:
    """Where ``scene`` puts object ``name``: its free joint's compiled ``qpos0``."""
    model = materialize_world_from(package, world=world, scene=scene).model
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    at = int(model.jnt_qposadr[model.body_jntadr[body]])
    x, y, z, w, i, j, k = (float(v) for v in model.qpos0[at : at + 7])
    return Pose(position=(x, y, z), quat_wxyz=(w, i, j, k))


def _package_dir(name: str) -> str:
    return f"worlds/{name}" if name in WORLDS else f"packages/{name}"


def problem(spec: Spec, root: Path) -> None:
    package = load_package(root / _package_dir(spec.package))
    description = package.description
    scene = root / "scenes" / spec.scene / "scene.xml"
    runtime = MujocoRuntime(package, scene=scene)
    info = runtime.open(description)
    world = runtime.world()
    runtime.close()
    group = description.group(spec.manipulator).joints
    if isinstance(spec.start, str):
        values = _keyframe(package, spec.start)
        start = tuple(values[j] for j in group)
    elif spec.keyframe is not None:
        start = spec.start
        values = _keyframe(package, spec.keyframe)
        values.update(zip(group, start, strict=True))
    else:
        start = spec.start
        values = dict(zip(_JOINTS, start, strict=True))
        values.update(zip(("left_finger_joint", "right_finger_joint"), FINGERS, strict=True))
    identity = (1.0, 0.0, 0.0, 0.0)
    objects = [
        ObjectState(name=n, pose=Pose(position=p, quat_wxyz=identity)) for n, p in spec.objects
    ]
    attachments = []
    if spec.held is not None:
        held = spec.held
        frame_of = description.end_effector(held.end_effector).frame
        unmoved = held.transform == Pose(position=(0.0, 0.0, 0.0), quat_wxyz=identity)
        carried = _pose(
            package,
            scene,
            world,
            values if spec.package in WORLDS else dict(zip(_JOINTS, start, strict=True)),
            frame_of,
            None if unmoved else held.transform,
        )
        objects.append(ObjectState(name=held.object, pose=carried))
        attachments.append(
            Attachment(
                object=held.object,
                end_effector=held.end_effector,
                transform=held.transform,
                allow=held.allow,
            )
        )
    posed = {o.name for o in objects}
    objects += [
        ObjectState(name=n, pose=_scene_pose(package, scene, world, n))
        for n in info.objects
        if n not in posed
    ]
    assert sorted(o.name for o in objects) == list(info.objects), info.objects
    snapshot = SceneSnapshot(
        description=description.fingerprint(),
        runtime="mujoco",
        model=world,
        stamp=Timestamp(clock=info.clock, time_ns=0),
        revision=0,
        joints=tuple(j.name for j in description.joints),
        positions=tuple(float(values[j.name]) for j in description.joints),
        objects=tuple(sorted(objects, key=lambda o: o.name)),
        fixtures=info.fixtures,
    ).with_attachments(attachments)
    path_constraint: tuple[Tsr, ...] = ()
    frame = None
    if spec.path_constraint == "level":
        frame = "tcp"
        down = _tcp(package, scene, world, start).quat_wxyz
        path_constraint = (
            Tsr(
                origin=Pose(position=(0.0, 0.0, 0.0), quat_wxyz=down),
                offset=Pose(position=(0.0, 0.0, 0.0), quat_wxyz=identity),
                position_bounds=((-10.0, 10.0), (-10.0, 10.0), (-10.0, 10.0)),
                rotation_bounds=((-0.05, 0.05), (-0.05, 0.05), (-math.pi, math.pi)),
            ),
        )
    elif spec.path_constraint == "fork_level":
        frame = ADA_FORK
        path_constraint = (
            Tsr(
                origin=Pose(position=(0.0, 0.0, 0.0), quat_wxyz=LEVEL_FORK),
                offset=Pose(position=(0.0, 0.0, 0.0), quat_wxyz=identity),
                position_bounds=((-10.0, 10.0), (-10.0, 10.0), (-10.0, 10.0)),
                rotation_bounds=((-0.05, 0.05), (-0.05, 0.05), (-math.pi, math.pi)),
            ),
        )
    else:
        assert spec.path_constraint is None, spec.path_constraint
    request = build_request(
        description,
        snapshot,
        component=spec.manipulator,
        group=spec.manipulator,
        frame=frame,
        goal=ConfigurationGoal(configurations=(spec.goal,)),
        path_constraint=path_constraint,
        timeout_s=spec.time_budget_s,
        seed=0,
        clearance_m=spec.clearance_m,
    )
    _require_valid(spec, package, scene, snapshot, request)
    directory = root / "problems" / spec.id
    directory.mkdir(parents=True)
    (directory / "snapshot.json").write_text(dumps(snapshot) + "\n", encoding="utf-8")
    (directory / "request.json").write_text(dumps(request) + "\n", encoding="utf-8")
    data: dict[str, Any] = {
        "schema": "ssrobot_planning_corpus.Problem",
        "schema_version": 1,
        "id": spec.id,
        "category": spec.category,
        "split": spec.split,
        "summary": spec.summary,
        "manipulator": spec.manipulator,
        "world": {
            "package": _package_dir(spec.package),
            "scene": f"scenes/{spec.scene}/scene.xml",
            "identity": world,
        },
        "expected": spec.expected,
        "seeds": list(SEEDS),
        "time_budget_s": spec.time_budget_s,
        "validation": POLICY,
    }
    _write_json(directory / "problem.json", data)


def _require_valid(
    spec: Spec, package: RobotPackage, scene: Path, snapshot: SceneSnapshot, request: Any
) -> None:
    """The problem is what it declares, by the oracle: the start valid, the goal valid
    if feasible and in collision if not, and a declared blocked line blocked."""
    policy = Policy.read(POLICY)
    oracle = Oracle(package, scene, snapshot, request, policy)
    description = package.description

    def findings(*waypoints: Sequence[float]) -> Any:
        return oracle.judge(states(waypoints, policy.oracle_step_rad), waypoints[-1])

    start = findings(request.start)
    assert not {"collision", "limits"} & set(start.violations), (spec.id, start.report())
    # The oracle leaves out pairs rigid relative to each other: their distance is the
    # start's at every state, so one overlapping at the start would be a collision
    # through every motion that no finding names.
    overlapping = [
        (pair, distance)
        for distance, pair in oracle.rigid_separations(request.start)
        if distance < -policy.distance_tolerance
    ]
    assert not overlapping, (spec.id, "rigid pairs overlap at the start", overlapping)
    goal = findings(spec.goal)
    if spec.expected == "feasible":
        assert not goal.violations, (spec.id, goal.report())
    else:
        assert goal.violations == ["collision"], (spec.id, goal.report())
        assert spec.goal_inside in goal.environment_pair, (spec.id, goal.report())
        assert goal.environment_margin(request.clearance_m) < 0, (spec.id, goal.report())
    if spec.line_blocked_by is not None:
        line = findings(request.start, spec.goal)
        assert "collision" in line.violations, (spec.id, line.report())
        assert spec.line_blocked_by in line.environment_pair, (spec.id, line.report())
        assert line.environment_margin(request.clearance_m) < 0, (spec.id, line.report())
    if spec.wrapped_line_free:
        kinds = [description.joint(j).kind for j in request.joints]
        near = tuple(
            a + math.remainder(b - a, 2 * math.pi) if kind is JointKind.CONTINUOUS else b
            for a, b, kind in zip(request.start, spec.goal, kinds, strict=True)
        )
        wrapped = findings(request.start, near)
        assert near != spec.goal and not wrapped.violations, (spec.id, wrapped.report())


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


NOTICE_TEXT = """\
# Third-party content in the planning corpus

The corpus is released under the MIT license, as ssrobot is. Its captured worlds are
derived from the sources below and were frozen by the scripts in `benchmarks/planning/capture/` in
the ssrobot repository, which record each source's commit and each copied file's sha256
in the world's `provenance.json`. Only collision geometry was kept. The `ur5_like`
packages are ssrobot's own example package, under ssrobot's MIT license.
`benchmarks/planning/tools/freeze.py` writes this notice from the worlds' `provenance.json`.

## Geodude

- `worlds/geodude/`: Geodude's package, its MJCF and the meshes its collision geoms
  use, from [{ga}@{ga_c}](https://github.com/{ga}/tree/{ga_c}). MIT,
  `geodude_assets-LICENSE.txt`.
- The 2F-140 grippers in `worlds/geodude/models/geodude/geodude.xml`, and every `.stl`
  mesh there: the Robotiq 2F-140 MJCF of that repository (`models/robotiq_2f140`),
  derived from ROS-Industrial's description. BSD-2-Clause, `robotiq_2f140-LICENSE.txt`.
- The UR5e arms in `worlds/geodude/models/geodude/geodude.xml`: the UR5e MJCF of that
  repository (`models/universal_robots_ur5e`), derived from ROS-Industrial's
  description. No UR5e mesh is included. BSD-3-Clause,
  `universal_robots_ur5e-LICENSE.txt`.
- `scenes/geodude-recycling/scene.xml`: the can and the recycling bins of
  [{pa}@{pa_c}](https://github.com/{pa}/tree/{pa_c}), as
  [{gd}@{gd_c}](https://github.com/{gd}/tree/{gd_c}) stages them. MIT,
  `prl_assets-LICENSE.txt`.

## ADA

- `worlds/ada/`: ADA's package and its MJCF, from
  [{aa}@{aa_c}](https://github.com/{aa}/tree/{aa_c}). MIT, `ada_assets-LICENSE.txt`.
- `scenes/ada-cylinder/scene.xml`: ssrobot's reference ADA scene (`{scene}`), under
  ssrobot's MIT license. Its table's collision shape is prl_assets' `ada_table` (MIT,
  `prl_assets-LICENSE.txt`) and its user's head is ada_assets' seated user (MIT,
  `ada_assets-LICENSE.txt`), as that file records. None of its meshes is included.
- Every mesh in `worlds/ada/models/assets/`, as ada_assets' `models/assets/PROVENANCE.md`
  records it, below. The license texts named are in this directory. Rows cleared by the
  maintainer have no published redistribution terms on record: ADA's maintainer reviewed
  them and approved redistributing them on 2026-10-10, which covers this distribution on
  PyPI.

| Mesh | Immediate source | Changes | Original origin | License |
| --- | --- | --- | --- | --- |
{rows}
"""


def notice(root: Path) -> str:
    """``licenses/NOTICE.md``, from the captured worlds' provenance under ``root``."""
    geodude, ada = (
        json.loads((root / f"worlds/{w}/provenance.json").read_text(encoding="utf-8"))
        for w in ("geodude", "ada")
    )
    staged = geodude["scene"]["staged_by"]
    rows = "\n".join(
        f"| `{Path(mesh).name}` | {row['immediate_source']} | {row['changes']} | "
        f"{row['original_origin']} | {row['license'].replace('`licenses/', '`')} |"
        for mesh, row in sorted(ada["robot"]["mesh_provenance"].items())
    )
    return NOTICE_TEXT.format(
        ga=geodude["robot"]["repository"],
        ga_c=geodude["robot"]["commit"],
        pa=geodude["scene"]["assets"]["repository"],
        pa_c=geodude["scene"]["assets"]["commit"],
        gd=staged["repository"],
        gd_c=staged["commit"],
        aa=ada["robot"]["repository"],
        aa_c=ada["robot"]["commit"],
        scene=ada["scene"]["source"]["path"],
        rows=rows,
    )


def freeze(root: Path) -> None:
    root.mkdir(parents=True)
    for captured in CAPTURED:
        shutil.copytree(
            CORPUS / captured, root / captured, ignore=shutil.ignore_patterns("NOTICE.md")
        )
    (root / NOTICE).write_text(notice(root), encoding="utf-8")
    for name in sorted({p.package for p in PROBLEMS} - set(WORLDS)):
        write_package(name, root / "packages" / name)
    for name in sorted({p.scene for p in PROBLEMS}):
        (root / "scenes" / name).mkdir(parents=True)
        shutil.copyfile(SCENES[name], root / "scenes" / name / "scene.xml")
    for spec in PROBLEMS:
        problem(spec, root)
    files = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
    _write_json(
        root / "corpus.json",
        {
            "schema": "ssrobot_planning_corpus.Corpus",
            "schema_version": 1,
            "version": VERSION,
            "problems": sorted(p.id for p in PROBLEMS),
            "files": [
                {"path": f, "sha256": hashlib.sha256((root / f).read_bytes()).hexdigest()}
                for f in files
            ],
        },
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="a new directory to write the corpus into")
    action.add_argument("--check", action="store_true", help="compare with the committed corpus")
    args = parser.parse_args(argv)
    if args.out is not None:
        freeze(args.out)
        print(f"wrote {args.out}")
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        fresh = Path(tmp) / "data"
        freeze(fresh)
        mine = sorted(p.relative_to(fresh).as_posix() for p in fresh.rglob("*") if p.is_file())
        theirs = sorted(p.relative_to(CORPUS).as_posix() for p in CORPUS.rglob("*") if p.is_file())
        _, mismatch, errors = filecmp.cmpfiles(fresh, CORPUS, mine, shallow=False)
        if mine != theirs or mismatch or errors:
            print(f"the committed corpus differs: {sorted(set(mine) ^ set(theirs)) + mismatch}")
            return 1
    print("the committed corpus is what the sources freeze to")
    return 0


if __name__ == "__main__":
    sys.exit(main())

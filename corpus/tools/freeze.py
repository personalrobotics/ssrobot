"""Freeze the planning corpus: write ``ssrobot_planning_corpus/data`` from its sources.

The corpus is authored here and committed frozen; the package only ever reads the
frozen copy. Every package file is copied verbatim from ``examples/packages/ur5_like``
(two problems use a variant, changed as the planner conformance kit changes it), every
scene from ``tools/scenes`` or the planner comparison, and each snapshot and request is
built from those files and the declarations below. Run from the repository root, with
ssrobot[mujoco] installed::

    python corpus/tools/freeze.py --out DIR      # write a corpus into the new DIR
    python corpus/tools/freeze.py --check        # rebuild it and compare with the committed one

The committed corpus was frozen on Linux x86-64, and ``--check`` reproduces its bytes
there. Elsewhere two files may differ in their last bits: the held block's pose and the
path constraint's orientation are MuJoCo's forward kinematics, whose round-off differs
on macOS arm64 (components of order 1e-17, and one ulp).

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

from ssrobot import (
    Attachment,
    ConfigurationGoal,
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

REPO = Path(__file__).resolve().parents[2]
CORPUS = REPO / "corpus" / "ssrobot_planning_corpus" / "data"
VERSION = "0.1.0"
SCENES = {
    "pillar": REPO / "examples" / "planner_comparison" / "planner_comparison" / "pillar.xml",
    "clutter": Path(__file__).resolve().parent / "scenes" / "clutter.xml",
    "held": Path(__file__).resolve().parent / "scenes" / "held.xml",
}
SOURCE_PACKAGE = REPO / "examples" / "packages" / "ur5_like"

MANIPULATOR = "arm"
SEEDS = (0, 1, 2, 3, 4)
TIME_BUDGET_S = 10.0
CLEARANCE_M = 0.005
"""The clearance every request keeps, as the planner comparison's: the ur5_like base is
7.2 mm from the shoulder housing at every configuration, and MuJoCo does not
parent-filter that pair."""
FINGERS = (0.04, 0.04)
"""The fingers, open, in every snapshot."""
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


@dataclass(frozen=True)
class Spec:
    id: str
    category: str
    split: str
    summary: str
    package: str
    scene: str
    start: tuple[float, ...]
    goal: tuple[float, ...]
    expected: str = "feasible"
    path_constraint: str | None = None
    objects: tuple[tuple[str, tuple[float, float, float]], ...] = ()
    held: str | None = None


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
        held="block",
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


def _tcp(package: RobotPackage, scene: Path, world: str, q: Sequence[float]) -> Pose:
    materialized = materialize_world_from(package, world=world, scene=scene)
    model, data = materialized.model, materialized.data()
    for joint, value in zip(_JOINTS, q, strict=True):
        data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)]] = (
            value
        )
    mujoco.mj_kinematics(model, data)
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, data.site_xmat[site])
    if quat[0] < 0:
        quat = -quat
    x, y, z = (float(v) for v in data.site_xpos[site])
    w, i, j, k = (float(v) for v in quat)
    return Pose(position=(x, y, z), quat_wxyz=(w, i, j, k))


def problem(spec: Spec, root: Path) -> None:
    package = load_package(root / "packages" / spec.package)
    description = package.description
    scene = root / "scenes" / spec.scene / "scene.xml"
    runtime = MujocoRuntime(package, scene=scene)
    info = runtime.open(description)
    world = runtime.world()
    runtime.close()
    values = dict(zip(_JOINTS, spec.start, strict=True))
    values.update(zip(("left_finger_joint", "right_finger_joint"), FINGERS, strict=True))
    identity = (1.0, 0.0, 0.0, 0.0)
    objects = [
        ObjectState(name=n, pose=Pose(position=p, quat_wxyz=identity)) for n, p in spec.objects
    ]
    attachments = []
    if spec.held is not None:
        objects.append(ObjectState(name=spec.held, pose=_tcp(package, scene, world, spec.start)))
        attachments.append(
            Attachment(
                object=spec.held,
                end_effector="hand",
                transform=Pose(position=(0.0, 0.0, 0.0), quat_wxyz=identity),
                allow=("gripper", "left_finger", "right_finger"),
            )
        )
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
        attachments=tuple(attachments),
    )
    path_constraint: tuple[Tsr, ...] = ()
    frame = None
    if spec.path_constraint == "level":
        frame = "tcp"
        down = _tcp(package, scene, world, spec.start).quat_wxyz
        path_constraint = (
            Tsr(
                origin=Pose(position=(0.0, 0.0, 0.0), quat_wxyz=down),
                offset=Pose(position=(0.0, 0.0, 0.0), quat_wxyz=identity),
                position_bounds=((-10.0, 10.0), (-10.0, 10.0), (-10.0, 10.0)),
                rotation_bounds=((-0.05, 0.05), (-0.05, 0.05), (-math.pi, math.pi)),
            ),
        )
    request = build_request(
        description,
        snapshot,
        component=MANIPULATOR,
        group=MANIPULATOR,
        frame=frame,
        goal=ConfigurationGoal(configurations=(spec.goal,)),
        path_constraint=path_constraint,
        timeout_s=TIME_BUDGET_S,
        seed=0,
        clearance_m=CLEARANCE_M,
    )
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
        "manipulator": MANIPULATOR,
        "world": {
            "package": f"packages/{spec.package}",
            "scene": f"scenes/{spec.scene}/scene.xml",
            "identity": world,
        },
        "expected": spec.expected,
        "seeds": list(SEEDS),
        "time_budget_s": TIME_BUDGET_S,
        "validation": POLICY,
    }
    _write_json(directory / "problem.json", data)


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def freeze(root: Path) -> None:
    root.mkdir(parents=True)
    for name in sorted({p.package for p in PROBLEMS}):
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

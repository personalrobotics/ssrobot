"""The oracle against the planner conformance kit's reference world, on ur5_like.

The kit states ur5_like's kinematics in closed form (UR5's DH parameters) and its
collision geometry as spheres; the oracle reads both from the MuJoCo model. They must
agree exactly on kinematics: every link frame within ``FRAME_TOLERANCE_M``. They
legitimately differ on geometry: the kit's spheres approximate the MJCF's cylinders,
capsules and boxes, and its table is a 2 m slab rather than the scene's 0.5 m by 0.8 m
board. So for distances they must agree on the verdict that matters, whether the hand
is in the pillar, within the clearance of it, or clear of it, at each of the kit's
reference states, and, where either is within ``NEAR_M`` of the pillar, differ by at most
``PILLAR_TOLERANCE_M``. Farther away the nearest parts differ: a sphere chain leaves the
ends of a capsule uncovered.
"""

from __future__ import annotations

import math

import numpy as np

from ssrobot.planner_conformance.world import BOXES, frames, separations
from ssrobot_planning_corpus._corpus import read_corpus
from ssrobot_planning_corpus.oracle import oracle_for

FRAME_TOLERANCE_M = 1e-9
PILLAR_TOLERANCE_M = 0.015
"""The most a pillar distance may differ between the kit's spheres and the MJCF's
geometry near it; the spheres' worst overhang or shortfall on the hand and wrist."""
NEAR_M = 0.05
FRAMES = (
    "shoulder_link",
    "upper_arm_link",
    "forearm_link",
    "wrist_1_link",
    "wrist_2_link",
    "wrist_3_link",
    "flange",
    "tcp",
)
_HOME = (0.0, -math.pi / 2, math.pi / 2, -math.pi / 2, -math.pi / 2, 0.0)


def _home(pan: float, **joints: float) -> tuple[float, ...]:
    names = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")
    q = [pan, *_HOME[1:]]
    for name, value in joints.items():
        q[names.index(name)] = value
    return tuple(q)


STATES = {
    "START": _home(-1.0),
    "GOAL": _home(0.15, shoulder_lift=-1.4, elbow=1.2, wrist_1=-1.4, wrist_3=6.2),
    "NEAR_PILLAR": _home(0.2),
    "THROUGH_PILLAR": _home(0.5),
    "AROUND_START": _home(-0.5),
    "AROUND_GOAL": _home(1.0),
}
"""The kit's reference states (ssrobot.planner_conformance), by value."""


def _band(distance: float, clearance: float) -> str:
    return "in" if distance < 0 else "within_clearance" if distance < clearance else "clear"


def crosscheck() -> int:
    corpus = read_corpus()
    problem = corpus.problem("eval-free-space")
    oracle = oracle_for(problem)
    clearance = problem.request.clearance_m
    fingers = tuple(
        problem.snapshot.position(j) for j in ("left_finger_joint", "right_finger_joint")
    )
    assert any(b.name == "pillar" for b in BOXES)
    failed = 0
    for label, q in STATES.items():
        analytic = frames(q, fingers)
        worst = 0.0
        for name in FRAMES:
            mine = oracle.frame_pose(q, name)
            theirs = np.array(analytic[name])
            worst = max(worst, float(np.max(np.abs(mine[:3, 3] - theirs[:3, 3]))))
            # The rotations agree up to the frames' own conventions: compare positions of
            # each frame's axes, 0.1 m out, so a turned frame cannot pass.
            for axis in range(3):
                tip = mine[:3, 3] + 0.1 * mine[:3, axis]
                expected = theirs[:3, 3] + 0.1 * theirs[:3, axis]
                worst = max(worst, float(np.max(np.abs(tip - expected))))
        kit = min(
            s.distance
            for s in separations(q, fingers)
            if s.second == "pillar" or s.first == "pillar"
        )
        mjcf = min(
            (d for d, pair, _ in oracle.separations(q) if "pillar" in pair.split("/")),
            default=math.inf,
        )
        agree = (
            worst <= FRAME_TOLERANCE_M
            and _band(kit, clearance) == _band(mjcf, clearance)
            and (min(kit, mjcf) > NEAR_M or abs(kit - mjcf) <= PILLAR_TOLERANCE_M)
        )
        failed += not agree
        print(
            f"{'agrees' if agree else 'DIFFERS':>8}  {label:15} frames within {worst:.2g} m; "
            f"pillar {kit * 1000:7.2f} mm (kit spheres) vs {mjcf * 1000:7.2f} mm (MJCF), "
            f"{_band(kit, clearance)}"
        )
    return 1 if failed else 0

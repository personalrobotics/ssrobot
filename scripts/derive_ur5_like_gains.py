"""Derive the UR5-like example arm's servo gains in its actuators.xml.

Usage: python scripts/derive_ur5_like_gains.py [ARM_XML]

Each arm joint gets the same closed loop, a critically damped 5 Hz servo:
kp = J w^2 and kv = 2 zeta J w, where J is the largest diagonal of the joint-space
inertia (armature included, gripper and fingers mounted) over 2000 seeded
configurations. Prints J, kp, and kv; actuators.xml records the values, rounded.
"""

from __future__ import annotations

import sys

import mujoco
import numpy as np

W = 2 * np.pi * 5.0  # closed-loop bandwidth, rad/s
ZETA = 1.0  # critical damping


def main(path: str = "examples/packages/ur5_like/arm.xml") -> None:
    model = mujoco.MjModel.from_xml_path(path)
    data = mujoco.MjData(model)
    rng = np.random.default_rng(0)
    inertia = np.zeros(6)
    for _ in range(2000):
        data.qpos[:6] = rng.uniform(-np.pi, np.pi, 6)
        mujoco.mj_forward(model, data)
        full = np.zeros((model.nv, model.nv))
        mujoco.mj_fullM(model, data, full)
        inertia = np.maximum(inertia, np.diag(full)[:6])
    print("J_max", np.round(inertia, 4))
    print("kp", np.round(inertia * W**2, 1))
    print("kv", np.round(2 * ZETA * inertia * W, 2))


if __name__ == "__main__":
    main(*sys.argv[1:])

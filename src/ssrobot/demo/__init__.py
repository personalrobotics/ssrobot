"""A first planned motion, with its trace and run bundle, from the installed package alone.

``python -m ssrobot.demo`` loads the example arm and its pedestal scene, which the wheel
carries, opens a ``MujocoRuntime``, captures a snapshot, plans one motion with the
sscbirrt adapter, executes it through the context's preparation and validation, with a
snapshot every ``SNAPSHOT_EVERY`` ticks so that a replay shows the motion, and writes the
trace, a run bundle, and ``report.json`` to a new directory. It uses only the
public APIs an application uses, with every choice explicit in the report.

This module composes the ``mujoco`` and ``planning`` integrations, which is why it is
neither core nor either integration: it needs ``ssrobot[mujoco,planning]`` and says so
when either is missing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import sys
from collections.abc import Sequence
from importlib import resources, util
from pathlib import Path
from typing import Any

import ssrobot

__all__ = ["EXAMPLES", "GOAL", "SNAPSHOT_EVERY", "demo", "example_files", "main"]

GOAL = (-0.6, -0.4, 0.0)
"""The arm's goal configuration: shoulder, elbow, and wrist, in radians."""

VELOCITY_SCALING = 0.5
MAX_TICKS = 5_000
SNAPSHOT_EVERY = 25
"""Ticks between the snapshots recorded while the arm moves: 50 ms of simulated time."""
EXTRAS = "ssrobot[mujoco,planning]"
# The first ssmjviser with a playback command (mj_viser.playback).
VIEWER = 'pip install "ssmjviser>=1.3"'
DOCS = "https://github.com/personalrobotics/ssrobot/blob/main/docs"
BACKENDS = ("mujoco", "sscbirrt", "ssik", "tsr")
"""The top-level modules those extras install (sstsr installs ``tsr``)."""


EXAMPLES = {
    # robot: (installed directory, package under examples/packages, scene file)
    "mujoco_arm": ("robot", "mujoco_arm", "pedestal.xml"),
    "ur5_like": ("ur5_like", "ur5_like", "table.xml"),
}
"""The example robots the wheel carries. ``mujoco_arm`` is a three-joint arm on a
pedestal, the demo's. ``ur5_like`` is a six-joint arm with UR5's kinematics and a
parallel gripper, by a table with a box on it: enough joints for straight approaches
and lifts at a fixed orientation, as grasping skills need."""


def example_files(robot: str = "mujoco_arm") -> tuple[Path, Path]:
    """An example robot's package directory and its scene, for ``ssrobot.load_package``
    and ``MujocoRuntime(..., scene=)``: in the installed wheel, under this module; in a
    source checkout, under ``examples``. ``robot`` is a key of ``EXAMPLES``."""
    if robot not in EXAMPLES:
        raise ValueError(f"no example robot {robot!r}; one of {sorted(EXAMPLES)}")
    installed_dir, package, scene = EXAMPLES[robot]
    installed = Path(str(resources.files(__name__)))
    if (installed / installed_dir / "ssrobot.toml").is_file():
        return installed / installed_dir, installed / "scene" / scene
    examples = Path(__file__).resolve().parents[3] / "examples"
    return examples / "packages" / package, examples / "scenes" / scene


def _fresh(base: Path) -> Path:
    """``base``, or the first of ``base-2``, ``base-3``, ... that does not exist."""
    n = 1
    path = base
    while path.exists():
        n += 1
        path = base.with_name(f"{base.name}-{n}")
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def demo(out: Path, *, seed: int = 0) -> dict[str, Any]:
    """Run the demonstration into the new directory ``out`` and return its report, which
    is also written to ``out/report.json``. Equal seeds give equal reports."""
    from ssrobot.mujoco import MujocoRuntime
    from ssrobot.planning import CBiRRT

    package_dir, scene = example_files()
    out.mkdir(parents=True)
    trace_path = out / "trace.jsonl"
    package = ssrobot.load_package(package_dir)
    planner = CBiRRT(package.description)
    runtime = MujocoRuntime(package, scene=scene)
    with (
        ssrobot.JsonlTrace(trace_path) as trace,
        ssrobot.RobotContext(package.description, runtime, sinks=[trace]) as ctx,
    ):
        info = ctx.info
        arm = ctx.manipulator()
        snapshot = ctx.snapshot()
        plan = arm.plan_to_configuration(
            GOAL,
            snapshot=snapshot,
            planner=planner,
            velocity_scaling=VELOCITY_SCALING,
            seed=seed,
        )
        if plan.trajectory is None:
            raise ssrobot.SsrobotError("plan_failed", f"the plan {plan.status.value}")
        execution = ctx.execute(plan, planner=planner)
        ticks = 0
        while not execution.done and ticks < MAX_TICKS:
            ctx.step()
            ticks += 1
            if ticks % SNAPSHOT_EVERY == 0:
                ctx.snapshot()
        status = execution.status
    bundle_path = out / "bundle"
    ssrobot.write_bundle(
        bundle_path,
        trace=trace_path,
        package=package,
        model="mjcf",
        scene=scene,
        scene_root=scene.parent,
    )
    bundle = ssrobot.open_bundle(bundle_path)
    report: dict[str, Any] = {
        "outcome": status.state.value,
        "robot": {"name": package.description.name, "description": snapshot.description},
        "runtime": {"name": info.runtime, "version": info.runtime_version, "world": snapshot.model},
        "planner": {
            "name": "CBiRRT",
            "backend": plan.backend,
            "seed": seed,
            "velocity_scaling": VELOCITY_SCALING,
            "goal": list(GOAL),
        },
        "snapshot": snapshot.fingerprint(),
        "plan": plan.fingerprint(),
        "duration_s": round(plan.trajectory.duration, 6),
        "trace": {"records": len(bundle.records), "sha256": _sha256(trace_path)},
        "bundle": {"manifest_sha256": _sha256(bundle_path / "bundle.json")},
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ssrobot.demo", description=__doc__.split("\n\n")[0]
    )
    parser.add_argument(
        "--out", type=Path, help="a new directory for the evidence (default: ./ssrobot-demo)"
    )
    parser.add_argument("--seed", type=int, default=0, help="the planner's seed (default: 0)")
    args = parser.parse_args(argv)
    # Whether the extras are installed is asked of each backend without importing it,
    # so a failure while importing an installed integration is a defect and propagates.
    missing = [name for name in BACKENDS if util.find_spec(name) is None]
    if missing:
        print(
            f"the demo needs ssrobot's mujoco and planning extras, {EXTRAS}: "
            f"{', '.join(missing)} not installed",
            file=sys.stderr,
        )
        return 2
    out = args.out or _fresh(Path.cwd() / "ssrobot-demo")
    try:
        report = demo(out, seed=args.seed)
    except ssrobot.SsrobotError as e:
        print(f"error {e.code}: {e.message}", file=sys.stderr)
        return 1
    except FileExistsError:
        print(f"error: {out} already exists; name a new directory", file=sys.stderr)
        return 2
    print(f"{report['outcome']}: the arm planned and moved in {report['duration_s']:.2f} s")
    print(f"  trace   {out / 'trace.jsonl'} ({report['trace']['records']} records)")
    print(f"  bundle  {out / 'bundle'}")
    print(f"  report  {out / 'report.json'}")
    code = f"import ssrobot; print(len(ssrobot.open_bundle({str(out / 'bundle')!r}).records))"
    print(f"verify and read it: {shlex.join([sys.executable, '-c', code])}")
    convert = [sys.executable, "-m", "mj_viser.integrations.ssrobot.replay"]
    convert += [str(out / "bundle"), str(out / "replay")]
    play = [sys.executable, "-m", "mj_viser.playback", str(out / "replay" / "recording.viser")]
    print(f"watch it in a browser ({VIEWER}), in two steps:")
    print(f"  1. convert the bundle to a recording: {shlex.join(convert)}")
    print(f"  2. play the recording, then open the URL it prints: {shlex.join(play)}")
    print(f"  more: {DOCS}/traces.md#three-meanings-of-replay")
    return 0 if report["outcome"] == "succeeded" else 1

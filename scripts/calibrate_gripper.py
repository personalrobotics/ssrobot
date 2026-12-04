"""Measure each gripper's settled joint positions when fully open and fully closed (#243).

``ctx.grip`` checks a ``GripperCommand`` against the scene, as ``ctx.execute`` checks an
arm's plan, by evaluating the planning scene with the gripper's joints where the command
leaves them, so a package declares those positions per gripper:
``open_positions`` and ``closed_positions`` in ``[[semantics.grippers]]``. This script
measures them for a reference robot from its MuJoCo runtime, with the routine in
``ssrobot.mujoco._calibration`` that ``python -m ssrobot.mujoco.calibrate`` and
check_reference_robots.py also use.

The procedure. For each declared gripper, in a fresh ``MujocoRuntime`` started at the
profile's keyframe (``python -m ssrobot.mujoco.calibrate`` also takes ``--keyframe``, and
``--configuration`` to move first to a named configuration by a slow joint-space move):

1. the robot holds for ``HOLD_S``, so the arm is still before the fingers move;
2. ``GripperCommand(opening=0.0)`` closes the gripper;
3. ``GripperCommand(opening=1.0)`` opens it from closed, and its joints are read once
   settled: ``open_positions``;
4. ``GripperCommand(opening=0.0)`` closes it from open, and its joints are read once
   settled: ``closed_positions``.

Each reading comes from the opposite end, as a command leaves the fingers. A command
ending by its completion detector is not enough: after each, the runtime steps until,
for every gripper joint, the range over the last ``SETTLE_DWELL_S`` is at most
``TOLERANCE``, the 1e-6 a re-measurement is held to, and the change in its mean from the
window before, extrapolated over ``SETTLE_HORIZON_S``, is too: solver jitter passes,
drift faster than 1e-7/s does not. A gripper not settled within ``SETTLE_TIMEOUT_S``
fails rather than being read early.
Readings are in the gripper's joint order. MuJoCo's soft joint limits let joints settle
slightly past a bound; a reading at most ``LIMIT_SLACK`` past is declared at the bound,
and the evidence records the raw reading and each joint so clamped.

Each command must succeed and end ``reached_target``: with nothing between the fingers,
no motion stops short. A command that does not is recorded at once, without settling,
and the gripper's remaining commands are not run. As ground truth from a render handle's
copy of the simulation, never read by the runtime, on every tick of every command and of
its settling no contact may join a body the gripper's joints move to a body outside the
gripper; fingers touching each other count as closed, not as obstructed. The first
contact is recorded and fails. Choose a start where nothing is near the fingers and
gravity does not act along their axes. The measured positions must then be declarable:
the description, with them declared, must validate. A result that fails any of these is
written, marked failed with each failure naming its gripper, and the script exits
non-zero without printing a declaration.

    uv run python scripts/calibrate_gripper.py --out artifacts/calibrate-gripper \\
        --robot geodude [--commit <sha>]

It measures a reference robot of references/robots.toml at its pinned commit (or
``--commit``), downloaded as check_reference_robots.py does, from the pin's own start,
the one that script re-measures from. Any other package is measured from an installed
ssrobot with ``python -m ssrobot.mujoco.calibrate``, which writes the same evidence; this
script adds the reference pin and ssrobot's commit, and whether its tracked tree was
clean, to the provenance. It writes ``<out>/<robot>.json`` atomically and refuses to
overwrite one that exists, and prints the TOML lines to paste into each
``[[semantics.grippers]]`` entry. The values are deterministic on one machine and build.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

from check_reference_robots import fetch

from ssrobot import SsrobotError, load_package
from ssrobot.mujoco._calibration import CalibrationError, measure
from ssrobot.mujoco.calibrate import environment, evidence, report

ROOT = Path(__file__).resolve().parents[1]
PINS = ROOT / "references" / "robots.toml"


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--robot", required=True, help="a reference robot of references/robots.toml"
    )
    parser.add_argument(
        "--commit", metavar="SHA", help="measure this commit of its repository instead of its pin"
    )
    args = parser.parse_args()
    pins = {r["name"]: r for r in tomllib.loads(PINS.read_text())["robots"]}
    if args.robot not in pins:
        parser.error(f"unknown reference robot {args.robot!r}: {sorted(pins)}")
    pin = pins[args.robot]
    commit = args.commit or pin["commit"]
    provenance = {
        "ssrobot_commit": _git("rev-parse", "HEAD"),
        "ssrobot_clean": _git("status", "--porcelain", "--untracked-files=no") == "",
        "script": Path(__file__).resolve().relative_to(ROOT).as_posix(),
        **environment(),
    }
    with tempfile.TemporaryDirectory(prefix="calibrate-gripper-") as scratch:
        source, archive_sha = fetch(pin["repository"], commit, Path(scratch) / "source")
        package = load_package(source / pin["package_root"])
        provenance["package"] = {
            "robot": args.robot,
            "repository": pin["repository"],
            "commit": commit,
            "pinned": commit == pin["commit"],
            "archive_sha256": archive_sha,
            "package_root": pin["package_root"],
            "fingerprint": package.description.fingerprint(),
        }
        try:
            measured = measure(package, keyframe=pin.get("keyframe"))
        except (CalibrationError, SsrobotError) as e:
            raise SystemExit(f"calibration failed: {e}") from None
    return report(args.out, evidence(package, measured, provenance), measured)


if __name__ == "__main__":
    sys.exit(main())

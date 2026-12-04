"""Measure a package's gripper positions from an installed ssrobot (#243, #287).

    python -m ssrobot.mujoco.calibrate PACKAGE [--keyframe NAME] [--configuration NAME]
        [--out DIR]

PACKAGE is a package directory or the name of an installed package, as for ``ssrobot
inspect``; it needs a MuJoCo profile. For each declared gripper, in a fresh
``MujocoRuntime`` from the profile's keyframe (or ``--keyframe``), optionally moved first
to a named configuration, it closes the gripper, opens it and reads its settled
``open_positions``, then closes it and reads its settled ``closed_positions``, touching
nothing outside the hand (``ssrobot.mujoco._calibration``; the procedure is in
packages.md, *Gripper positions*). It writes the evidence to ``<out>/<robot>.json``
atomically, refusing one that exists, and prints the lines to declare in each
``[[semantics.grippers]]`` entry. It exits 1 when any gripper fails the procedure,
printing why and no declaration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import tempfile
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

import mujoco

from ssrobot.doctor import load_any
from ssrobot.errors import SsrobotError
from ssrobot.mujoco._calibration import (
    COMMAND_DEADLINE_TICKS,
    HOLD_S,
    LIMIT_SLACK,
    READINGS,
    SETTLE_DWELL_S,
    SETTLE_HORIZON_S,
    SETTLE_TIMEOUT_S,
    TOLERANCE,
    CalibrationError,
    declaration,
    measure,
    result_sha256,
)
from ssrobot.package import RobotPackage

__all__ = ["evidence", "main", "write_new"]


def write_new(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` atomically: a temporary file beside it, then a rename,
    refusing a path that exists."""
    if path.exists():
        raise FileExistsError(path)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        if path.exists():
            raise FileExistsError(path)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def evidence(
    package: RobotPackage, measured: dict[str, Any], provenance: dict[str, Any]
) -> dict[str, Any]:
    """The calibration record: what was measured, how, and from what."""
    return {
        "robot": package.description.name,
        "provenance": provenance,
        "procedure": {
            "readings": [{"reading": r, "opening": o} for r, o in READINGS],
            "hold_s": HOLD_S,
            "read": (
                "every gripper joint from a snapshot, once settled after the open (from "
                "closed) and after the second close (from open)"
            ),
            "settled": (
                "every gripper joint's range over the last dwell at most the tolerance, "
                "and the change in its mean from the dwell before, extrapolated over the "
                "horizon, too"
            ),
            "settle_dwell_s": SETTLE_DWELL_S,
            "settle_horizon_s": SETTLE_HORIZON_S,
            "settle_timeout_s": SETTLE_TIMEOUT_S,
            "limit_slack": LIMIT_SLACK,
            "command_deadline_ticks": COMMAND_DEADLINE_TICKS,
            "contacts": "outside the gripper, checked every tick of each command and settle",
            "tolerance": TOLERANCE,
        },
        **measured,
        "result_sha256": result_sha256(measured["grippers"]),
    }


def environment() -> dict[str, Any]:
    """The interpreter, platform, and MuJoCo a calibration ran with."""
    return {
        "command": [Path(sys.executable).name, *sys.argv],
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "mujoco": mujoco.__version__,
    }


def report(out: Path, record: dict[str, Any], measured: dict[str, Any]) -> int:
    """Write ``record`` to ``out/<robot>.json``, print the declaration or the failures,
    and return the exit status."""
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(record, indent=2) + "\n"
    path = out / f"{record['robot']}.json"
    try:
        write_new(path, text)
    except FileExistsError:
        print(f"error: {path} exists; write to another --out", file=sys.stderr)
        return 2
    print(f"wrote {path} (sha256 {hashlib.sha256(text.encode()).hexdigest()})")
    if not measured["ok"]:
        for f in measured["failures"]:
            print(f"FAILED  {f['gripper']} {f['reading'] or ''}: {f['reason']}: {f['detail']}")
        return 1
    if not measured["grippers"]:
        print(f"{record['robot']} declares no grippers")
        return 0
    print(f"positions sha256 {record['result_sha256']}; declare in [[semantics.grippers]]:")
    print(declaration(measured["grippers"]))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ssrobot.mujoco.calibrate", description=__doc__.split("\n\n")[0]
    )
    parser.add_argument("package", help="a package directory, or an installed package's name")
    parser.add_argument("--keyframe", help="start at this keyframe")
    parser.add_argument("--configuration", help="move to this named configuration first")
    parser.add_argument(
        "--out", type=Path, default=Path("calibrate-gripper"), help="directory for the evidence"
    )
    args = parser.parse_args(argv)
    try:
        package = load_any(args.package)
        if (args.out / f"{package.description.name}.json").exists():
            print(f"error: {args.out / package.description.name}.json exists", file=sys.stderr)
            return 2
        measured = measure(package, keyframe=args.keyframe, configuration=args.configuration)
    except (CalibrationError, SsrobotError) as e:
        print(f"calibration failed: {e}", file=sys.stderr)
        return 1
    provenance = {
        "ssrobot": metadata.version("ssrobot"),
        "package": {"source": args.package, "fingerprint": package.description.fingerprint()},
        **environment(),
    }
    return report(args.out, evidence(package, measured, provenance), measured)


if __name__ == "__main__":
    sys.exit(main())

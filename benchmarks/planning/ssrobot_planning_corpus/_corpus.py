"""The frozen corpus: its manifest, its problems, and the worlds they name.

The corpus is a directory, ``data`` in the installed package::

    corpus.json                       the manifest: version, problems, every file's sha256
    packages/<name>/...               robot packages, copied verbatim
    worlds/<name>/...                 captured robot packages, collision geometry only, with
                                      their provenance.json
    licenses/                         the licenses of the captured worlds' sources, NOTICE.md
    scenes/<name>/scene.xml           MuJoCo scenes, with any files they include
    problems/<id>/problem.json        what is asked and how it is judged
    problems/<id>/snapshot.json       the SceneSnapshot it plans in (ssrobot wire format)
    problems/<id>/request.json        the PlanningRequest, at seed 0 (ssrobot wire format)

Nothing here imports MuJoCo; materializing a world is ``oracle``'s.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ssrobot import PlanningRequest, RobotPackage, SceneSnapshot, load_package, loads
from ssrobot.commands import TrajectoryContract, TrajectoryInterpolation

MANIFEST = "corpus.json"
SCHEMA = "ssrobot_planning_corpus.Corpus"
PROBLEM_SCHEMA = "ssrobot_planning_corpus.Problem"
VERSION = 1
SPLITS = ("development", "evaluation")
EXPECTATIONS = ("feasible", "infeasible")


def data_root() -> Path:
    """The corpus the package carries."""
    return Path(__file__).resolve().parent / "data"


class CorpusError(Exception):
    """The corpus itself is malformed: not an adapter's or a problem's outcome."""


@dataclass(frozen=True)
class Policy:
    """How a problem's results are judged: ``problem.json``'s ``validation``."""

    oracle_step_rad: float
    """States along every motion at most this far apart in every joint."""
    limit_tolerance: float
    """How far past a position limit a sampled state may be, in joint units."""
    distance_tolerance: float
    """How far inside a required separation a sampled state may be, in meters."""
    goal_tolerance: float
    """How far the motion's end may be from the goal, in joint units."""
    region_slack: float
    """How far outside a path-constraint region a sampled pose may be, in meters along a
    region axis or radians about one."""
    contract: TrajectoryContract
    """What a successful result is prepared for."""

    @classmethod
    def read(cls, data: dict[str, Any]) -> Policy:
        contract = data["contract"]
        return cls(
            oracle_step_rad=float(data["oracle_step_rad"]),
            limit_tolerance=float(data["limit_tolerance"]),
            distance_tolerance=float(data["distance_tolerance"]),
            goal_tolerance=float(data["goal_tolerance"]),
            region_slack=float(data["region_slack"]),
            contract=TrajectoryContract(
                period_ns=int(contract["period_ns"]),
                interpolation=TrajectoryInterpolation(contract["interpolation"]),
                fixed_period=bool(contract["fixed_period"]),
            ),
        )


@dataclass(frozen=True)
class Problem:
    """One frozen problem, read from its directory."""

    id: str
    category: str
    split: str
    summary: str
    manipulator: str
    expected: str
    seeds: tuple[int, ...]
    time_budget_s: float
    policy: Policy
    package_dir: Path
    scene: Path
    world: str
    """The world identity the snapshot names, which the files must compile to."""
    snapshot: SceneSnapshot
    request: PlanningRequest
    files: tuple[str, ...]
    """Every corpus file the problem reads, relative to the corpus root."""

    def package(self) -> RobotPackage:
        return load_package(self.package_dir)


@dataclass(frozen=True)
class Corpus:
    root: Path
    version: str
    manifest_sha256: str
    files: dict[str, str]
    """Each file's corpus-relative path and the sha256 the manifest pins."""
    problems: tuple[str, ...]

    def mismatched(self, paths: tuple[str, ...]) -> list[str]:
        """Those of ``paths`` whose bytes are not the ones the manifest pins, or that the
        manifest does not pin."""
        out = []
        for path in paths:
            pinned = self.files.get(path)
            file = self.root / path
            if pinned is None or not file.is_file() or _sha256(file) != pinned:
                out.append(path)
        return out

    def problem(self, problem_id: str) -> Problem:
        return read_problem(self.root, problem_id)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree_files(root: Path, under: Path) -> list[str]:
    """Every file below ``under``, relative to ``root``, sorted."""
    return sorted(p.relative_to(root).as_posix() for p in under.rglob("*") if p.is_file())


def read_corpus(root: Path | None = None) -> Corpus:
    root = data_root() if root is None else root
    path = root / MANIFEST
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise CorpusError(f"{path} does not read: {e}") from None
    if manifest.get("schema") != SCHEMA or manifest.get("schema_version") != VERSION:
        raise CorpusError(f"{path} is not a {SCHEMA} v{VERSION} manifest")
    return Corpus(
        root=root,
        version=str(manifest["version"]),
        manifest_sha256=_sha256(path),
        files={f["path"]: f["sha256"] for f in manifest["files"]},
        problems=tuple(manifest["problems"]),
    )


def read_problem(root: Path, problem_id: str) -> Problem:
    directory = root / "problems" / problem_id
    data = json.loads((directory / "problem.json").read_text(encoding="utf-8"))
    if data.get("schema") != PROBLEM_SCHEMA or data.get("schema_version") != VERSION:
        raise CorpusError(f"{problem_id}: problem.json is not a {PROBLEM_SCHEMA} v{VERSION}")
    if data["id"] != problem_id or data["split"] not in SPLITS:
        raise CorpusError(f"{problem_id}: its id or split is wrong")
    if data["expected"] not in EXPECTATIONS:
        raise CorpusError(f"{problem_id}: expected is one of {EXPECTATIONS}")
    snapshot = loads((directory / "snapshot.json").read_bytes(), SceneSnapshot)
    request = loads((directory / "request.json").read_bytes(), PlanningRequest)
    world = data["world"]
    if snapshot.model != world["identity"] or request.snapshot != snapshot.fingerprint():
        raise CorpusError(f"{problem_id}: the snapshot or request is not of the declared world")
    if request.timeout_s != float(data["time_budget_s"]) or request.seed != 0:
        raise CorpusError(f"{problem_id}: the request is not at seed 0 with the time budget")
    package_dir = root / world["package"]
    scene = root / world["scene"]
    files = (
        *tree_files(root, directory),
        *tree_files(root, package_dir),
        *tree_files(root, scene.parent),
    )
    return Problem(
        id=problem_id,
        category=data["category"],
        split=data["split"],
        summary=data["summary"],
        manipulator=data["manipulator"],
        expected=data["expected"],
        seeds=tuple(int(s) for s in data["seeds"]),
        time_budget_s=float(data["time_budget_s"]),
        policy=Policy.read(data["validation"]),
        package_dir=package_dir,
        scene=scene,
        world=world["identity"],
        snapshot=snapshot,
        request=request,
        files=tuple(sorted(files)),
    )

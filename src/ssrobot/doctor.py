"""Package health checks, including the wheel users would actually install."""

from __future__ import annotations

import os
import sys
import tempfile
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path

from ssrobot._wire import Record, Value, meta
from ssrobot.conformance import CheckOutcome
from ssrobot.errors import SsrobotError, ValidationError
from ssrobot.package import (
    MANIFEST,
    RobotPackage,
    load_installed_package,
    load_package,
    parse_manifest,
)
from ssrobot.refusals import guidance


@dataclass(frozen=True, slots=True, kw_only=True)
class DoctorCheck(Value):
    name: str = field(metadata=meta("Check name."))
    outcome: CheckOutcome = field(metadata=meta("Result."))
    detail: str = field(metadata=meta("What was found."))
    code: str | None = field(default=None, metadata=meta("A failed check's refusal code."))
    why: str | None = field(
        default=None, metadata=meta("Why ssrobot refuses rather than choosing for the author.")
    )
    next: str | None = field(default=None, metadata=meta("What to do next."))
    see: str | None = field(
        default=None,
        metadata=meta("The canonical document section, relative to the repository root."),
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class DoctorReport(Record):
    """The result of ``ssrobot doctor``."""

    SCHEMA = "ssrobot.DoctorReport"
    VERSION = 2

    robot: str | None = field(metadata=meta("Robot name, when the manifest could be read."))
    checks: tuple[DoctorCheck, ...] = field(metadata=meta("Every check, in order."))

    @property
    def passed(self) -> bool:
        return all(c.outcome is not CheckOutcome.FAILED for c in self.checks)


def load_any(package: str | os.PathLike[str]) -> RobotPackage:
    """A package directory, or else the name of an installed package."""
    return load_package(package) if Path(package).is_dir() else load_installed_package(str(package))


def doctor(
    package: str | os.PathLike[str], *, wheel: str | os.PathLike[str] | None = None
) -> DoctorReport:
    """Check a package and, given ``wheel``, the installed artifact built from it."""
    checks: list[DoctorCheck] = []

    def add(name: str, code: str | None, detail: str) -> None:
        """A passed check without ``code``; a failed one, with its guidance, with it."""
        if code is None:
            checks.append(DoctorCheck(name=name, outcome=CheckOutcome.PASSED, detail=detail))
            return
        g = guidance(code)
        checks.append(
            DoctorCheck(
                name=name,
                outcome=CheckOutcome.FAILED,
                detail=detail,
                code=code,
                why=g.why,
                next=g.next,
                see=g.see,
            )
        )

    try:
        source = load_any(package)
    except SsrobotError as e:
        add("manifest", e.code, f"{e.code} at {e.path or '-'}: {e.message}")
        for name in ("resources", "semantics", "capabilities", "planning", "wheel"):
            checks.append(
                DoctorCheck(
                    name=name,
                    outcome=CheckOutcome.NOT_APPLICABLE,
                    detail="the package did not load",
                )
            )
        return DoctorReport(robot=None, checks=tuple(checks))
    d = source.description
    add("manifest", None, f"loaded {d.name!r}, description {d.fingerprint()[:12]}")
    add("resources", None, f"{len(source.files)} files resolved inside the package root")
    unresolved = [x for x in source.diagnostics if x.code.startswith("ambiguous_")]
    if source.inference is not None:
        unresolved += [x for x in source.inference.diagnostics if x.code.startswith("ambiguous_")]
    add(
        "semantics",
        unresolved[0].code if unresolved else None,
        "every semantic is resolved"
        if not unresolved
        else "unresolved: " + "; ".join(f"{x.code}: {x.message}" for x in unresolved),
    )
    add(
        "capabilities",
        None,
        f"{len(d.commands)} command capabilities and {len(d.channels)} channels, "
        "all declared explicitly",
    )
    checks.append(_planning(source))
    if wheel is None:
        checks.append(
            DoctorCheck(
                name="wheel", outcome=CheckOutcome.NOT_APPLICABLE, detail="no --wheel given"
            )
        )
    else:
        code, detail = _check_wheel(source, Path(wheel))
        add("wheel", code, detail)
    return DoctorReport(robot=d.name, checks=tuple(checks))


def _planning(source: RobotPackage) -> DoctorCheck:
    """Whether every manipulator can be planned: timing needs each of its joints'
    velocity and acceleration limits. Not a failure, since a package may only describe a
    robot; it says which joints keep planning from applying."""
    d = source.description
    untimed = {
        m.name: [
            j
            for j in d.group(m.group).joints
            if d.joint(j).limits.velocity is None or d.joint(j).limits.acceleration is None
        ]
        for m in d.manipulators
    }
    untimed = {m: joints for m, joints in untimed.items() if joints}
    if d.manipulators and not untimed:
        return DoctorCheck(
            name="planning",
            outcome=CheckOutcome.PASSED,
            detail=f"every joint of {len(d.manipulators)} manipulator(s) declares the "
            "velocity and acceleration limits timing needs",
        )
    g = guidance("undeclared_limits")
    return DoctorCheck(
        name="planning",
        outcome=CheckOutcome.NOT_APPLICABLE,
        detail="no manipulators"
        if not d.manipulators
        else "planning would refuse (undeclared_limits): "
        + "; ".join(f"{m}: {', '.join(js)}" for m, js in untimed.items())
        + " declare no velocity or acceleration limit",
        code=None if not d.manipulators else "undeclared_limits",
        why=None if not d.manipulators else g.why,
        next=None if not d.manipulators else g.next,
        see=None if not d.manipulators else g.see,
    )


def _expected_files(source: RobotPackage) -> list[str]:
    """Every file the package needs, relative to its root, expanding asset directories."""
    out = []
    for f in source.files:
        target = source.root / f.path
        if target.is_dir():
            out += sorted(
                p.relative_to(source.root).as_posix() for p in target.rglob("*") if p.is_file()
            )
        else:
            out.append(f.path)
    return list(dict.fromkeys(out))


def _check_wheel(source: RobotPackage, wheel: Path) -> tuple[str | None, str]:
    """No code and what was found, or the failure's code and what was wrong."""
    try:
        return _inspect_wheel(source, wheel)
    except (OSError, EOFError, zipfile.BadZipFile, zipfile.LargeZipFile, zlib.error) as e:
        return "wheel_unreadable", f"cannot read {wheel}: {type(e).__name__}: {e}"


def _inspect_wheel(source: RobotPackage, wheel: Path) -> tuple[str | None, str]:
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
        homes = []
        for name in sorted(n for n in names if n == MANIFEST or n.endswith(f"/{MANIFEST}")):
            try:
                manifest = parse_manifest(archive.read(name).decode("utf-8"))
            except (ValidationError, UnicodeDecodeError):
                continue
            if manifest.robot == source.manifest.robot:
                homes.append(name.removesuffix(MANIFEST).rstrip("/"))
        if len(homes) != 1:
            return (
                "wheel_manifest",
                f"expected one {MANIFEST} for {source.manifest.robot!r} in the wheel, "
                f"found {len(homes)}",
            )
        home = homes[0]
        prefix = f"{home}/" if home else ""
        missing = [p for p in _expected_files(source) if f"{prefix}{p}" not in names]
        if missing:
            return (
                "wheel_incomplete",
                f"the wheel lacks {len(missing)} file(s) the package needs: {missing}",
            )
        module = home.replace("/", ".")
        with tempfile.TemporaryDirectory(prefix="ssrobot-wheel-") as extracted:
            archive.extractall(extracted)
            sys.path.insert(0, extracted)
            try:
                installed = load_installed_package(module)
            except SsrobotError as e:
                return (
                    "wheel_unloadable",
                    f"the installed package does not load: {e.code} at {e.path}: {e.message}",
                )
            finally:
                sys.path.remove(extracted)
    expected = {(f.role, f.path, f.sha256) for f in source.files}
    got = {(f.role, f.path, f.sha256) for f in installed.files}
    if installed.description != source.description or expected != got:
        return "wheel_differs", "the installed package differs from the source package"
    return None, (
        f"the wheel holds {module or '<root>'}/{MANIFEST} and all {len(_expected_files(source))} "
        "files it needs; loading it installed gives the same description and files"
    )

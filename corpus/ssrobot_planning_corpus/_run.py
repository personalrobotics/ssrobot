"""Running an adapter on the corpus, verifying the result, and regenerating it.

``run`` plans every (problem, seed) with one adapter and writes, into a new directory:

- ``semantic.json``: verdicts, codes, booleans and identities only, the same bytes on
  every platform for a deterministic adapter;
- ``report.json``: the semantic records with the oracle's measurements and the
  comparable costs added, the same bytes on one machine;
- ``environment.json``: wall and CPU time, peak memory, the host and the versions,
  labelled nondeterministic;
- ``records/<problem>/<seed>/result.json`` and ``prepared.json``: the adapter's result
  and the command prepared from it, in ssrobot's wire format, which ``verify`` judges
  again without the adapter.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
import importlib.metadata
import itertools
import json
import math
import os
import platform
import resource
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ssrobot import (
    CapabilityError,
    PlanningRequest,
    PlanResult,
    PlanStatus,
    PreparedTrajectory,
    RobotPackage,
    SsrobotError,
    TimedTrajectory,
    dumps,
    loads,
)
from ssrobot.mujoco import MujocoRuntime
from ssrobot.planning_contracts import (
    Planner,
    TrajectoryProcessor,
    check_planned_in,
    check_result,
    negotiate,
    trajectory_identity,
)
from ssrobot.preparation import compile_plan
from ssrobot_planning_corpus._corpus import Corpus, Problem, read_corpus
from ssrobot_planning_corpus.oracle import Findings, Oracle, OracleError

PlannerFactory = Callable[[RobotPackage, str], Planner]

SEMANTIC, REPORT, ENVIRONMENT, RECORDS = (
    "semantic.json",
    "report.json",
    "environment.json",
    "records",
)
RESULT, PREPARED = "result.json", "prepared.json"
VERDICTS = (
    "correct_success",
    "correct_failure",
    "incomplete",
    "incorrect",
    "unsupported",
    "invalid_problem",
)

ADAPTERS = {
    "sscbirrt": ("ssrobot.planning._cbirrt:conformance_adapter", "rest_to_rest", "ssrobot"),
    "ssompl": ("ssrobot_planning_corpus._run:ssompl_make", "rest_to_rest", "ssompl"),
}
"""The reference adapters by name, each with the processor it runs with: sscbirrt is
``CBiRRT.from_package``, as the planner conformance kit builds it, and ssompl is its
own ``make`` (``ssompl_make``); the third item is the module whose distribution provides
the adapter. Any other ``--adapter`` is ``module:factory``, called as
``factory(package, manipulator)``."""


def ssompl_make(package: RobotPackage, manipulator: str) -> Planner:
    """``ssompl.make``, with OMPL's own log, which prints every plan's progress to
    stdout, at warnings only. The planner is ``make``'s, unchanged."""
    from ompl import util
    from ssompl import make

    util.setLogLevel(util.LOG_WARN)
    planner: Planner = make(package, manipulator)
    return planner


READINESS_CHECKS = (
    "source_motion",
    "compiled_motion",
    "description_limits",
    "effective_rates",
    "start",
    "goal",
)
"""The readiness checks ``ssrobot.preparation.compile_plan`` runs, in its order."""

PROCESSORS = {"rest_to_rest": "ssrobot.planning:RestToRestProcessor"}

NAMESPACED_OPTIONS = "."
"""A diagnostic whose code has a dot is a backend's namespaced record, such as
``sscbirrt.options`` or ``ompl.options``; the first other code is the outcome's."""


def load(spec: str, known: dict[str, str]) -> Any:
    target = known.get(spec, spec)
    module, colon, attribute = target.partition(":")
    if not colon or not module or not attribute:
        raise ValueError(f"{spec!r} is neither one of {sorted(known)} nor module:attribute")
    obj: Any = importlib.import_module(module)
    for part in attribute.split("."):
        obj = getattr(obj, part)
    return obj


@dataclass(frozen=True)
class Adapter:
    """An adapter as the command names it, its factory, and its processor."""

    name: str
    factory: PlannerFactory
    processor_name: str | None
    processor: TrajectoryProcessor | None
    module: str = ""
    """The module whose installed distribution provides the adapter."""

    @classmethod
    def resolve(cls, adapter: str, processor: str | None = None) -> Adapter:
        if adapter in ADAPTERS:
            target, default, module = ADAPTERS[adapter]
            processor = processor or default
        else:
            target, module = adapter, adapter.partition(":")[0]
        factory = load(target, {})
        made = None if processor is None else load(processor, PROCESSORS)()
        return cls(adapter, factory, processor, made, module)


def _distribution(module: str) -> str | None:
    top = module.split(".")[0]
    names = sorted(importlib.metadata.packages_distributions().get(top, []))
    for name in [*names, top]:
        try:
            return f"{name} {importlib.metadata.version(name)}"
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def _first_code(result: PlanResult) -> str | None:
    return next((d.code for d in result.diagnostics if NAMESPACED_OPTIONS not in d.code), None)


def _canonical_sha256(text: str) -> str:
    canonical = json.dumps(json.loads(text), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _length(rows: Sequence[Sequence[float]]) -> float:
    return math.fsum(
        math.sqrt(math.fsum((b - a) ** 2 for a, b in zip(p, q, strict=True)))
        for p, q in itertools.pairwise(rows)
    )


@dataclass
class Judged:
    """The oracle's findings and the preparation of one result: what ``run`` measures
    and ``verify`` measures again."""

    path: Findings | None = None
    trajectory: Findings | None = None
    command: Findings | None = None
    oracle_code: str | None = None
    prepared: bool | None = None
    prepare_code: str | None = None
    failed_checks: tuple[str, ...] = ()
    geometry_preserved: bool | None = None
    source_matches: bool | None = None
    request_matches: bool | None = None
    joint_path_length: float | None = None
    duration_s: float | None = None

    def violations(self) -> list[str]:
        return sorted(
            {v for f in (self.path, self.trajectory, self.command) if f for v in f.violations}
        )


def _timed(result: PlanResult, processor: TrajectoryProcessor | None) -> TimedTrajectory | None:
    if result.trajectory is not None:
        return result.trajectory
    if processor is not None and result.path is not None:
        return processor.process(result.path, result.request.limits)
    return None


def judge_prepared(
    judged: Judged,
    prepared: PreparedTrajectory,
    request: PlanningRequest,
    result: PlanResult,
    oracle: Oracle,
    processor: TrajectoryProcessor | None,
) -> None:
    """The command prepared from ``result``: is it of this request, does it sample this
    result's trajectory, and is it valid by the oracle."""
    timed = _timed(result, processor)
    judged.request_matches = prepared.request == request
    judged.source_matches = timed is not None and prepared.source == trajectory_identity(timed)
    judged.geometry_preserved = prepared.geometry_preserved
    rows = prepared.command.positions
    judged.command = oracle.command(rows)
    judged.joint_path_length = _length(rows)
    judged.duration_s = prepared.command.time_from_start_ns[-1] / 1e9


def judge_motion(judged: Judged, result: PlanResult, oracle: Oracle) -> None:
    try:
        if result.path is not None:
            judged.path = oracle.path(result.path)
        if result.trajectory is not None:
            judged.trajectory = oracle.trajectory(result.trajectory)
    except OracleError as e:
        judged.oracle_code = e.code


def verdict(
    problem: Problem,
    *,
    supported: bool,
    succeeded: bool,
    contract_code: str | None,
    judged: Judged,
) -> str:
    """What one record means. A success is correct only if it answers exactly the
    request, every motion and the prepared command are valid by the oracle, and the
    command was prepared from this result's own trajectory."""
    if not supported:
        return "unsupported"
    if contract_code is not None:
        return "incorrect"
    if not succeeded:
        return "correct_failure" if problem.expected == "infeasible" else "incomplete"
    if (
        problem.expected == "infeasible"
        or judged.oracle_code is not None
        or judged.violations()
        or not judged.prepared
        or not judged.source_matches
        or not judged.request_matches
    ):
        return "incorrect"
    return "correct_success"


def _findings(f: Findings | None, full: bool) -> dict[str, Any] | None:
    if f is None:
        return None
    return f.report() if full else f.semantic()


def _judged(judged: Judged, full: bool) -> dict[str, Any]:
    oracle: dict[str, Any] = {
        "code": judged.oracle_code,
        "path": _findings(judged.path, full),
        "trajectory": _findings(judged.trajectory, full),
        "command": _findings(judged.command, full),
    }
    preparation = {
        "prepared": judged.prepared,
        "code": judged.prepare_code,
        "failed_checks": list(judged.failed_checks),
        "geometry_preserved": judged.geometry_preserved,
        "source_matches_result": judged.source_matches,
        "request_matches": judged.request_matches,
    }
    return {"oracle": oracle, "preparation": preparation}


@dataclass
class Record:
    problem: Problem
    seed: int
    request: PlanningRequest
    supported: bool = True
    capability_code: str | None = None
    problem_error: str | None = None
    corpus_mismatch: tuple[str, ...] = ()
    status: str | None = None
    code: str | None = None
    contract_code: str | None = None
    wire_code: str | None = None
    validation: tuple[dict[str, Any], ...] = ()
    options: tuple[dict[str, str], ...] = ()
    judged: Judged = dataclasses.field(default_factory=Judged)
    verdict: str = ""
    result_fingerprint: str | None = None
    prepared_fingerprint: str | None = None
    wall_s: float | None = None
    cpu_s: float | None = None

    def semantic(self, full: bool = False) -> dict[str, Any]:
        p = self.problem
        out: dict[str, Any] = {
            "problem": p.id,
            "seed": self.seed,
            "split": p.split,
            "category": p.category,
            "expected": p.expected,
            "verdict": self.verdict,
            "problem_error": self.problem_error,
            "corpus_mismatch": list(self.corpus_mismatch),
            "supported": self.supported,
            "capability_code": self.capability_code,
            "status": self.status,
            "code": self.code,
            "budget_sensitive": self.status == PlanStatus.TIMEOUT.value,
            "result_contract": {"code": self.contract_code, "wire_code": self.wire_code},
            "adapter_validation": list(self.validation),
            "options": list(self.options),
            "identities": {
                "request": self.request.fingerprint(),
                "snapshot": p.snapshot.fingerprint(),
                "world": p.world,
            },
            **_judged(self.judged, full),
        }
        if full:
            out["cost"] = {
                "joint_path_length": self.judged.joint_path_length,
                "joint_path_length_of": "the prepared command, as straight joint-space lines",
                "duration_s": self.judged.duration_s,
                "duration_s_is": "comparable_only_with_same_processor",
            }
            out["fingerprints"] = {
                "result": self.result_fingerprint,
                "prepared": self.prepared_fingerprint,
            }
        return out


def _cpu() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime + usage.ru_stime


def _plan_one(
    record: Record,
    planner: Planner,
    adapter: Adapter,
    scene: Any,
    oracle: Oracle,
    directory: Path,
) -> None:
    problem, request = record.problem, record.request
    description = oracle.description
    try:
        negotiate(request, planner.capabilities(request), adapter.processor)
    except CapabilityError as e:
        record.supported, record.capability_code = False, e.code
        return
    except SsrobotError as e:
        record.contract_code = e.code
        return
    except Exception as e:  # the adapter breaking its contract is this record's outcome
        record.contract_code = f"adapter_exception:{type(e).__name__}"
        return
    wall, cpu = time.perf_counter(), _cpu()
    try:
        result = planner.plan(request, scene, abort=None)
    except SsrobotError as e:
        record.status, record.code = "refused", e.code
        return
    except Exception as e:
        record.contract_code = f"adapter_exception:{type(e).__name__}"
        return
    finally:
        record.wall_s, record.cpu_s = time.perf_counter() - wall, _cpu() - cpu
    if not isinstance(result, PlanResult):
        record.contract_code = "planner_contract"
        return
    directory.mkdir(parents=True, exist_ok=True)
    text = dumps(result)
    (directory / RESULT).write_text(text + "\n", encoding="utf-8")
    record.result_fingerprint = _canonical_sha256(text)
    record.status, record.code = result.status.value, _first_code(result)
    record.options = tuple(
        {"code": d.code, "message": d.message}
        for d in result.diagnostics
        if NAMESPACED_OPTIONS in d.code
    )
    record.validation = tuple(
        {
            "subject": v.subject.value,
            "valid": v.valid,
            "validator": v.validator.implementation,
            "policy": v.validator.policy.name,
            "guarantee": v.validator.policy.guarantee.value,
        }
        for v in result.validation
    )
    # A request built on another snapshot is stale (request_mismatch); any other is not
    # the request asked (planner_contract).
    try:
        check_planned_in(result.request, description, problem.snapshot)
        check_result(request, result)
    except SsrobotError as e:
        record.contract_code = e.code
    try:
        if loads(text, PlanResult) != result:
            record.wire_code = "wire_mismatch"
    except SsrobotError as e:
        record.wire_code = e.code
    record.contract_code = record.contract_code or record.wire_code
    if not result.succeeded:
        return
    judged = record.judged
    judge_motion(judged, result, oracle)
    try:
        validator = planner.validator(request, scene)
        preparation = compile_plan(
            result,
            scene,
            validator=validator,
            description=description,
            contract=problem.policy.contract,
            processor=adapter.processor,
            tolerance=problem.policy.goal_tolerance,
        )
    except SsrobotError as e:
        judged.prepared, judged.prepare_code = False, e.code
        return
    prepared = preparation.prepared
    if prepared is None:
        judged.prepared, judged.prepare_code = False, "execution_unready"
        judged.failed_checks = tuple(
            name for name in READINESS_CHECKS if f"{name}: " in preparation.refusal
        )
        return
    judged.prepared = True
    text = dumps(prepared)
    (directory / PREPARED).write_text(text + "\n", encoding="utf-8")
    record.prepared_fingerprint = _canonical_sha256(text)
    judge_prepared(judged, prepared, request, result, oracle, adapter.processor)


def _problem_records(corpus: Corpus, problem: Problem, adapter: Adapter, out: Path) -> list[Record]:
    records = [
        Record(problem=problem, seed=s, request=dataclasses.replace(problem.request, seed=s))
        for s in problem.seeds
    ]
    mismatched = tuple(corpus.mismatched(problem.files))
    for r in records:
        r.corpus_mismatch = mismatched
    package = problem.package()
    runtime = MujocoRuntime(package, scene=problem.scene)
    try:
        # The oracle's world first: it refuses files that are not the snapshot's world.
        oracle = Oracle(package, problem.scene, problem.snapshot, problem.request, problem.policy)
        if mismatched:
            raise OracleError("corpus_mismatch", f"files differ from the manifest: {mismatched}")
        runtime.open(package.description)
        scene = runtime.planning_scene(
            problem.snapshot, problem.request.group, clearance_m=problem.request.clearance_m
        )
    except (SsrobotError, OracleError) as e:
        runtime.close()
        for r in records:
            r.problem_error, r.verdict = e.code, "invalid_problem"
        return records
    try:
        try:
            planner = adapter.factory(package, problem.manipulator)
        except Exception as e:  # the factory failing is every record's outcome
            for r in records:
                r.contract_code, r.verdict = f"adapter_exception:{type(e).__name__}", "incorrect"
            return records
        for r in records:
            _plan_one(r, planner, adapter, scene, oracle, out / RECORDS / problem.id / str(r.seed))
            r.verdict = verdict(
                problem,
                supported=r.supported,
                succeeded=r.status == PlanStatus.SUCCEEDED.value,
                contract_code=r.contract_code,
                judged=r.judged,
            )
    finally:
        runtime.close()
    return records


def _versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in (
        "ssrobot",
        "ssrobot-planning-corpus",
        "mujoco",
        "sscbirrt",
        "ssik",
        "sstsr",
        "ssompl",
        "ompl",
        "numpy",
    ):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def _wheels() -> dict[str, dict[str, str | None]]:
    """What each installed distribution was installed from: the wheel's sha256 when the
    installer recorded it (PEP 610 ``direct_url.json``; uv records none), and always the
    sha256 of the installed ``RECORD``, which lists every installed file's own hash, so
    it identifies the installed files whatever the installer."""
    out: dict[str, dict[str, str | None]] = {}
    for name in ("ssrobot", "ssrobot-planning-corpus"):
        try:
            dist = importlib.metadata.distribution(name)
        except importlib.metadata.PackageNotFoundError:
            continue
        direct = json.loads(dist.read_text("direct_url.json") or "{}")
        info = direct.get("archive_info", {})
        legacy = info.get("hash", "")
        record = dist.read_text("RECORD")
        out[name] = {
            "installed_from": direct.get("url"),
            "wheel_sha256": info.get("hashes", {}).get("sha256")
            or (legacy[7:] if legacy.startswith("sha256=") else None),
            "record_sha256": None
            if record is None
            else hashlib.sha256(record.encode()).hexdigest(),
        }
    return out


def _write(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _header(
    corpus: Corpus, adapter: Adapter, planner: str | None, split: str | None
) -> dict[str, Any]:
    module = adapter.module or getattr(adapter.factory, "__module__", None) or "unknown"
    return {
        "schema": "ssrobot_planning_corpus.Report",
        "schema_version": 2,
        "corpus": corpus.version,
        "corpus_manifest_sha256": corpus.manifest_sha256,
        "adapter": adapter.name,
        "adapter_distribution": _distribution(module),
        "planner": planner,
        "processor": adapter.processor_name,
        "split": split or "all",
    }


def run(
    adapter: Adapter,
    out: Path,
    *,
    split: str | None = None,
    corpus: Corpus | None = None,
) -> list[Record]:
    """Plan every (problem, seed) of ``split`` with ``adapter`` and write the reports
    into ``out``, which must not exist."""
    corpus = corpus or read_corpus()
    out.mkdir(parents=True)
    started, cpu = time.perf_counter(), _cpu()
    records: list[Record] = []
    planner_name = None
    for problem_id in corpus.problems:
        problem = corpus.problem(problem_id)
        if split is not None and problem.split != split:
            continue
        records += _problem_records(corpus, problem, adapter, out)
        if planner_name is None:
            try:
                planner_name = str(adapter.factory(problem.package(), problem.manipulator).name)
            except Exception as e:  # recorded, not raised: the report still names the attempt
                planner_name = f"unavailable: {type(e).__name__}"
    header = _header(corpus, adapter, planner_name, split)
    summary = {
        p: dict(sorted(Counter(r.verdict for r in records if r.problem.id == p).items()))
        for p in sorted({r.problem.id for r in records})
    }
    _write(
        out / SEMANTIC,
        {**header, "summary": summary, "records": [r.semantic() for r in records]},
    )
    _write(
        out / REPORT,
        {
            **header,
            "summary": summary,
            "nondeterministic": False,
            "floats": "the same bytes on one machine; last bits may differ across platforms",
            "records": [r.semantic(full=True) for r in records],
        },
    )
    usage = resource.getrusage(resource.RUSAGE_SELF)
    _write(
        out / ENVIRONMENT,
        {
            "schema": "ssrobot_planning_corpus.Environment",
            "schema_version": 1,
            "nondeterministic": True,
            "note": "Times and memory are of this machine and this run: never portable "
            "correctness claims, and comparable only on one host.",
            "adapter": adapter.name,
            "corpus": corpus.version,
            "corpus_manifest_sha256": corpus.manifest_sha256,
            "distributions": _wheels(),
            "versions": _versions(),
            "python": sys.version,
            "platform": platform.platform(),
            "uname": list(platform.uname()),
            "cpu_count": os.cpu_count(),
            "wall_s": time.perf_counter() - started,
            "cpu_s": _cpu() - cpu,
            "peak_rss": usage.ru_maxrss,
            "peak_rss_unit": "bytes" if sys.platform == "darwin" else "KiB",
            "records": [
                {
                    "problem": r.problem.id,
                    "seed": r.seed,
                    "planning_wall_s": r.wall_s,
                    "planning_cpu_s": r.cpu_s,
                    "time_budget_s": r.problem.time_budget_s,
                }
                for r in records
            ],
        },
    )
    return records


# -- verify ----------------------------------------------------------------------------


def verify(directory: Path, corpus: Corpus | None = None) -> list[str]:
    """Judge ``directory``'s stored results and prepared commands again with the oracle
    alone, no adapter, and compare with its ``semantic.json``. Returns the problems
    found, each naming its (problem, seed); none means it verifies."""
    corpus = corpus or read_corpus()
    try:
        stored = json.loads((directory / SEMANTIC).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return [f"{directory}: no readable {SEMANTIC}: {e}"]
    problems: list[str] = []
    if stored.get("corpus_manifest_sha256") != corpus.manifest_sha256:
        problems.append("the report is of another corpus manifest")
    processor_name = stored.get("processor")
    processor = None if processor_name is None else load(processor_name, PROCESSORS)()
    by_problem: dict[str, list[dict[str, Any]]] = {}
    for entry in stored["records"]:
        by_problem.setdefault(entry["problem"], []).append(entry)
    for problem_id, entries in sorted(by_problem.items()):
        if problem_id not in corpus.problems:
            problems.append(f"{problem_id}: not a problem of this corpus")
            continue
        problem = corpus.problem(problem_id)
        mismatched = corpus.mismatched(problem.files)
        oracle: Oracle | None = None
        error = None
        try:
            oracle = Oracle(
                problem.package(), problem.scene, problem.snapshot, problem.request, problem.policy
            )
        except (SsrobotError, OracleError) as e:
            error = e.code
        for entry in entries:
            problems += _verify_one(directory, problem, entry, oracle, error, mismatched, processor)
    return problems


def _verify_one(
    directory: Path,
    problem: Problem,
    entry: dict[str, Any],
    oracle: Oracle | None,
    error: str | None,
    mismatched: list[str],
    processor: TrajectoryProcessor | None,
) -> list[str]:
    seed = entry["seed"]
    where = f"{problem.id} seed {seed}"
    request = dataclasses.replace(problem.request, seed=seed)
    found = []
    identities = {
        "request": request.fingerprint(),
        "snapshot": problem.snapshot.fingerprint(),
        "world": problem.world,
    }
    if entry["identities"] != identities:
        found.append(f"{where}: the recorded identities are not this problem's")
    if error is not None or mismatched:
        recomputed = "invalid_problem"
        if entry["verdict"] != recomputed:
            found.append(
                f"{where}: the problem does not materialize here ({error or 'corpus_mismatch'})"
            )
        return found
    assert oracle is not None
    if entry["problem_error"] is not None:
        return [*found, f"{where}: recorded {entry['problem_error']}, but the problem materializes"]
    if not entry["supported"] or entry["status"] is None or entry["status"] == "refused":
        return found
    record_dir = directory / RECORDS / problem.id / str(seed)
    judged = Judged()
    contract_code = entry["result_contract"]["code"]
    try:
        result = loads((record_dir / RESULT).read_bytes(), PlanResult)
    except OSError:
        return [*found, f"{where}: no stored result"]
    except SsrobotError as e:
        if entry["result_contract"]["wire_code"] != e.code:
            found.append(f"{where}: the stored result does not decode ({e.code})")
        if entry["verdict"] != "incorrect":
            found.append(f"{where}: recorded {entry['verdict']} for a result that does not decode")
        return found
    if result.status.value != entry["status"]:
        found.append(f"{where}: the stored result ended {result.status.value}")
    if result.succeeded:
        judge_motion(judged, result, oracle)
        stored_prep = entry["preparation"]
        judged.prepared, judged.prepare_code = stored_prep["prepared"], stored_prep["code"]
        judged.failed_checks = tuple(stored_prep["failed_checks"])
        if stored_prep["prepared"]:
            try:
                prepared = loads((record_dir / PREPARED).read_bytes(), PreparedTrajectory)
            except (OSError, SsrobotError) as e:
                return [*found, f"{where}: the stored prepared command does not read: {e}"]
            judge_prepared(judged, prepared, request, result, oracle, processor)
            if not judged.source_matches:
                found.append(
                    f"{where}: prepared_source_mismatch: the prepared command does not sample "
                    "this result's trajectory"
                )
            if not judged.request_matches:
                found.append(f"{where}: prepared_request_mismatch")
    recomputed = verdict(
        problem,
        supported=True,
        succeeded=result.succeeded,
        contract_code=contract_code,
        judged=judged,
    )
    if recomputed != entry["verdict"]:
        found.append(f"{where}: recorded {entry['verdict']}, judged {recomputed}")
    mine = _judged(judged, full=False)
    if mine["oracle"] != entry["oracle"]:
        found.append(f"{where}: the oracle's findings differ from the recorded ones")
    return found


# -- check -----------------------------------------------------------------------------


def _tree(root: Path) -> dict[str, bytes]:
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name != ENVIRONMENT
    }


def _semantic_differences(stored: dict[str, Any], regenerated: dict[str, Any]) -> list[str]:
    """Where a regenerated ``semantic.json`` differs from the committed one: each header
    field, then each record by problem and seed, naming the fields that differ."""
    out = [
        f"  header {k}: {stored.get(k)!r} -> {regenerated.get(k)!r}"
        for k in sorted(set(stored) | set(regenerated))
        if k != "records" and stored.get(k) != regenerated.get(k)
    ]
    old = {(r.get("problem"), r.get("seed")): r for r in stored.get("records", [])}
    new = {(r.get("problem"), r.get("seed")): r for r in regenerated.get("records", [])}
    for key in sorted(set(old) | set(new), key=str):
        a, b = old.get(key, {}), new.get(key, {})
        fields = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        if fields:
            out.append(
                f"  {key[0]} seed {key[1]}: "
                + "; ".join(
                    f"{k}: {json.dumps(a.get(k), sort_keys=True)[:300]} -> "
                    f"{json.dumps(b.get(k), sort_keys=True)[:300]}"
                    for k in fields
                )
            )
    return out


def check(committed: Path, adapter: Adapter) -> list[str]:
    """Regenerate ``committed`` twice, for its split: its ``semantic.json`` must be the
    committed bytes, the two regenerations must agree byte for byte in everything but
    ``environment.json``, and the regeneration must verify."""
    expected = committed / SEMANTIC
    if not expected.is_file():
        return [f"{committed} holds no {SEMANTIC}"]
    stored = json.loads(expected.read_text(encoding="utf-8"))
    split = None if stored.get("split") == "all" else stored.get("split")
    if stored.get("adapter") != adapter.name:
        return [f"{committed} is a report of {stored.get('adapter')!r}, not {adapter.name!r}"]
    problems = []
    with tempfile.TemporaryDirectory() as tmp:
        first, second = Path(tmp) / "first", Path(tmp) / "second"
        run(adapter, first, split=split)
        run(adapter, second, split=split)
        if (first / SEMANTIC).read_bytes() != expected.read_bytes():
            problems.append(f"the regenerated {SEMANTIC} differs from the committed one")
            regenerated = json.loads((first / SEMANTIC).read_text(encoding="utf-8"))
            problems += _semantic_differences(stored, regenerated)
        a, b = _tree(first), _tree(second)
        differ = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        if differ:
            problems.append(f"two regenerations here differ in {differ[:5]}")
        problems += [f"regenerated: {p}" for p in verify(first)]
    return problems

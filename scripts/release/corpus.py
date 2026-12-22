"""The planning corpus's release checks and report (corpus-release.yml).

Usage:
  python scripts/release/corpus.py verify PYTHON REPORTS_DIR OUT_DIR [--wheel WHEEL]
                                          [--evaluation ADAPTER]
  python scripts/release/corpus.py report ARTIFACTS_DIR OUT_DIR
  python scripts/release/corpus.py installed RELEASE_REPORT PUBLISHED_JSON VERIFY_JSON

``verify`` runs, with PYTHON, the interpreter of a clean environment with
ssrobot-planning-corpus installed, ``python -m ssrobot_planning_corpus verify`` on each
committed report in REPORTS_DIR (``corpus/reports/<corpus version>``). With
``--evaluation ADAPTER`` it also runs the adapter on the evaluation split twice: the two
runs must be the same bytes but for ``environment.json``, the first must verify, and its
records and summary must be the committed report's for the evaluation problems. Writes
OUT_DIR/verify.json, with the installed versions and WHEEL's sha256 when given, and
OUT_DIR/commands.txt, every command run, and exits non-zero unless all of it passed.

``report`` reads the guard's VERSION, TAG and INDEX from the environment and the release
run's artifacts, one directory each: ``dist`` (the wheel, the sdist and their
SHA256SUMS) and ``corpus-verify`` (``verify`` from the built wheel, the environment it
ran in, the append-only comparison, ``freeze --check``'s output, and the reports
tarball). It requires the files to match SHA256SUMS and the verified wheel to be the
built one, and writes OUT_DIR/release-report.json with the sha256 of every file the
release carries.

``installed`` runs after publication: the index's files (scripts/release/published.py)
must be the report's, and ``verify``, run from the environment that installed the
release from the index, must have passed on the released version. It adds that to the
report. Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DIST = "ssrobot-planning-corpus"
STEM = "ssrobot_planning_corpus"
VERSIONS = (DIST, "ssrobot", "mujoco", "sscbirrt", "ssik", "sstsr", "numpy")
VERIFY_FILES = ("verify.json", "commands.txt", "environment.txt", "append-only.json")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path) -> Any:
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _tree(root: Path) -> dict[str, bytes]:
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name != "environment.json"
    }


def verify(
    python: str, reports: Path, out: Path, wheel: Path | None, evaluation: str | None
) -> int:
    out.mkdir(parents=True, exist_ok=True)
    commands: list[dict[str, Any]] = []
    log = (out / "commands.txt").open("w", encoding="utf-8")

    def run(*args: str) -> int:
        argv = [python, "-P", *args]
        print(f"$ {shlex.join(argv)}", flush=True)
        code = subprocess.run(argv, check=False).returncode
        commands.append({"argv": argv, "exit": code})
        log.write(f"{shlex.join(argv)}\n# exit {code}\n")
        log.flush()
        return code

    probe = (
        "import importlib.metadata as m, json, platform\n"
        f"names = {list(VERSIONS)!r}\n"
        "def v(n):\n"
        "    try:\n"
        "        return m.version(n)\n"
        "    except m.PackageNotFoundError:\n"
        "        return None\n"
        "print(json.dumps({'python': platform.python_version(), "
        "'versions': {n: v(n) for n in names}}))\n"
    )
    found = json.loads(
        subprocess.run([python, "-P", "-c", probe], check=True, capture_output=True).stdout
    )
    adapters = sorted(p.parent.name for p in reports.glob("*/semantic.json"))
    if not adapters:
        raise SystemExit(f"{reports} holds no committed report")
    failures = [
        f"{a}'s committed report does not verify"
        for a in adapters
        if run("-m", STEM, "verify", str(reports / a))
    ]
    comparison: dict[str, Any] | None = None
    if evaluation is not None:
        comparison = {"adapter": evaluation, "split": "evaluation", "problems": []}
        committed = _load(reports / evaluation / "semantic.json")
        with tempfile.TemporaryDirectory() as tmp:
            runs = [Path(tmp) / "first", Path(tmp) / "second"]
            for target in runs:
                split = ("--adapter", evaluation, "--split", "evaluation")
                if run("-m", STEM, "run", *split, "--out", str(target)):
                    failures.append(f"{evaluation} evaluation run")
            if not failures:
                if _tree(runs[0]) != _tree(runs[1]):
                    failures.append(f"two {evaluation} evaluation runs differ")
                if run("-m", STEM, "verify", str(runs[0])):
                    failures.append(f"the {evaluation} evaluation run does not verify")
                mine = _load(runs[0] / "semantic.json")
                problems = sorted(mine["summary"])
                theirs = [r for r in committed["records"] if r["problem"] in problems]
                same_header = {
                    k: mine[k] == committed[k]
                    for k in (
                        "schema",
                        "schema_version",
                        "corpus",
                        "corpus_manifest_sha256",
                        "adapter",
                        "planner",
                        "processor",
                    )
                }
                comparison.update(
                    problems=problems,
                    records=len(mine["records"]),
                    header=same_header,
                    adapter_distribution=mine["adapter_distribution"],
                    records_match=mine["records"] == theirs,
                    summary_match=mine["summary"] == {p: committed["summary"][p] for p in problems},
                )
                if not (
                    problems
                    and all(same_header.values())
                    and comparison["records_match"]
                    and comparison["summary_match"]
                ):
                    failures.append(
                        f"the {evaluation} evaluation run is not the committed report's"
                    )
    log.close()
    result = {
        **found,
        "wheel": None if wheel is None else {"wheel": wheel.name, "sha256": _sha256(wheel)},
        "reports": str(reports.relative_to(ROOT)) if reports.is_relative_to(ROOT) else str(reports),
        "verified": adapters,
        "evaluation": comparison,
        "commands": commands,
        "failures": failures,
    }
    (out / "verify.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: result[k] for k in ("versions", "verified", "failures")}, indent=2))
    return 1 if failures else 0


def report(artifacts: Path, out: Path) -> int:
    version, tag, index = os.environ["VERSION"], os.environ.get("TAG", ""), os.environ["INDEX"]
    dist, checked = artifacts / "dist", artifacts / "corpus-verify"
    sums = dict(line.split()[::-1] for line in (dist / "SHA256SUMS").read_text().splitlines())
    wheel, sdist = f"{STEM}-{version}-py3-none-any.whl", f"{STEM}-{version}.tar.gz"
    if sorted(sums) != sorted((wheel, sdist)):
        raise SystemExit(f"SHA256SUMS lists {sorted(sums)}, not {wheel} and {sdist}")
    for name in (wheel, sdist):
        if _sha256(dist / name) != sums[name]:
            raise SystemExit(f"{name} does not match SHA256SUMS")
    verified = _load(checked / "verify.json")
    if verified["wheel"] != {"wheel": wheel, "sha256": sums[wheel]}:
        raise SystemExit(f"verify checked {verified['wheel']}, not the built {wheel}")
    if verified["failures"] or any(c["exit"] for c in verified["commands"]):
        raise SystemExit(f"verify failed: {verified['failures']}")
    if verified["versions"][DIST] != version:
        raise SystemExit(f"verify ran {DIST} {verified['versions'][DIST]}, not {version}")
    append_only = _load(checked / "append-only.json")
    if append_only["violations"]:
        raise SystemExit(f"the append-only check failed: {append_only['violations']}")
    tarballs = sorted(checked.glob("corpus-reports-*.tar.gz"))
    if len(tarballs) != 1:
        raise SystemExit(f"expected one reports tarball, found {tarballs}")
    files = {wheel: dist / wheel, sdist: dist / sdist, tarballs[0].name: tarballs[0]}
    files |= {f"verify-{n}": checked / n for n in (*VERIFY_FILES, "freeze-check.txt")}
    for name, path in files.items():
        if not path.is_file():
            raise SystemExit(f"missing {name} ({path})")
    server, repo, run_id = (
        os.environ.get(k, "") for k in ("GITHUB_SERVER_URL", "GITHUB_REPOSITORY", "GITHUB_RUN_ID")
    )
    result = {
        "distribution": DIST,
        "tag": tag,
        "commit": os.environ.get("GITHUB_SHA", ""),
        "version": version,
        "corpus_version": append_only["corpus_version"],
        "index": index,
        "run": f"{server}/{repo}/actions/runs/{run_id}" if run_id else "",
        "artifacts": {n: sums[n] for n in (wheel, sdist)},
        "files": {name: _sha256(path) for name, path in sorted(files.items())},
        "verified": {
            "python": verified["python"],
            "versions": verified["versions"],
            "reports": verified["verified"],
            "append_only": append_only,
        },
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "release-report.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: result[k] for k in ("tag", "version", "index", "files")}, indent=2))
    return 0


def installed(report_path: Path, published_path: Path, verify_path: Path) -> int:
    report_data = _load(report_path)
    published, verified = _load(published_path), _load(verify_path)
    if (
        published["version"] != report_data["version"]
        or published["files"] != report_data["artifacts"]
    ):
        raise SystemExit(
            f"the index's files {published} are not the report's {report_data['artifacts']}"
        )
    if verified["versions"][DIST] != report_data["version"]:
        raise SystemExit(
            f"installed {DIST} {verified['versions'][DIST]}, not {report_data['version']}"
        )
    if verified["failures"] or any(c["exit"] for c in verified["commands"]):
        raise SystemExit(f"the installed release failed: {verified['failures']}")
    report_data["installed_from_index"] = {
        "index": published["index"],
        "index_files": published["files"],
        "python": verified["python"],
        "versions": verified["versions"],
        "verified": verified["verified"],
        "evaluation": verified["evaluation"],
    }
    report_path.write_text(json.dumps(report_data, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report_data["installed_from_index"], indent=2))
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("verify")
    p.add_argument("python")
    p.add_argument("reports", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--wheel", type=Path)
    p.add_argument("--evaluation", help="also run this adapter on the evaluation split")
    p = commands.add_parser("report")
    p.add_argument("artifacts", type=Path)
    p.add_argument("out", type=Path)
    p = commands.add_parser("installed")
    p.add_argument("report", type=Path)
    p.add_argument("published", type=Path)
    p.add_argument("verify", type=Path)
    args = parser.parse_args(argv)
    if args.command == "verify":
        return verify(args.python, args.reports.resolve(), args.out, args.wheel, args.evaluation)
    if args.command == "report":
        return report(args.artifacts, args.out)
    return installed(args.report, args.published, args.verify)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

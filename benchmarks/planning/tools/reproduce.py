"""Reproduce a planning-corpus release from its bundle (ssrobot#262).

A release bundle, ``ssrobot-planning-corpus-X.Y.Z.tar.gz`` on the GitHub Release, holds
the corpus wheel, ``requirements.txt`` (every dependency pinned, with its hashes, as the
release resolved them from PyPI), the reference reports, ``MANIFEST.sha256``, and this
script. From the extracted bundle, with Python 3.11 to 3.13::

    python3 reproduce.py                  # everything below
    python3 reproduce.py --verify-only    # only the first three steps and verify

1. Every bundled file must match ``MANIFEST.sha256``.
2. A new virtual environment, ``--env`` (default ``env/``), gets ``requirements.txt`` with
   ``pip install --require-hashes`` and then the bundled wheel without dependencies, so
   nothing is installed that the release did not pin.
3. ``python -m ssrobot_planning_corpus verify`` judges every reference report's stored
   results again with the corpus's own oracle.
4. Unless ``--verify-only``: sscbirrt's evaluation split is planned twice, the two runs
   must be the same bytes but for ``environment.json``, the first must verify, and its
   records and summary must be the reference report's for those problems; the planted
   matrix must give the reference ``planted.json``; and ``crosscheck`` must agree.

Writes ``--out`` (default ``reproduced/``): ``verify.json`` with the Python, the
installed versions and every result, ``commands.txt``, and ``environment.txt`` (``pip
freeze``). Exits non-zero unless everything passed. Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shlex
import subprocess
import sys
import venv
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
STEM = "ssrobot_planning_corpus"
DIST = "ssrobot-planning-corpus"
EVALUATION = "sscbirrt"
VERSIONS = (DIST, "ssrobot", "mujoco", "sscbirrt", "ssik", "sstsr", "ssompl", "ompl", "numpy")
HEADER = (
    "schema",
    "schema_version",
    "corpus",
    "corpus_manifest_sha256",
    "adapter",
    "planner",
    "processor",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree(root: Path) -> dict[str, bytes]:
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name != "environment.json"
    }


def check_manifest(bundle: Path) -> list[str]:
    """Every file ``MANIFEST.sha256`` lists, with its sha256, and no other."""
    listed = {}
    for line in (bundle / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        listed[name] = digest
    present = {
        p.relative_to(bundle).as_posix()
        for p in bundle.rglob("*")
        if p.is_file() and p.name != "MANIFEST.sha256"
    }
    problems = [f"{name} is missing" for name in sorted(set(listed) - present)]
    problems += [
        f"{name} does not match MANIFEST.sha256"
        for name in sorted(set(listed) & present)
        if _sha256(bundle / name) != listed[name]
    ]
    return problems


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--verify-only", action="store_true", help="skip the replanning")
    parser.add_argument("--env", type=Path, default=Path("env"), help="a new environment")
    parser.add_argument("--out", type=Path, default=Path("reproduced"), help="a new directory")
    args = parser.parse_args(argv)
    bundle, out, env = HERE, args.out.resolve(), args.env.resolve()
    reports = bundle / "reports"
    out.mkdir(parents=True)
    commands: list[dict[str, Any]] = []
    log = (out / "commands.txt").open("w", encoding="utf-8")

    def run(*argv: str, cwd: Path | None = None) -> int:
        print(f"$ {shlex.join(argv)}", flush=True)
        code = subprocess.run(argv, check=False, cwd=cwd).returncode
        commands.append({"argv": list(argv), "exit": code})
        log.write(f"{shlex.join(argv)}\n# exit {code}\n")
        log.flush()
        return code

    failures = check_manifest(bundle)
    if failures:
        log.close()
        print("\n".join(failures))
        return 1
    wheels = sorted(bundle.glob(f"{STEM}-*.whl"))
    if len(wheels) != 1:
        raise SystemExit(f"expected one corpus wheel in the bundle, found {wheels}")
    venv.EnvBuilder(with_pip=True, clear=False).create(env)
    python = str(env / "bin" / "python")
    pip = (python, "-m", "pip", "install", "--no-cache-dir", "--disable-pip-version-check")
    if run(
        *pip, "--require-hashes", "--only-binary", ":all:", "-r", str(bundle / "requirements.txt")
    ):
        failures.append("requirements.txt did not install")
    elif run(*pip, "--no-deps", str(wheels[0])):
        failures.append("the corpus wheel did not install")
    if failures:
        log.close()
        print("\n".join(failures))
        return 1
    freeze = subprocess.run(
        [python, "-m", "pip", "freeze", "--all"], check=True, capture_output=True, text=True
    ).stdout
    (out / "environment.txt").write_text(freeze, encoding="utf-8")
    probe = (
        "import importlib.metadata as m, json\n"
        f"names = {list(VERSIONS)!r}\n"
        "def v(n):\n"
        "    try:\n"
        "        return m.version(n)\n"
        "    except m.PackageNotFoundError:\n"
        "        return None\n"
        "print(json.dumps({n: v(n) for n in names}))\n"
    )
    versions = json.loads(
        subprocess.run([python, "-P", "-c", probe], check=True, capture_output=True).stdout
    )
    corpus = (python, "-P", "-m", STEM)
    adapters = sorted(p.parent.name for p in reports.glob("*/semantic.json"))
    if not adapters:
        raise SystemExit(f"{reports} holds no reference report")
    failures += [
        f"{a}'s reference report does not verify"
        for a in adapters
        if run(*corpus, "verify", str(reports / a))
    ]
    evaluation: dict[str, Any] | None = None
    planted: bool | None = None
    if not args.verify_only:
        reference = json.loads((reports / EVALUATION / "semantic.json").read_text())
        runs = [out / "evaluation-1", out / "evaluation-2"]
        for target in runs:
            split = ("--adapter", EVALUATION, "--split", "evaluation")
            if run(*corpus, "run", *split, "--out", str(target)):
                failures.append(f"{EVALUATION} evaluation run")
        evaluation = {"adapter": EVALUATION, "split": "evaluation"}
        if all(r.is_dir() for r in runs):
            if _tree(runs[0]) != _tree(runs[1]):
                failures.append(f"two {EVALUATION} evaluation runs differ")
            if run(*corpus, "verify", str(runs[0])):
                failures.append(f"the {EVALUATION} evaluation run does not verify")
            mine = json.loads((runs[0] / "semantic.json").read_text())
            problems = sorted(mine["summary"])
            theirs = [r for r in reference["records"] if r["problem"] in problems]
            header = {k: mine[k] == reference[k] for k in HEADER}
            evaluation |= {
                "problems": problems,
                "records": len(mine["records"]),
                "header": header,
                "adapter_distribution": mine["adapter_distribution"],
                "records_match": mine["records"] == theirs,
                "summary_match": mine["summary"] == {p: reference["summary"][p] for p in problems},
            }
            if not (
                problems
                and all(header.values())
                and evaluation["records_match"]
                and evaluation["summary_match"]
            ):
                failures.append(f"the {EVALUATION} evaluation run is not the reference report's")
        if run(*corpus, "planted", "--out", str(out / "planted")):
            failures.append("the planted matrix")
        else:
            planted = (out / "planted" / "planted.json").read_bytes() == (
                reports / "planted.json"
            ).read_bytes()
            if not planted:
                failures.append("the planted matrix is not the reference planted.json")
        if run(*corpus, "crosscheck"):
            failures.append("the crosscheck")
    log.close()
    result = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "versions": versions,
        "wheel": {"wheel": wheels[0].name, "sha256": _sha256(wheels[0])},
        "requirements_sha256": _sha256(bundle / "requirements.txt"),
        "verified": adapters,
        "evaluation": evaluation,
        "planted_match": planted,
        "verify_only": args.verify_only,
        "commands": commands,
        "failures": failures,
    }
    (out / "verify.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: result[k] for k in ("versions", "verified", "failures")}, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

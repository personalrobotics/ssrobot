"""Build the planning corpus's release bundle, and its release report (corpus-release.yml).

Usage:
  python scripts/release/corpus.py bundle WHEEL OUT_DIR
  python scripts/release/corpus.py report ARTIFACTS_DIR OUT_DIR

``bundle`` assembles ``ssrobot-planning-corpus-<version>/`` from WHEEL (the corpus wheel
built from this checkout) and writes it to OUT_DIR as a deterministic
``ssrobot-planning-corpus-<version>.tar.gz`` (sorted entries, no owners, mtime 0) with
``SHA256SUMS``. The bundle holds:

- the wheel;
- ``requirements.txt``: the corpus's dependencies and its ``ssompl`` extra, resolved
  from PyPI alone by ``uv pip compile --universal --generate-hashes`` for Python 3.11 to
  3.13, constrained to the versions ssrobot's own ``uv.lock`` verifies;
- ``reports/``: ``benchmarks/planning/reports/<corpus version>/``, the reference reports;
- ``reproduce.py`` (``benchmarks/planning/tools/reproduce.py``), which installs the
  requirements by hash and the wheel into a new environment and checks every report;
- ``README.md``, and ``MANIFEST.sha256``, every other file's sha256.

``report`` reads the guard's VERSION and TAG from the environment and the release run's
artifacts, one directory each: ``bundle`` (the tarball and its SHA256SUMS),
``reproduce`` (``reproduce.py``'s output from the extracted bundle, the full run) and
``checks`` (``freeze.py --check``'s output and ``append_only.py``'s JSON). It requires
the tarball to match SHA256SUMS, the full reproduction to have passed on this version's
wheel, and both checks to have passed, and writes OUT_DIR/release-report.json with the
sha256 of every file the release carries. Standard library only, but ``bundle`` runs
``uv``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "benchmarks" / "planning"
DIST = "ssrobot-planning-corpus"
STEM = "ssrobot_planning_corpus"
INDEX = "https://pypi.org/simple"
README = """\
# ssrobot-planning-corpus {version}

Frozen planning problems for ssrobot planner adapters, an oracle independent of every
adapter's validator, and the reference reports of ssrobot's adapters on them
(personalrobotics/ssrobot, `benchmarks/planning/`, tag `corpus-v{version}`).

- `{wheel}`: the corpus (problems, frozen worlds, oracle) and its
  `python -m ssrobot_planning_corpus` command: `run`, `verify`, `check`, `planted`,
  `crosscheck`.
- `requirements.txt`: every dependency, pinned with its hashes, from PyPI.
- `reports/`: the reference reports, and the script and log that generated them.
- `reproduce.py`: installs `requirements.txt` by hash and the wheel into a new
  environment, verifies every report, plans sscbirrt's evaluation split twice and
  compares it with the reference, and runs the planted matrix and the crosscheck.
- `MANIFEST.sha256`: every other file's sha256.

With Python 3.11 to 3.13 on Linux x86-64, the platform the release verified:

```sh
sha256sum -c SHA256SUMS                     # beside the tarball, from the GitHub Release
tar -xzf ssrobot-planning-corpus-{version}.tar.gz
cd ssrobot-planning-corpus-{version}
python3 reproduce.py                        # or --verify-only, which plans nothing
```

`reproduce.py` writes `reproduced/verify.json`, the commands it ran, and the
environment's `pip freeze`, and exits non-zero unless every check passed. To run an
adapter of your own, install it into the same environment and see the corpus README:
`python -m ssrobot_planning_corpus run --adapter module:factory --out DIR`.
"""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path) -> Any:
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _requirements(work: Path) -> str:
    """The corpus's dependencies, pinned with hashes, from PyPI, as ssrobot's lock has them."""
    project = tomllib.loads((CORPUS / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    wanted = [*project["dependencies"], *project["optional-dependencies"]["ssompl"]]
    (work / "requirements.in").write_text("\n".join(wanted) + "\n", encoding="utf-8")
    constraints = subprocess.run(
        ["uv", "export", "--frozen", "--all-extras", "--no-emit-project", "--no-hashes"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    (work / "constraints.txt").write_text(constraints, encoding="utf-8")
    return subprocess.run(
        [
            "uv",
            "pip",
            "compile",
            "--quiet",
            "--universal",
            "--python-version",
            "3.11",
            "--generate-hashes",
            "--no-header",
            "--index-url",
            INDEX,
            "--constraints",
            "constraints.txt",
            "requirements.in",
        ],
        cwd=work,  # so the annotations name the files, not the temporary directory
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def _tar(tree: Path, out: Path) -> None:
    """``tree`` as a gzipped tarball whose bytes depend only on the files."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for path in [tree, *sorted(tree.rglob("*"))]:
            info = tar.gettarinfo(str(path), arcname=path.relative_to(tree.parent).as_posix())
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mtime = 0
            info.mode = 0o755 if path.is_dir() or path.name == "reproduce.py" else 0o644
            if path.is_file():
                with path.open("rb") as handle:
                    tar.addfile(info, handle)
            else:
                tar.addfile(info)
    with out.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        gz.write(buffer.getvalue())


def bundle(wheel: Path, out: Path) -> int:
    parts = wheel.name.split("-")
    if parts[0] != STEM or len(parts) != 5:
        raise SystemExit(f"{wheel.name} is not a {STEM} wheel")
    version = parts[1]
    corpus = json.loads((CORPUS / STEM / "data" / "corpus.json").read_text())["version"]
    if corpus != version:
        raise SystemExit(f"the wheel is {version}, the corpus {corpus}")
    name = f"{DIST}-{version}"
    out.mkdir(parents=True, exist_ok=True)
    tarball = out / f"{name}.tar.gz"
    with tempfile.TemporaryDirectory() as tmp:
        work, tree = Path(tmp), Path(tmp) / name
        tree.mkdir()
        shutil.copy2(wheel, tree / wheel.name)
        shutil.copy2(CORPUS / "tools" / "reproduce.py", tree / "reproduce.py")
        shutil.copytree(CORPUS / "reports" / corpus, tree / "reports")
        (tree / "requirements.txt").write_text(_requirements(work), encoding="utf-8")
        (tree / "README.md").write_text(
            README.format(version=version, wheel=wheel.name), encoding="utf-8"
        )
        listed = sorted(p for p in tree.rglob("*") if p.is_file())
        (tree / "MANIFEST.sha256").write_text(
            "".join(f"{_sha256(p)}  {p.relative_to(tree).as_posix()}\n" for p in listed),
            encoding="utf-8",
        )
        _tar(tree, tarball)
    (out / "SHA256SUMS").write_text(f"{_sha256(tarball)}  {tarball.name}\n", encoding="utf-8")
    print(f"wrote {tarball} ({tarball.stat().st_size} bytes), sha256 {_sha256(tarball)}")
    return 0


def report(artifacts: Path, out: Path) -> int:
    version, tag = os.environ["VERSION"], os.environ.get("TAG", "")
    built, reproduced, checks = (artifacts / d for d in ("bundle", "reproduce", "checks"))
    name = f"{DIST}-{version}.tar.gz"
    sums = dict(line.split()[::-1] for line in (built / "SHA256SUMS").read_text().splitlines())
    if list(sums) != [name] or _sha256(built / name) != sums[name]:
        raise SystemExit(f"SHA256SUMS {sums} is not {name}'s")
    verified = _load(reproduced / "verify.json")
    if verified["failures"] or any(c["exit"] for c in verified["commands"]):
        raise SystemExit(f"the reproduction failed: {verified['failures']}")
    if verified["verify_only"] or not verified["evaluation"] or not verified["planted_match"]:
        raise SystemExit("the reproduction was not the full one")
    if verified["versions"][DIST] != version:
        raise SystemExit(f"reproduced {DIST} {verified['versions'][DIST]}, not {version}")
    append_only = _load(checks / "append-only.json")
    if append_only["violations"]:
        raise SystemExit(f"the append-only check failed: {append_only['violations']}")
    files = {
        name: built / name,
        "reproduce-verify.json": reproduced / "verify.json",
        "reproduce-commands.txt": reproduced / "commands.txt",
        "reproduce-environment.txt": reproduced / "environment.txt",
        "freeze-check.txt": checks / "freeze-check.txt",
        "append-only.json": checks / "append-only.json",
    }
    for label, path in files.items():
        if not path.is_file():
            raise SystemExit(f"missing {label} ({path})")
    server, repo, run_id = (
        os.environ.get(k, "") for k in ("GITHUB_SERVER_URL", "GITHUB_REPOSITORY", "GITHUB_RUN_ID")
    )
    kept = ("python", "platform", "versions", "wheel", "requirements_sha256", "verified")
    result = {
        "distribution": DIST,
        "tag": tag,
        "commit": os.environ.get("GITHUB_SHA", ""),
        "version": version,
        "corpus_version": append_only["corpus_version"],
        "run": f"{server}/{repo}/actions/runs/{run_id}" if run_id else "",
        "bundle": {name: sums[name]},
        "files": {label: _sha256(path) for label, path in sorted(files.items())},
        "reproduced": {
            **{k: verified[k] for k in kept},
            "evaluation": verified["evaluation"],
            "planted_match": verified["planted_match"],
        },
        "append_only": append_only,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "release-report.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: result[k] for k in ("tag", "version", "bundle")}, indent=2))
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("bundle")
    p.add_argument("wheel", type=Path)
    p.add_argument("out", type=Path)
    p = commands.add_parser("report")
    p.add_argument("artifacts", type=Path)
    p.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    if args.command == "bundle":
        return bundle(args.wheel.resolve(), args.out)
    return report(args.artifacts, args.out)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

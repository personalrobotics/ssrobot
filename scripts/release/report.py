"""The release report: what a release run verified, and exactly what it will upload (#34).

Usage: python scripts/release/report.py ARTIFACTS_DIR OUT_JSON

ARTIFACTS_DIR holds the run's artifacts, one directory each (as actions/download-artifact
writes them). Reads VERSION, TAG, and INDEX (the guard's decision) and GitHub's run
variables from the environment. Refuses unless every check that installed ssrobot
installed the wheel that will be uploaded, the sdist check installed the sdist that will
be uploaded, and each check reported. The report names the artifacts and their hashes,
the versions each stack installed, the schema files, the declared compatibility, the
conformance checks that do not apply, the downstream and reference-robot results, and
the known limitations from CHANGELOG.md. Standard library only.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tomllib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
INDEX_URLS = {
    "testpypi": "https://test.pypi.org/project/ssrobot/",
    "pypi": "https://pypi.org/project/ssrobot/",
}


def _load(path: Path) -> Any:
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    return json.loads(path.read_text())


def _same(where: str, got: object, expected: dict[str, str]) -> None:
    if got != expected:
        raise SystemExit(f"{where} checked {got}, not {expected}")


def _limitations(version: str) -> list[str]:
    """The bullets under the version's "Known limitations" in CHANGELOG.md."""
    base = re.sub(r"(rc|\.dev)\d+$", "", version)
    text = (ROOT / "CHANGELOG.md").read_text()
    section = re.search(rf"^## {re.escape(base)} — .*?$(.*?)(?=^## |\Z)", text, re.M | re.S)
    if section is None:
        raise SystemExit(f"CHANGELOG.md has no section for {base}")
    known = re.search(r"^### Known limitations$(.*?)(?=^#|\Z)", section.group(1), re.M | re.S)
    if known is None:
        raise SystemExit(f"CHANGELOG.md's {base} section names no known limitations")
    items = re.split(r"^- ", known.group(1).strip(), flags=re.M)
    return [" ".join(item.split()) for item in items if item.strip()]


def main(artifacts_dir: str, out: str) -> None:
    root = Path(artifacts_dir)
    version, tag, index = os.environ["VERSION"], os.environ.get("TAG", ""), os.environ["INDEX"]
    sums = dict(
        line.split()[::-1] for line in (root / "dist" / "SHA256SUMS").read_text().splitlines()
    )
    wheel, sdist = f"ssrobot-{version}-py3-none-any.whl", f"ssrobot-{version}.tar.gz"
    for name in (wheel, sdist):
        if hashlib.sha256((root / "dist" / name).read_bytes()).hexdigest() != sums.get(name):
            raise SystemExit(f"{name} does not match SHA256SUMS")
    the_wheel = {"wheel": wheel, "sha256": sums[wheel]}

    installed = _load(root / "installed-conformance" / "installed-wheel.json")
    _same("the installed job", installed, the_wheel)
    not_applicable: dict[str, list[dict[str, str]]] = {}
    for run in ("replay", "replay_external"):
        checks = _load(root / "installed-conformance" / run / "conformance-report.json")["checks"]
        if any(c["outcome"] not in ("passed", "not_applicable") for c in checks):
            raise SystemExit(f"the installed {run} conformance run has a check that did not pass")
        not_applicable[run] = [
            {"name": c["name"], "detail": c["detail"]}
            for c in checks
            if c["outcome"] == "not_applicable"
        ]

    stacks = {}
    for name in ("minimum", "newest"):
        stack = _load(root / f"stack-{name}" / f"stack-{name}.json")
        _same(f"the {name} stack", stack["wheels"]["ssrobot"], the_wheel)
        stacks[name] = {
            "python": stack["python"],
            "platform": stack["platform"],
            "installed": {n: d["version"] for n, d in stack["distributions"].items()},
            "checks": stack["checks"],
        }

    downstream_dir = root / "downstream-ssgrasping" / "artifacts" / "downstream"
    downstream = _load(downstream_dir / "downstream-ssgrasping.json")
    _same("the ssgrasping downstream check", downstream["wheels"]["ssrobot"], the_wheel)

    references = _load(root / "reference-robots" / "references.json")
    _same(
        "the reference-robot check",
        _load(root / "reference-robots" / "installed-wheel.json"),
        the_wheel,
    )
    failed = [
        f"{r['name']}: {c['name']}"
        for r in references["robots"]
        for c in r["checks"]
        if not c["passed"]
    ]
    if failed:
        raise SystemExit(f"reference-robot checks failed: {failed}")

    sdist_check = _load(root / "sdist-check" / "sdist.json")
    _same("the sdist check", sdist_check["sdist"], {"sdist": sdist, "sha256": sums[sdist]})
    resolution = _load(root / "resolve" / "resolve.json")
    _same("the resolution check", resolution["wheel"], the_wheel)
    readme = _load(root / "readme" / "readme.json")
    if readme["failures"]:
        raise SystemExit(f"the README as PyPI shows it has failures: {readme['failures']}")

    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    stack_toml = tomllib.loads((ROOT / "stack" / "stack.toml").read_text())
    server, repo, run = (
        os.environ.get(k, "") for k in ("GITHUB_SERVER_URL", "GITHUB_REPOSITORY", "GITHUB_RUN_ID")
    )
    report = {
        "tag": tag,
        "commit": os.environ.get("GITHUB_SHA", ""),
        "version": version,
        "run": f"{server}/{repo}/actions/runs/{run}" if run else "",
        "artifacts": {name: sums[name] for name in (wheel, sdist)},
        "compatibility": {
            "requires_python": project["requires-python"],
            "dependencies": project["dependencies"],
            "extras": project["optional-dependencies"],
            "verified_platform": stack_toml["platform"],
            "stacks": {
                s["name"]: {"python": s["python"], "resolution": s["resolution"]}
                for s in stack_toml["stacks"]
            },
            "resolved": resolution["resolved"],
        },
        "schemas": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT / "schemas").glob("*.json"))
        },
        "checks": {
            "installed": {"wheel": installed, "conformance_not_applicable": not_applicable},
            "stacks": stacks,
            "downstream": {
                "ssgrasping": {
                    "commit": (downstream_dir / "ssgrasping-commit.txt").read_text().strip(),
                    "wheel": downstream["wheels"]["ssgrasping"],
                    "checks": downstream["checks"],
                }
            },
            "reference_robots": [
                {
                    "name": r["name"],
                    "commit": r["commit"],
                    "wheel_sha256": r["wheel_sha256"],
                    "checks": len(r["checks"]),
                }
                for r in references["robots"]
            ],
            "sdist": sdist_check,
            "readme": {"images": len(readme["images"]), "links": len(readme["links"])},
        },
        "known_limitations": _limitations(version),
        "index": index,
        "index_url": INDEX_URLS[index] + f"{version}/" if index in INDEX_URLS else "",
    }
    Path(out).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: report[k] for k in ("tag", "version", "index", "artifacts")}, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])

"""Decide whether, and where, a release run may publish; refuse a mismatched release.

Usage: python3 scripts/release/guard.py REF EVENT [PUBLISH_TESTPYPI] [--name NAME]
       [--pyproject PATH] [--changelog PATH] [--tag-prefix PREFIX]

REF is the ref the run is for (``refs/tags/v1.0.0rc1``, or a branch for a manual run),
EVENT the GitHub event (``push`` or ``workflow_dispatch``), PUBLISH_TESTPYPI ``true`` when
a manual run asked for TestPyPI. Prints ``version=``, ``tag=``, and ``index=`` lines (for
$GITHUB_OUTPUT); ``index`` is ``testpypi``, ``pypi``, or ``none`` (build and verify only).
The options name the distribution, its pyproject.toml and CHANGELOG.md (relative to the
repository root), and its tags' prefix; their defaults are ssrobot's own (``ssrobot``,
``pyproject.toml``, ``CHANGELOG.md``, ``v``). The planning corpus's release passes
``--name ssrobot-planning-corpus --pyproject benchmarks/planning/pyproject.toml
--changelog benchmarks/planning/CHANGELOG.md --tag-prefix corpus-v``.

A tag must be annotated, be the prefix plus the package's version exactly (``vX.Y.Z``
or ``vX.Y.ZrcN`` for ssrobot), and name a version the index does not have. A release
candidate goes to TestPyPI only; a release goes to PyPI only, from a commit on main,
with its dated CHANGELOG section. A manual run may publish only a pre-release (``rcN`` or
``.devN``), and only to TestPyPI. Standard library only.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tomllib
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INDEXES = {"testpypi": "https://test.pypi.org", "pypi": "https://pypi.org"}


@dataclass(frozen=True)
class Distribution:
    """What is released: the distribution's name on the index, its pyproject.toml and
    CHANGELOG.md relative to the repository root, and its tags' prefix."""

    name: str = "ssrobot"
    pyproject: str = "pyproject.toml"
    changelog: str = "CHANGELOG.md"
    tag_prefix: str = "v"


SSROBOT = Distribution()


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def _published(index: str, name: str, version: str) -> bool:
    url = f"{INDEXES[index]}/pypi/{name}/{version}/json"
    try:
        with urllib.request.urlopen(url, timeout=30):
            return True
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False
        raise SystemExit(f"cannot tell whether {index} has {name} {version}: HTTP {e.code}") from e


def decide(
    ref: str, event: str, publish_testpypi: bool, dist: Distribution = SSROBOT
) -> dict[str, str]:
    name, prefix = dist.name, dist.tag_prefix
    version = tomllib.loads((ROOT / dist.pyproject).read_text())["project"]["version"]
    if not ref.startswith("refs/tags/"):
        if event != "workflow_dispatch":
            raise SystemExit(f"a release runs for a tag or a manual run, not {event} on {ref}")
        index = "testpypi" if publish_testpypi else "none"
        if index == "testpypi" and not re.search(r"(rc|\.dev)\d+$", version):
            raise SystemExit(
                f"a manual run publishes only a pre-release to TestPyPI, not {version}"
            )
        if index == "testpypi" and _published(index, name, version):
            raise SystemExit(f"TestPyPI already has {name} {version}; bump the version")
        return {"version": version, "tag": "", "index": index}

    tag = ref.removeprefix("refs/tags/")
    match = re.match(rf"^{re.escape(prefix)}(\d+\.\d+\.\d+)(rc\d+)?$", tag)
    if match is None:
        raise SystemExit(f"tag {tag} is not {prefix}X.Y.Z or {prefix}X.Y.ZrcN")
    if tag != f"{prefix}{version}":
        raise SystemExit(f"tag {tag} does not match the package's version {version}")
    if _git("cat-file", "-t", f"refs/tags/{tag}") != "tag":
        raise SystemExit(f"tag {tag} is not annotated; tag with git tag -a")
    index = "testpypi" if match.group(2) else "pypi"
    if index == "pypi":
        commit = _git("rev-list", "-n", "1", f"refs/tags/{tag}")
        if subprocess.run(
            ["git", "merge-base", "--is-ancestor", commit, "origin/main"], cwd=ROOT
        ).returncode:
            raise SystemExit(f"tag {tag} is not on main")
        section = rf"^## {re.escape(version)} — \d{{4}}-\d{{2}}-\d{{2}}$"
        if not re.search(section, (ROOT / dist.changelog).read_text(), re.M):
            raise SystemExit(f"{dist.changelog} has no '## {version} — YYYY-MM-DD' section")
    if _published(index, name, version):
        raise SystemExit(f"{index} already has {name} {version}; versions cannot be replaced")
    return {"version": version, "tag": tag, "index": index}


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("ref")
    parser.add_argument("event")
    parser.add_argument("publish_testpypi", nargs="?", default="false")
    defaults = SSROBOT
    parser.add_argument("--name", default=defaults.name)
    parser.add_argument("--pyproject", default=defaults.pyproject)
    parser.add_argument("--changelog", default=defaults.changelog)
    parser.add_argument("--tag-prefix", default=defaults.tag_prefix)
    args = parser.parse_args(argv)
    dist = Distribution(args.name, args.pyproject, args.changelog, args.tag_prefix)
    for key, value in decide(args.ref, args.event, args.publish_testpypi == "true", dist).items():
        print(f"{key}={value}")


if __name__ == "__main__":
    main(sys.argv[1:])

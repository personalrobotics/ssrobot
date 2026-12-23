"""Check the corpus against its last release: evaluation problems are append-only.

Run from anywhere in the repository, with the ``corpus-v*`` tags fetched (CI fetches
them first; a clone without them looks like the bootstrap)::

    python benchmarks/planning/tools/append_only.py [--out FILE]

The previous release is the ``corpus-v*`` tag with the greatest version below
``benchmarks/planning/pyproject.toml``'s, a release candidate below its release. Against it, by each
file's sha256 in the two ``corpus.json`` manifests:

- an evaluation problem of the previous release that is gone, or any of whose files
  differ, needs a breaking version: a new major number, or while the major number is 0,
  a new minor number;
- any other change to the corpus's files, a problem added or a world changed, needs a
  new minor number, as the README's versioning rule says.

A release that changes no corpus file may keep the corpus version, as a patch release
or a release candidate does. With no previous release this is the bootstrap, and it
passes. Either way ``corpus.json``'s version must be the distribution's without a
pre-release suffix: ``0.4.0rc1`` carries corpus ``0.4.0``. Prints the comparison,
writes it to FILE as JSON when given, and exits non-zero on a violation. Standard
library only.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
PYPROJECT = "benchmarks/planning/pyproject.toml"
DATA = "benchmarks/planning/ssrobot_planning_corpus/data"
TAG_PREFIX = "corpus-v"
_VERSION = re.compile(r"^(\d+)\.(\d+)\.(\d+)(?:(rc|\.dev)(\d+))?$")

Key = tuple[int, int, int, int, int]


def _key(version: str) -> Key:
    """An ordering of ``X.Y.Z``, ``X.Y.ZrcN`` and ``X.Y.Z.devN``: dev, then rc, then
    the release."""
    match = _VERSION.match(version)
    if match is None:
        raise SystemExit(f"{version} is not X.Y.Z, X.Y.ZrcN or X.Y.Z.devN")
    major, minor, patch, kind, n = match.groups()
    rank = {".dev": 0, "rc": 1, None: 2}[kind]
    return (int(major), int(minor), int(patch), rank, int(n or 0))


def _base(version: str) -> str:
    return re.sub(r"(rc|\.dev)\d+$", "", version)


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPO, check=True, capture_output=True, text=True
    ).stdout


def _files(manifest: dict[str, Any]) -> dict[str, str]:
    return {f["path"]: f["sha256"] for f in manifest["files"]}


def compare(out: Path | None) -> int:
    version = tomllib.loads((REPO / PYPROJECT).read_text())["project"]["version"]
    current = json.loads((REPO / DATA / "corpus.json").read_text())
    result: dict[str, Any] = {
        "distribution_version": version,
        "corpus_version": current["version"],
        "violations": [],
    }
    violations: list[str] = result["violations"]
    if current["version"] != _base(version):
        violations.append(
            f"corpus.json's version {current['version']} is not the distribution's "
            f"{version} without its pre-release suffix"
        )
    tags = {
        t: t.removeprefix(TAG_PREFIX)
        for t in _git("tag", "--list", f"{TAG_PREFIX}*").split()
        if _VERSION.match(t.removeprefix(TAG_PREFIX))
    }
    earlier = [t for t, v in tags.items() if _key(v) < _key(version)]
    if not earlier:
        result["previous"] = None
        print(f"no corpus-v* tag below {version}: this is the bootstrap, nothing to compare")
    else:
        tag = max(earlier, key=lambda t: _key(tags[t]))

        def show(path: str) -> Any:
            return json.loads(_git("show", f"refs/tags/{tag}:{DATA}/{path}"))

        previous = show("corpus.json")
        old, new = _files(previous), _files(current)
        evaluation = [
            p
            for p in previous["problems"]
            if show(f"problems/{p}/problem.json")["split"] == "evaluation"
        ]

        # A problem's world is named by its snapshot's identity, a hash of the world's
        # files, so a changed world changes the problem's own files too.
        def problem_files(files: dict[str, str], problem: str) -> dict[str, str]:
            return {k: v for k, v in files.items() if k.startswith(f"problems/{problem}/")}

        removed = [p for p in evaluation if p not in current["problems"]]
        edited = [
            p
            for p in evaluation
            if p not in removed and problem_files(old, p) != problem_files(new, p)
        ]
        changed = sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))
        before, after = _key(previous["version"]), _key(current["version"])
        result.update(
            previous={"tag": tag, "corpus_version": previous["version"]},
            evaluation_problems=evaluation,
            removed_evaluation=removed,
            edited_evaluation=edited,
            added_problems=sorted(set(current["problems"]) - set(previous["problems"])),
            changed_files=changed,
        )
        if removed or edited:
            breaking = after[0] > before[0] if before[0] else after[:2] > before[:2]
            if not breaking:
                violations.append(
                    f"evaluation problems removed {removed} or edited {edited} since {tag} "
                    f"(corpus {previous['version']}) need a new "
                    f"{'major' if before[0] else 'minor'} number, not corpus {current['version']}"
                )
        if changed and not after[:2] > before[:2]:
            violations.append(
                f"{len(changed)} corpus files changed since {tag} (corpus "
                f"{previous['version']}), such as {changed[:3]}; that needs a new minor "
                f"number, not corpus {current['version']}"
            )
        print(
            f"against {tag} (corpus {previous['version']}): {len(evaluation)} evaluation "
            f"problems, {len(removed)} removed, {len(edited)} edited; "
            f"{len(result['added_problems'])} problems added; {len(changed)} files changed"
        )
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for v in violations:
        print(f"violation: {v}")
    if violations:
        return 1
    print(f"corpus {current['version']}, distribution {version}: append-only holds")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, help="write the comparison here as JSON")
    return compare(parser.parse_args(argv).out)


if __name__ == "__main__":
    sys.exit(main())

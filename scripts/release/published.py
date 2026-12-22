"""After an upload: the index serves exactly the files the run verified.

Usage: python scripts/release/published.py INDEX VERSION DIST_DIR OUT_JSON [--project NAME]

INDEX is ``testpypi`` or ``pypi``; DIST_DIR holds the verified files and SHA256SUMS;
NAME is the project on the index, ``ssrobot`` by default (the planning corpus's is
``ssrobot-planning-corpus``), whose files are named with its normalized name. Waits,
a bounded time, for the index's JSON API to list the version with both files (a new
version can take minutes to appear), then requires each file's digest there, and the
sha256 of the wheel's bytes downloaded from the index, to equal SHA256SUMS. Standard
library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API = {"testpypi": "https://test.pypi.org/pypi", "pypi": "https://pypi.org/pypi"}
ATTEMPTS, PAUSE_S = 20, 30  # up to ten minutes


def _listing(index: str, project: str, version: str, names: set[str]) -> dict[str, dict[str, str]]:
    url = f"{API[index]}/{project}/{version}/json"
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                files = {f["filename"]: f for f in json.load(response)["urls"]}
            if names <= files.keys():
                return {
                    n: {"sha256": files[n]["digests"]["sha256"], "url": files[n]["url"]}
                    for n in names
                }
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
        print(
            f"{index} does not list {project} {version} with both files yet ({attempt}/{ATTEMPTS})",
            flush=True,
        )
        if attempt < ATTEMPTS:
            time.sleep(PAUSE_S)
    raise SystemExit(f"{index} did not list {project} {version} with {sorted(names)} in time")


def main(index: str, version: str, dist_dir: str, out: str, project: str = "ssrobot") -> None:
    dist = Path(dist_dir)
    sums = dict(line.split()[::-1] for line in (dist / "SHA256SUMS").read_text().splitlines())
    stem = re.sub(r"[-_.]+", "_", project).lower()  # the files' name (PEP 625, PEP 427)
    wheel, sdist = f"{stem}-{version}-py3-none-any.whl", f"{stem}-{version}.tar.gz"
    listed = _listing(index, project, version, {wheel, sdist})
    for name in (wheel, sdist):
        if listed[name]["sha256"] != sums[name]:
            raise SystemExit(
                f"{index} has {name} with sha256 {listed[name]['sha256']}, not {sums[name]}"
            )
    with urllib.request.urlopen(listed[wheel]["url"], timeout=60) as response:
        served = hashlib.sha256(response.read()).hexdigest()
    if served != sums[wheel]:
        raise SystemExit(f"{index} served {wheel} with sha256 {served}, not {sums[wheel]}")
    result = {
        "index": index,
        "version": version,
        "files": {n: listed[n]["sha256"] for n in (wheel, sdist)},
    }
    Path(out).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for positional in ("index", "version", "dist_dir", "out"):
        parser.add_argument(positional)
    parser.add_argument("--project", default="ssrobot")
    args = parser.parse_args(sys.argv[1:])
    main(args.index, args.version, args.dist_dir, args.out, args.project)

"""After publication: ssrobot installed from the index runs the first-motion demo.

Usage: python -I scripts/release/installed.py RELEASE_REPORT_JSON PUBLISHED_JSON OUT_DIR

Run with the interpreter of a fresh environment that installed ssrobot, with its
``mujoco`` and ``planning`` extras, from the index. Checks that the installed package is
the released version and that the index's files are the report's, runs
``python -m ssrobot.demo --out OUT_DIR/demo``, and adds the result, with PUBLISHED_JSON
(scripts/release/published.py: the index serves exactly the verified files), to the
release report. Standard library only.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from importlib.metadata import distribution
from pathlib import Path


def main(report_path: str, published_path: str, out_dir: str) -> None:
    report = json.loads(Path(report_path).read_text())
    published = json.loads(Path(published_path).read_text())
    if published["version"] != report["version"] or published["files"] != report["artifacts"]:
        raise SystemExit(
            f"the index's files {published} are not the report's {report['artifacts']}"
        )
    dist = distribution("ssrobot")
    if dist.version != report["version"]:
        raise SystemExit(f"installed ssrobot {dist.version}, not {report['version']}")
    demo = Path(out_dir) / "demo"
    run = subprocess.run(
        [sys.executable, "-P", "-m", "ssrobot.demo", "--out", str(demo)],
        capture_output=True,
        text=True,
        check=False,
    )
    print(run.stdout, run.stderr, sep="\n")
    if run.returncode:
        raise SystemExit(f"the demo exited {run.returncode} from the installed release")
    report["installed_from_index"] = {
        "index": os.environ.get("INDEX", report["index"]),
        "version": dist.version,
        "python": sys.version.split()[0],
        "extras": {
            d.metadata["Name"]: d.version
            for d in map(distribution, ("mujoco", "sscbirrt", "ssik", "sstsr"))
        },
        "demo": {"exit": run.returncode, "output": run.stdout.splitlines()},
        "index_files": published["files"],
    }
    Path(report_path).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["installed_from_index"], indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])

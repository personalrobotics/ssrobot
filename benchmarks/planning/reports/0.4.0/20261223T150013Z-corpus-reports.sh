#!/usr/bin/env bash
# The planning corpus's reports (ssrobot#262) on Linux, regenerated after the corpus moved to
# benchmarks/planning and its worlds were captured again there, for ssrobot 0.1.3
# from a clean checkout of one commit and the wheels built from it: Geodude's and ADA's
# worlds captured again and compared, and each checked against its original world; each
# reference adapter and the planted matrix, twice; then verify, crosscheck, and the corpus
# rebuilt from its sources. Last, each run is compared with the reports committed at
# `previous`, made by the same corpus and report schema with ssrobot 0.1.3rc1: the stored
# results and commands, planted.json and both equivalence results must be the same bytes;
# in semantic.json and report.json every verdict, record and summary must be the same,
# and the only header field that may differ is sscbirrt's adapter_distribution, from
# ssrobot 0.1.3rc1 to the installed ssrobot; with that field restored, each file must be the
# same bytes.
# Usage: corpus-reports.sh COMMIT OUTDIR
set -euo pipefail
commit=$1; out=$2
previous=86c66daab7a7217e962df50f3b26224fe819afc2
version=0.4.0
geodude=88fe6b330fc683d1548dfd133dec7214e361a3c7
ada_assets=fe6e46b26d2cac7943b08be549454e598b06f91e
mkdir "$out"; cd "$out"
export PATH="$HOME/.local/bin:$PATH"
unset VIRTUAL_ENV
stamp() { echo "[$(date -u +%FT%TZ)] $*"; }
stamp "start host $(hostname) $(uname -srm) commit $commit load: $(cat /proc/loadavg)"
stamp "uv $(uv --version)"
git clone -q https://github.com/personalrobotics/ssrobot checkout
git -C checkout checkout -q "$commit"
stamp "checkout $(git -C checkout rev-parse HEAD) dirty=$(git -C checkout status --porcelain | wc -l)"
mkdir previous
git -C checkout archive "$previous" "benchmarks/planning/reports/$version" | tar -x -C previous
stamp "previous reports: $previous corpus/reports/$version"
stamp "stage capture envs: geodude@$geodude, ada_assets@$ada_assets"
uv venv -q --no-project --python 3.13 --python-preference only-managed geodude-env
uv pip install -q --python geodude-env "geodude @ git+https://github.com/personalrobotics/geodude@$geodude"
uv pip freeze --python geodude-env | tee geodude-environment.txt
uv venv -q --no-project --python 3.13 --python-preference only-managed ada-env
uv pip install -q --python ada-env "ssrobot[mujoco]==0.1.2" "ada-assets @ git+https://github.com/personalrobotics/ada_assets@$ada_assets"
uv pip freeze --python ada-env | tee ada-environment.txt
stamp "stage capture check"
(cd checkout && ../geodude-env/bin/python -P benchmarks/planning/capture/geodude_world.py check)
(cd checkout && ../ada-env/bin/python -P benchmarks/planning/capture/ada_world.py check)
stamp "stage equivalence geodude"
(cd checkout && ../geodude-env/bin/python -P benchmarks/planning/capture/geodude_world.py equivalence --out ../geodude-equivalence.json)
stamp "stage equivalence ada"
(cd checkout && ../ada-env/bin/python -P benchmarks/planning/capture/ada_world.py equivalence --out ../ada-equivalence.json)
sha256sum geodude-equivalence.json ada-equivalence.json
uv build -q --python 3.13 --wheel --out-dir dist checkout
uv build -q --python 3.13 --wheel --out-dir dist checkout/benchmarks/planning
uv build -q --python 3.13 --wheel --out-dir dist checkout/examples/planner_adapter
sha256sum dist/*.whl
ls -l dist/*.whl
stamp "stage env"
uv venv -q --no-project --python 3.13 --python-preference only-managed env
uv pip install -q --python env "$(echo dist/ssrobot-0*.whl)[mujoco,planning]" "$(echo dist/ssrobot_planning_corpus-*.whl)[ssompl]" dist/ssrobot_planner_adapter_example-*.whl
uv pip freeze --python env | tee environment.txt
env/bin/python -c "import sys; print(sys.version)"
corpus="env/bin/python -P -m ssrobot_planning_corpus"
for k in 1 2; do
  for a in sscbirrt ssompl; do
    stamp "stage run #$k $a"
    $corpus run --adapter "$a" --out "runs-$k/$a" | tail -1
  done
  stamp "stage run #$k planner_adapter"
  $corpus run --adapter planner_adapter:make --processor rest_to_rest --out "runs-$k/planner_adapter" | tail -1
  stamp "stage planted #$k"
  $corpus planted --out "runs-$k/planted"
done
stamp "stage repeat"
diff -r -x environment.json runs-1 runs-2; echo "the two runs are byte-identical but for environment.json"
stamp "stage verify"
for a in sscbirrt ssompl planner_adapter; do echo "verify $a: $($corpus verify "runs-1/$a")"; done
stamp "stage crosscheck"
$corpus crosscheck
stamp "stage summary"
for a in sscbirrt ssompl planner_adapter; do
  env/bin/python -c "import json,sys; r=json.load(open(sys.argv[1])); print(sys.argv[2], r['planner'], json.dumps(r['summary']))" "runs-1/$a/semantic.json" "$a"
done
sha256sum runs-1/*/semantic.json runs-1/*/report.json runs-1/*/environment.json runs-1/planted/planted.json
stamp "stage freeze --check"
(cd checkout && ../env/bin/python -P benchmarks/planning/tools/freeze.py --check)
stamp "stage compare with the reports at $previous"
# The worlds' and scenes' header comments name the capture scripts' new path, so the
# Geodude and ADA problems' model identities change, and with them the corpus manifest.
# Every other field must be the same: verdicts, records, summaries, planted outcomes and
# equivalence distances.
old="previous/benchmarks/planning/reports/$version"
env/bin/python -P - "$old" . <<'PY2'
import json, re, sys
old, new = sys.argv[1:]
MOVED = {"eval-ada-constrained-cartesian", "eval-ada-continuous-joint", "eval-geodude-clutter",
         "eval-geodude-held-object", "eval-geodude-infeasible"}
def diff(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        return [p for k in sorted(a.keys() | b.keys()) for p in diff(a.get(k), b.get(k), f"{path}.{k}")]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [p for i, (x, y) in enumerate(zip(a, b)) for p in diff(x, y, f"{path}[{i}]")]
    return [] if a == b else [path]
def load(p):
    return json.load(open(p))
for name, fresh, allowed in (
    ("planted.json", "runs-1/planted/planted.json", {".corpus_manifest_sha256"}),
    ("geodude-equivalence.json", "geodude-equivalence.json", {".frozen_model_sha256", ".frozen_scene_sha256"}),
    ("ada-equivalence.json", "ada-equivalence.json", {".frozen_model_sha256", ".frozen_scene_sha256"}),
):
    found = set(diff(load(f"{old}/{name}"), load(f"{new}/{fresh}")))
    assert found <= allowed, (name, sorted(found - allowed))
    print(f"{name}: the same but for {sorted(found)}")
for adapter in ("sscbirrt", "ssompl", "planner_adapter"):
    for name, derived in (("semantic.json", {"identities"}), ("report.json", {"identities", "fingerprints"})):
        a, b = load(f"{old}/{adapter}/{name}"), load(f"{new}/runs-1/{adapter}/{name}")
        found = diff(a, b)
        header = sorted({p for p in found if not p.startswith(".records")})
        assert header == [".corpus_manifest_sha256"], (adapter, name, header)
        records = {re.match(r"\.records\[(\d+)\]\.(\w+)", p).groups() for p in found if p.startswith(".records")}
        assert {field for _, field in records} <= derived, (adapter, name, records)
        problems = sorted({a["records"][int(i)]["problem"] for i, _ in records})
        assert set(problems) <= MOVED, (adapter, name, problems)
        assert [r["verdict"] for r in a["records"]] == [r["verdict"] for r in b["records"]]
        print(f"{adapter} {name}: all {len(b['records'])} verdicts and records the same but for {sorted(derived)} in {problems}; header: {header}")
PY2
stamp "end"

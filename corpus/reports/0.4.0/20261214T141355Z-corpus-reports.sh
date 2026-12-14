#!/usr/bin/env bash
# The planning corpus's reports (ssrobot#262, #332) on Linux, from a clean checkout of one
# commit and the wheels built from it: Geodude's and ADA's worlds captured again and
# compared, and each checked against its original world; each reference adapter and the
# planted matrix, twice; then verify, crosscheck, and the corpus rebuilt from its sources.
# Last, each run is compared with the reports committed at `previous`, made by the same
# corpus with report schema 1: the stored results and commands, planted.json and both
# equivalence results must be the same bytes; every record's verdict must be the same,
# and semantic.json the same but for its header's schema_version; report.json's records
# the same but for the findings' pair fields, where schema 1's worst pair, unless the
# oracle now leaves it out as rigid, must be schema 2's closest environment or self pair
# at the same distance.
# Usage: corpus-reports.sh COMMIT OUTDIR
set -euo pipefail
commit=$1; out=$2
previous=7fd41171cbffadb1a1ed89a3c21f203ff738b47f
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
git -C checkout archive "$previous" "corpus/reports/$version" | tar -x -C previous
stamp "previous reports: $previous corpus/reports/$version"
stamp "stage capture envs: geodude@$geodude, ada_assets@$ada_assets"
uv venv -q --no-project --python 3.13 --python-preference only-managed geodude-env
uv pip install -q --python geodude-env "geodude @ git+https://github.com/personalrobotics/geodude@$geodude"
uv pip freeze --python geodude-env | tee geodude-environment.txt
uv venv -q --no-project --python 3.13 --python-preference only-managed ada-env
uv pip install -q --python ada-env "ssrobot[mujoco]==0.1.2" "ada-assets @ git+https://github.com/personalrobotics/ada_assets@$ada_assets"
uv pip freeze --python ada-env | tee ada-environment.txt
stamp "stage capture check"
(cd checkout && ../geodude-env/bin/python -P corpus/capture/geodude_world.py check)
(cd checkout && ../ada-env/bin/python -P corpus/capture/ada_world.py check)
stamp "stage equivalence geodude"
(cd checkout && ../geodude-env/bin/python -P corpus/capture/geodude_world.py equivalence --out ../geodude-equivalence.json)
stamp "stage equivalence ada"
(cd checkout && ../ada-env/bin/python -P corpus/capture/ada_world.py equivalence --out ../ada-equivalence.json)
sha256sum geodude-equivalence.json ada-equivalence.json
uv build -q --python 3.13 --wheel --out-dir dist checkout
uv build -q --python 3.13 --wheel --out-dir dist checkout/corpus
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
(cd checkout && ../env/bin/python -P corpus/tools/freeze.py --check)
stamp "stage compare with the reports at $previous"
old="previous/corpus/reports/$version"
cmp "$old/planted.json" runs-1/planted/planted.json; echo "planted.json: the same bytes"
cmp "$old/geodude-equivalence.json" geodude-equivalence.json; echo "geodude-equivalence.json: the same bytes"
cmp "$old/ada-equivalence.json" ada-equivalence.json; echo "ada-equivalence.json: the same bytes"
for a in sscbirrt ssompl planner_adapter; do
  diff -r "$old/$a/records" "runs-1/$a/records"; echo "$a records: the same bytes"
  env/bin/python -P - "$old/$a" "runs-1/$a" "$a" <<'PY'
import json, sys
from collections import Counter
from ssrobot_planning_corpus._corpus import read_corpus
from ssrobot_planning_corpus.oracle import oracle_for

old_dir, new_dir, adapter = sys.argv[1:]
load = lambda d, n: json.load(open(f"{d}/{n}"))
corpus = read_corpus()
kinds = {p: {q.name: q.environment for q in oracle_for(corpus.problem(p))._pairs} for p in corpus.problems}
OLD = ("worst_collision_pair", "worst_collision_distance_m", "worst_collision_margin_m")
NEW = ("environment_pair", "environment_distance_m", "self_pair", "self_distance_m")

a, b = load(old_dir, "semantic.json"), load(new_dir, "semantic.json")
assert [r["verdict"] for r in a["records"]] == [r["verdict"] for r in b["records"]], adapter
assert a["records"] == b["records"] and a["summary"] == b["summary"], adapter
header = sorted(k for k in a.keys() | b.keys() if k != "records" and a.get(k) != b.get(k))
assert header == ["schema_version"] and (a["schema_version"], b["schema_version"]) == (1, 2), header
print(f"{adapter} semantic.json: all {len(b['records'])} verdicts and records the same; header fields that differ: {header}")

a, b = load(old_dir, "report.json"), load(new_dir, "report.json")
header = sorted(k for k in a.keys() | b.keys() if k != "records" and a.get(k) != b.get(k))
assert header == ["schema_version"], header
assert len(a["records"]) == len(b["records"])
tally = Counter()
for x, y in zip(a["records"], b["records"], strict=True):
    assert x["verdict"] == y["verdict"], (adapter, x["problem"], x["seed"])
    for part in ("path", "trajectory", "command"):
        f, g = x["oracle"][part], y["oracle"][part]
        if f is None:
            assert g is None
            continue
        assert {k: v for k, v in f.items() if k not in OLD} == {k: v for k, v in g.items() if k not in NEW}
        pair, distance = f["worst_collision_pair"], f["worst_collision_distance_m"]
        kind = kinds[x["problem"]].get(pair)
        if kind is None:
            tally["schema 1's worst pair now left out as rigid"] += 1
            continue
        side = "environment" if kind else "self"
        assert g[f"{side}_distance_m"] == distance, (adapter, x["problem"], x["seed"], part, f, g)
        tally[f"schema 1's worst pair is the closest {side} pair" + ("" if g[f"{side}_pair"] == pair else ", tied with another")] += 1
    strip = lambda r: {k: v for k, v in r.items() if k != "oracle"}
    assert strip(x) == strip(y), (adapter, x["problem"], x["seed"])
print(f"{adapter} report.json: all {len(b['records'])} verdicts the same, records the same but for the pair fields; header fields that differ: {header}; findings: {dict(sorted(tally.items()))}")
PY
done
stamp "end"

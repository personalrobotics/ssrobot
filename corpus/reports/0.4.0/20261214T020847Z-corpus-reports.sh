#!/usr/bin/env bash
# The planning corpus's reports (ssrobot#262, #331) on Linux, from a clean checkout of one
# commit and the wheels built from it: Geodude's and ADA's worlds captured again and
# compared, and each checked against its original world; each reference adapter and the
# planted matrix, twice; then verify, crosscheck, and the corpus rebuilt from its sources.
# Last, each run is compared with the previous version's committed reports: every record
# but those of the problems named in `changed` must be the same, and its stored files the
# same bytes.
# Usage: corpus-reports.sh COMMIT OUTDIR
set -euo pipefail
commit=$1; out=$2
previous=0.3.0
changed=eval-geodude-held-object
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
diff -r -x environment.json runs-1 runs-2 && echo "the two runs are byte-identical but for environment.json"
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
stamp "stage compare with $previous, every problem but: $changed"
for a in sscbirrt ssompl planner_adapter; do
  diff -r $(for p in $changed; do echo "-x $p"; done) "checkout/corpus/reports/$previous/$a/records" "runs-1/$a/records"
  env/bin/python - "checkout/corpus/reports/$previous/$a" "runs-1/$a" "$a" $changed <<'PY'
import json, sys
old, new, adapter, changed = sys.argv[1], sys.argv[2], sys.argv[3], set(sys.argv[4:])
for name in ("semantic.json", "report.json"):
    a, b = (json.load(open(f"{d}/{name}")) for d in (old, new))
    keep = lambda r: [x for x in r["records"] if x["problem"] not in changed]
    assert keep(a) == keep(b), (adapter, name)
    assert {x["problem"] for x in b["records"]} - {x["problem"] for x in a["records"]} == set()
    header = sorted(k for k in a if k != "records" and a[k] != b[k])
    print(f"{adapter} {name}: {len(keep(b))} records the same; header fields that differ: {header}")
PY
done
stamp "end"

#!/usr/bin/env bash
# The planning corpus's reports (ssrobot#262) on Linux, regenerated for ssrobot 0.1.3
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
previous=a71deac7fa629992a02899b4ba9f91daa9a5df11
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
from importlib.metadata import version

old_dir, new_dir, adapter = sys.argv[1:]
installed = f"ssrobot {version('ssrobot')}"
for name in ("semantic.json", "report.json"):
    raw_a, raw_b = (open(f"{d}/{name}", "rb").read() for d in (old_dir, new_dir))
    a, b = json.loads(raw_a), json.loads(raw_b)
    assert [r["verdict"] for r in a["records"]] == [r["verdict"] for r in b["records"]], (adapter, name)
    assert a["records"] == b["records"] and a["summary"] == b["summary"], (adapter, name)
    header = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
    if adapter == "sscbirrt":
        expected = ["adapter_distribution"]
        assert (a["adapter_distribution"], b["adapter_distribution"]) == ("ssrobot 0.1.3rc1", installed), (a["adapter_distribution"], b["adapter_distribution"])
        old_field = b'"adapter_distribution": "ssrobot 0.1.3rc1"'
        new_field = f'"adapter_distribution": "{installed}"'.encode()
        assert raw_a.count(old_field) == 1 and raw_b.count(new_field) == 1, (adapter, name)
        restored = raw_b.replace(new_field, old_field)
    else:
        expected, restored = [], raw_b
    assert header == expected, (adapter, name, header)
    assert restored == raw_a, (adapter, name)
    change = f"{a['adapter_distribution']} -> {b['adapter_distribution']}" if header else "none"
    print(f"{adapter} {name}: all {len(b['records'])} verdicts, records and summary the same; header fields that differ: {header} ({change}); otherwise the same bytes")
a, b = (json.load(open(f"{d}/environment.json")) for d in (old_dir, new_dir))
versions = sorted(k for k in a["versions"].keys() | b["versions"].keys() if a["versions"].get(k) != b["versions"].get(k))
print(f"{adapter} environment.json (nondeterministic, not compared): versions that differ: " + ", ".join(f"{k} {a['versions'].get(k)} -> {b['versions'].get(k)}" for k in versions))
PY
done
stamp "end"

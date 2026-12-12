#!/usr/bin/env bash
# The planning corpus's reports (ssrobot#262) on Linux, from a clean checkout of one commit
# and the wheels built from it: Geodude's and ADA's worlds captured again and compared,
# and each checked against its original world; each reference adapter and the planted
# matrix, twice; then verify, crosscheck, and the corpus rebuilt from its sources.
# Usage: corpus-reports.sh COMMIT OUTDIR
set -euo pipefail
commit=$1; out=$2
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
stamp "end"

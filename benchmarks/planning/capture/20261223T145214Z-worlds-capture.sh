#!/usr/bin/env bash
# Geodude's and ADA's worlds for the planning corpus (ssrobot#262), captured again after its
# move to benchmarks/planning, on Linux from a
# clean checkout of one commit: Geodude installed at its pin, which installs its asset
# packages at theirs, and ADA's assets at ssrobot's reference pin, each in its own
# environment. Each script writes its world, scene and licenses; each captures again and
# compares; the corpus is then frozen with them, from the wheels built from the same
# checkout.
# Usage: worlds-capture.sh COMMIT OUTDIR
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
stamp "stage capture"
(cd checkout && ../geodude-env/bin/python -P benchmarks/planning/capture/geodude_world.py write --out ../captured-geodude)
(cd checkout && ../ada-env/bin/python -P benchmarks/planning/capture/ada_world.py write --out ../captured-ada)
for w in geodude ada; do (cd "captured-$w" && find . -type f | sort | xargs sha256sum); done
stamp "stage capture check: a second capture of each, compared"
data=checkout/benchmarks/planning/ssrobot_planning_corpus/data
cp -R "$data" committed-data
for w in geodude ada; do
  rm -rf "$data/worlds/$w"
  cp -R "captured-$w/worlds/$w" "$data/worlds/"
  cp captured-$w/licenses/* "$data/licenses/"
  cp -R captured-$w/scenes/* "$data/scenes/"
done
(cd checkout && ../geodude-env/bin/python -P benchmarks/planning/capture/geodude_world.py check)
(cd checkout && ../ada-env/bin/python -P benchmarks/planning/capture/ada_world.py check)
stamp "stage corpus env"
uv build -q --python 3.13 --wheel --out-dir dist checkout
uv build -q --python 3.13 --wheel --out-dir dist checkout/benchmarks/planning
sha256sum dist/*.whl
uv venv -q --no-project --python 3.13 --python-preference only-managed corpus-env
uv pip install -q --python corpus-env "$(echo dist/ssrobot-0*.whl)[mujoco,planning]" dist/ssrobot_planning_corpus-*.whl
uv pip freeze --python corpus-env | tee corpus-environment.txt
stamp "stage freeze"
(cd checkout && ../corpus-env/bin/python -P benchmarks/planning/tools/freeze.py --out ../frozen)
(cd frozen && find . -type f | sort | xargs sha256sum)
stamp "stage compare with the checkout's committed corpus"
diff -rq frozen committed-data || true
for f in $(diff -rq frozen committed-data | awk '/differ$/{print $2}'); do echo "== $f"; diff "committed-data/${f#frozen/}" "$f" | head -n 20 || true; done
stamp "end"

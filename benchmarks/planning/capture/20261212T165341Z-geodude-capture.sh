#!/usr/bin/env bash
# Geodude's world for the planning corpus (ssrobot#262), captured on Linux from a clean
# checkout of one commit: Geodude installed at its pin, which installs the asset packages
# at theirs, writes the collision-only world, its scene and the licenses; the corpus is
# then frozen with them, from the wheels built from the same checkout.
# Usage: geodude-capture.sh COMMIT OUTDIR
set -euo pipefail
commit=$1; out=$2
geodude=88fe6b330fc683d1548dfd133dec7214e361a3c7
mkdir "$out"; cd "$out"
export PATH="$HOME/.local/bin:$PATH"
unset VIRTUAL_ENV
stamp() { echo "[$(date -u +%FT%TZ)] $*"; }
stamp "start host $(hostname) $(uname -srm) commit $commit load: $(cat /proc/loadavg)"
stamp "uv $(uv --version)"
git clone -q https://github.com/personalrobotics/ssrobot checkout
git -C checkout checkout -q "$commit"
stamp "checkout $(git -C checkout rev-parse HEAD) dirty=$(git -C checkout status --porcelain | wc -l)"
stamp "stage capture env: geodude@$geodude"
uv venv -q --no-project --python 3.13 --python-preference only-managed capture-env
uv pip install -q --python capture-env "geodude @ git+https://github.com/personalrobotics/geodude@$geodude"
uv pip freeze --python capture-env | tee capture-environment.txt
stamp "stage capture"
(cd checkout && ../capture-env/bin/python -P corpus/capture/geodude_world.py write --out ../captured)
(cd captured && find . -type f | sort | xargs sha256sum)
stamp "stage capture check: a second capture, compared"
data=checkout/corpus/ssrobot_planning_corpus/data
cp -R captured/worlds captured/licenses "$data/"
cp -R captured/scenes/geodude-recycling "$data/scenes/"
(cd checkout && ../capture-env/bin/python -P corpus/capture/geodude_world.py check)
stamp "stage corpus env"
uv build -q --python 3.13 --wheel --out-dir dist checkout
uv build -q --python 3.13 --wheel --out-dir dist checkout/corpus
sha256sum dist/*.whl
uv venv -q --no-project --python 3.13 --python-preference only-managed corpus-env
uv pip install -q --python corpus-env "$(echo dist/ssrobot-0*.whl)[mujoco,planning]" dist/ssrobot_planning_corpus-*.whl
uv pip freeze --python corpus-env | tee corpus-environment.txt
stamp "stage freeze"
(cd checkout && ../corpus-env/bin/python -P corpus/tools/freeze.py --out ../frozen)
(cd frozen && find . -type f | sort | xargs sha256sum)
stamp "end"

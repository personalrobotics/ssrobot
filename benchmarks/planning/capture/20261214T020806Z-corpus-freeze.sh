#!/usr/bin/env bash
# The planning corpus frozen on Linux (ssrobot#331), from a clean checkout of one commit and
# the wheels built from it. No world changes, so nothing is captured: freeze.py copies the
# committed worlds and builds every problem. The frozen corpus is listed with each file's
# sha256 and compared with the checkout's committed corpus, file by file.
# Usage: corpus-freeze.sh COMMIT OUTDIR
set -euo pipefail
commit=$1; out=$2
mkdir "$out"; cd "$out"
export PATH="$HOME/.local/bin:$PATH"
unset VIRTUAL_ENV
stamp() { echo "[$(date -u +%FT%TZ)] $*"; }
stamp "start host $(hostname) $(uname -srm) commit $commit load: $(cat /proc/loadavg)"
stamp "uv $(uv --version)"
git clone -q https://github.com/personalrobotics/ssrobot checkout
git -C checkout checkout -q "$commit"
stamp "checkout $(git -C checkout rev-parse HEAD) dirty=$(git -C checkout status --porcelain | wc -l)"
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
stamp "stage compare with the checkout's committed corpus"
diff -rq frozen checkout/corpus/ssrobot_planning_corpus/data || true
stamp "end"

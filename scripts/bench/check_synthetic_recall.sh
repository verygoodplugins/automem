#!/usr/bin/env bash
# Run only in a clean, disposable checkout. No network services or provider keys.
set -euo pipefail
: "${BASE_SHA:?Set BASE_SHA to the full base commit}"
[[ "$BASE_SHA" =~ ^[0-9a-f]{40}$ ]]
git cat-file -e "$BASE_SHA^{commit}"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/base" "$tmp/home"
git archive "$BASE_SHA" | tar -xf - -C "$tmp/base"
cp tests/ci_recall_probe.py "$tmp/base/tests/ci_recall_probe.py"
deep=0
# Include both sides of renames. Diff errors must not silently select the smaller suite.
if ! git diff --quiet --no-renames "$BASE_SHA" HEAD -- automem app.py consolidation.py \
    tests scripts/bench .github/workflows/synthetic-recall.yml requirements.txt; then
    deep=1
fi
python=$(command -v python)
for side in base candidate; do
    (
        if [[ "$side" == base ]]; then cd "$tmp/base"; fi
        env -i HOME="$tmp/home" PATH="$PATH" CHECK_GRAPH="$deep" \
            RECALL_METRICS="$tmp/$side.json" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
            "$python" -B -m pytest -q -p no:cacheprovider tests/ci_recall_probe.py
    )
done
"$python" scripts/bench/recall_summary.py "$tmp/base.json" "$tmp/candidate.json" "$deep"

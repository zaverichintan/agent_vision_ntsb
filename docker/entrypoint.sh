#!/bin/sh
# One-time preparation (skipped when its output already exists), then the requested command.
set -e
cd /app

if ! ls artifacts/parsed/*/doc.json >/dev/null 2>&1; then
    echo "[prepare] parsing data/ -> artifacts/parsed/"
    python scripts/parse_data.py
fi
if [ ! -f artifacts/index/chunks.json ]; then
    echo "[prepare] building the report search index -> artifacts/index/"
    python scripts/build_index.py
fi
if [ ! -d artifacts/eval/router ]; then
    echo "[prepare] building router test images -> artifacts/eval/router/"
    python scripts/build_router_set.py
fi
if [ ! -d artifacts/eval/router_holdout ]; then
    echo "[prepare] building held-out router test images -> artifacts/eval/router_holdout/"
    python scripts/build_router_holdout.py
fi
if [ ! -d artifacts/eval/damage ]; then
    echo "[prepare] building damage test images -> artifacts/eval/damage/"
    python scripts/build_damage_set.py
fi

exec "$@"

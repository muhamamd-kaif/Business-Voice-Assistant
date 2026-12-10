#!/bin/sh
set -eu

DB_PATH="${BVA_DB_PATH:-/tmp/bva.db}"
mkdir -p "$(dirname "$DB_PATH")"

exec uvicorn bva.api.app:create_app \
    --factory \
    --app-dir src \
    --host 0.0.0.0 \
    --port "${PORT:-8000}"

#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
(cd backend && ../.venv/bin/uvicorn app.main:app --reload --port ${BACKEND_PORT:-18432}) &
B=$!
trap "kill $B 2>/dev/null" EXIT
cd web && npm run dev

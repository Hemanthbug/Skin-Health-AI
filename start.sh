#!/usr/bin/env bash
# Run from any directory; relative model/data paths resolve at the project root.
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -x venv/bin/python || ! -d frontend/node_modules ]]; then
  echo "Install the Python environment in venv/ and run npm install in frontend/ first."
  exit 1
fi
for port in 8000 5173; do
  if lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "Port $port is already in use. Stop the existing app before starting again."
    exit 1
  fi
done
backend_pid=""
frontend_pid=""
cleanup() {
  trap - EXIT INT TERM
  [[ -z "$frontend_pid" ]] || kill "$frontend_pid" 2>/dev/null || true
  [[ -z "$backend_pid" ]] || kill "$backend_pid" 2>/dev/null || true
  wait 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
venv/bin/python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 &
backend_pid=$!
(cd frontend && exec node node_modules/vite/bin/vite.js --host 127.0.0.1 --port 5173 --strictPort) &
frontend_pid=$!
echo "App: http://127.0.0.1:5173 | API docs: http://127.0.0.1:8000/docs"
echo "Press Ctrl+C to stop both services."
while kill -0 "$backend_pid" 2>/dev/null && kill -0 "$frontend_pid" 2>/dev/null; do
  sleep 1
done
echo "A service stopped; shutting down the other service."
exit 1

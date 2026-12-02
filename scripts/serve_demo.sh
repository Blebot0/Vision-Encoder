#!/bin/bash
# Create ./venv, install requirements.txt, and serve the stored demo page.
# The pictures are already in results/demo/. Rebuilding them needs data/raw.
#
#   bash scripts/serve_demo.sh
#   PORT=18761 bash scripts/serve_demo.sh
#   bash scripts/serve_demo.sh --html-only
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PORT="${PORT:-18760}"

if [[ ! -x "$ROOT/venv/bin/python" ]]; then
  python3 -m venv "$ROOT/venv"
fi
# shellcheck source=/dev/null
source "$ROOT/venv/bin/activate"

if [[ ! -f "$ROOT/venv/.requirements-installed" ]]; then
  python -m pip install -U pip
  python -m pip install -r "$ROOT/requirements.txt"
  touch "$ROOT/venv/.requirements-installed"
fi

PAGE="$ROOT/results/demo/index.html"
if [[ $# -gt 0 ]]; then
  python -m src.make_static_demo "$@"
elif [[ ! -f "$PAGE" ]]; then
  python -m src.make_static_demo
else
  echo "Serving the stored page in results/demo/"
fi
echo "Interactive demo at http://127.0.0.1:${PORT}/"
echo "Pick a dataset, then press Run."
exec python -m http.server "$PORT" --directory "$ROOT/results/demo"

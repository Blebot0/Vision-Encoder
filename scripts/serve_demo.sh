#!/bin/bash
# Create ./venv, install requirements.txt, build the static demo, and serve it.
# The page reads stored results. It does not call the encoders.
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

python -m src.make_static_demo "$@"
echo "Interactive demo at http://127.0.0.1:${PORT}/"
echo "Pick a dataset, then press Run."
exec python -m http.server "$PORT" --directory "$ROOT/results/demo"

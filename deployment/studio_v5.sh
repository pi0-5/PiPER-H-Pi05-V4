#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -n "${PIPER_PYTHON:-}" ]]; then
    python_bin="$PIPER_PYTHON"
elif [[ -x "$HOME/venv/bin/python" ]]; then
    python_bin="$HOME/venv/bin/python"
else
    python_bin=python3
fi
exec "$python_bin" -u runtime/control_studio_v5.py "$@"

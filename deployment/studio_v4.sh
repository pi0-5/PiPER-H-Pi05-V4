#!/usr/bin/env bash
cd "$(dirname "$0")"
exec "$HOME/venv/bin/python" -u runtime/control_studio_v4.py "$@"

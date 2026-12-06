#!/usr/bin/env bash

cd "$(dirname "$0")"

exec "$HOME/venv/bin/python" \
    -u runtime/control_studio_v3.py "$@"

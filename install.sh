#!/usr/bin/env bash
# Thin launcher for install.py (stdlib only; runs with the system Python,
# before the venv exists). All arguments are passed through.
set -e
cd "$(dirname "$0")"
exec python3 install.py "$@"

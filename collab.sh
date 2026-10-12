#!/bin/sh
# Collaboration launcher. Runs the stdlib controller with python3, independent of the
# project's own language or runtime. Override the interpreter with COLLAB_PYTHON.
# -B keeps the controller from writing __pycache__ into a freshly installed project.
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
exec "${COLLAB_PYTHON:-python3}" -B "$here/collab/runner.py" "$@"

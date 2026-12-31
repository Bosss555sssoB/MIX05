#!/bin/sh
# Install only in this checkout. To choose another Python, set PYTHON=/absolute/path.
set -eu
cd "$(dirname "$0")"
if [ "$(uname -s)" != Darwin ] || [ "$(uname -m)" != arm64 ]; then
    echo 'Metal inference needs a native Apple Silicon Mac. Use a native terminal.' >&2
    exit 1
fi
if ! xcode-select -p >/dev/null 2>&1; then
    echo 'Install Command Line Tools first with xcode-select --install.' >&2
    exit 1
fi
if [ ! -x .venv/bin/python ]; then
    if [ -n "${PYTHON:-}" ]; then
        py=$PYTHON
    elif command -v python3.12 >/dev/null 2>&1; then
        py=python3.12
    else
        py=python3
        for location in /Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12 \
            /opt/homebrew/bin/python3.12; do
            if [ -x "$location" ]; then py=$location; break; fi
        done
    fi
    "$py" -c 'import sys,platform; sys.exit(0 if sys.version_info[:2]==(3,12) and platform.machine()=="arm64" else "Install native Python 3.12, then set PYTHON to its executable.")'
    "$py" -m venv .venv
fi
.venv/bin/python -m pip install --disable-pip-version-check --only-binary=:all: -r requirements.txt
.venv/bin/python -B mix05.py build
.venv/bin/python -B -m unittest discover -s tests
echo 'Ready. Try ./mix05 --help'

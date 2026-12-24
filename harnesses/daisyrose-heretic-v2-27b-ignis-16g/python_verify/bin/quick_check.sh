#!/bin/sh
set -eu
TARGET="${1:-/workspace}"
python3 -m compileall -q "$TARGET"
if ls "$TARGET"/test_*.py >/dev/null 2>&1; then
  python3 -m unittest discover -s "$TARGET" -p "test_*.py"
fi
echo "quick_check: OK"

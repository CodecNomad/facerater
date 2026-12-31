#!/usr/bin/env bash
# Launch facerater: interactive TUI by default, or forward CLI arguments.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
BIN="$ROOT/.venv/bin/facerater"

if [[ $# -eq 0 && ( ! -t 0 || ! -t 1 ) ]]; then
  echo "scripts/run.sh: the interactive TUI needs a terminal." >&2
  echo "Pass CLI arguments for non-interactive use, e.g. ./scripts/run.sh --help" >&2
  exit 2
fi

if [[ ! -x "$BIN" ]] || ! "$BIN" --version >/dev/null 2>&1; then
  "$ROOT/scripts/setup.sh"
fi

if [[ $# -gt 0 ]]; then
  exec "$BIN" "$@"
fi

exec "$BIN" tui

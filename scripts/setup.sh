#!/usr/bin/env bash
# One-shot Linux setup for facerater: uv, Python deps, native libs, and models.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
cd -- "$ROOT"

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "setup.sh supports Linux only." >&2
  exit 1
fi

# 1. Use uv from PATH, a local copy, or install a project-local copy.
if command -v uv >/dev/null 2>&1; then
  UV="$(command -v uv)"
elif [[ -x "$ROOT/.tools/uv/uv" ]]; then
  UV="$ROOT/.tools/uv/uv"
else
  if ! command -v curl >/dev/null 2>&1; then
    echo "curl is required to install uv. Install curl and rerun." >&2
    exit 1
  fi
  echo "Installing uv into .tools/uv ..."
  mkdir -p "$ROOT/.tools/uv"
  curl -LsSf https://astral.sh/uv/install.sh | \
    env UV_INSTALL_DIR="$ROOT/.tools/uv" UV_NO_MODIFY_PATH=1 sh
  UV="$ROOT/.tools/uv/uv"
fi

# 2. MediaPipe loads EGL/GL even in this headless CLI. Install the shared
#    libraries on Debian/Ubuntu when they are missing.
LIBS_CACHE="$(ldconfig -p 2>/dev/null || true)"
have_lib() {
  grep -Fq "$1" <<<"$LIBS_CACHE" && return 0
  find /usr/lib /usr/lib64 /lib /lib64 -name "$1" -print -quit 2>/dev/null | grep -q .
}
NEEDED_LIBS=(libEGL.so.1 libGL.so.1 libGLESv2.so.2 libxcb.so.1 libglib-2.0.so.0)
MISSING_LIBS=()
for lib in "${NEEDED_LIBS[@]}"; do
  have_lib "$lib" || MISSING_LIBS+=("$lib")
done

if ((${#MISSING_LIBS[@]} > 0)); then
  if command -v apt-get >/dev/null 2>&1; then
    if [[ $EUID -eq 0 ]]; then
      APT=(apt-get)
    elif command -v sudo >/dev/null 2>&1; then
      APT=(sudo apt-get)
    else
      echo "Missing native libraries: ${MISSING_LIBS[*]}" >&2
      echo "Run as root: apt-get install -y libegl1 libgl1 libgles2 libxcb1 libglib2.0-0" >&2
      exit 1
    fi
    echo "Installing MediaPipe native libraries (may ask for sudo)..."
    "${APT[@]}" update -qq
    "${APT[@]}" install -y -qq libegl1 libgl1 libgles2 libxcb1 libglib2.0-0
  else
    echo "Missing native libraries: ${MISSING_LIBS[*]}" >&2
    echo "Install packages providing them (on Debian/Ubuntu: libegl1 libgl1 libgles2 libxcb1 libglib2.0-0)." >&2
    exit 1
  fi
fi

# 3. Create .venv with the locked Python dependencies.
echo "Syncing Python environment..."
"$UV" sync

# 4. Download and SHA-256 verify the face and attractiveness models (idempotent).
echo "Fetching verified face and attractiveness models..."
"$UV" run facerater model fetch

echo
echo "Setup complete. Try:"
echo "  ./scripts/run.sh                   # interactive TUI"
echo "  ./scripts/run.sh check front.jpg"
echo "  ./scripts/run.sh rate --front front.jpg"
echo "See README.md for usage details."

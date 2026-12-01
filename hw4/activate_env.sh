#!/usr/bin/env bash
# Source this file from Bash: source hw4/activate_env.sh
# Default: <repo parent>/cs285-hw4-runtime on shared storage, so every host reuses one venv.
export CS285_HW4_RUNTIME="${CS285_HW4_RUNTIME:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)/cs285-hw4-runtime}"
if [[ ! -f "$CS285_HW4_RUNTIME/.venv/bin/activate" ]]; then
    echo "Run bash hw4/setup_env.sh first on this host." >&2
    return 1
fi
source "$CS285_HW4_RUNTIME/.venv/bin/activate"
export MUJOCO_GL=egl
export MPLBACKEND=Agg
export MPLCONFIGDIR="$CS285_HW4_RUNTIME/cache/matplotlib"
export XDG_CACHE_HOME="$CS285_HW4_RUNTIME/cache"
export UV_CACHE_DIR="$CS285_HW4_RUNTIME/cache/uv"
export PIP_CACHE_DIR="$CS285_HW4_RUNTIME/cache/pip"
export PYTHONPYCACHEPREFIX="$CS285_HW4_RUNTIME/cache/pycache"
export TMPDIR="$CS285_HW4_RUNTIME/tmp"
mkdir -p "$MPLCONFIGDIR" "$UV_CACHE_DIR" "$PIP_CACHE_DIR" "$TMPDIR"

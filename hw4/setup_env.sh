#!/usr/bin/env bash
set -euo pipefail
hw4_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export CS285_HW4_RUNTIME="${CS285_HW4_RUNTIME:-$(cd -- "$hw4_dir/../.." && pwd)/cs285-hw4-runtime}"
export UV_CACHE_DIR="$CS285_HW4_RUNTIME/cache/uv"
export TMPDIR="$CS285_HW4_RUNTIME/tmp"
mkdir -p "$UV_CACHE_DIR" "$TMPDIR" "$CS285_HW4_RUNTIME/data"
command -v uv >/dev/null
if [[ ! -x "$CS285_HW4_RUNTIME/.venv/bin/python" ]]; then
    uv --no-config venv --python /usr/bin/python3 "$CS285_HW4_RUNTIME/.venv"
fi
source "$hw4_dir/activate_env.sh"
# The internal mirror is reachable directly on this server.
export NO_PROXY="pip.sankuai.com,${NO_PROXY:-}"
export no_proxy="$NO_PROXY"
index_url="${CS285_HW4_INDEX_URL:-http://pip.sankuai.com/simple/}"
uv_args=(--python "$VIRTUAL_ENV/bin/python" --default-index "$index_url"
         --allow-insecure-host pip.sankuai.com)
uv --no-config pip install "${uv_args[@]}" -c "$hw4_dir/constraints.txt" \
    'pip<25' setuptools wheel 'swig==4.0.2'
uv --no-config pip install "${uv_args[@]}" --no-build-isolation \
    -r "$hw4_dir/requirements.txt" -c "$hw4_dir/constraints.txt" \
    --override "$hw4_dir/overrides.txt" -e "$hw4_dir"
uv --no-config pip check --python "$VIRTUAL_ENV/bin/python"
# The assignment writes logs to hw4/data. Keep them on this host.
if [[ ! -e "$hw4_dir/data" && ! -L "$hw4_dir/data" ]]; then
    ln -s "$CS285_HW4_RUNTIME/data" "$hw4_dir/data"
fi
echo "Ready. Run: source \"$hw4_dir/activate_env.sh\""

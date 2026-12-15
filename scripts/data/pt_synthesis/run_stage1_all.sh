#!/usr/bin/env bash
# 兼容入口：规模、worker、seed、输出和资产均由薄 Python wrapper 显式传入。
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$script_dir/../../.." && pwd)
cd "$repo_root"
exec "${A3RP_PT_PYTHON_BIN:-python}" -m scripts.data.pt_synthesis.run "$@"

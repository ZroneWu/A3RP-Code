#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
stage=${1:?Usage: run.sh da|ar|app|asp [key=value ...]}
shift
case "$stage" in
    da|ar|app|asp) ;;
    *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac
export FORCE_TORCHRUN=1
exec llamafactory-cli train "train/llamafactory/$stage.yaml" "$@"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export A3RP_ROOT="$PWD"
export PYTHONPATH="$PWD:$PWD/third_party/easyr1${PYTHONPATH:+:$PYTHONPATH}"
export A3RP_RL_MODEL="${A3RP_RL_MODEL:-$PWD/outputs/asp-rl}"
if [[ ! -d "$A3RP_RL_MODEL" ]]; then
    python scripts/train/prepare_rl_model_view.py --checkpoint outputs/asp --output "$A3RP_RL_MODEL"
fi
exec python -m verl.trainer.main config="$PWD/train/easyr1/grpo.yaml" "$@"

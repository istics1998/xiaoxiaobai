#!/usr/bin/env bash
set -euo pipefail
bundle_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export MUJOCO_GL=egl WANDB_MODE=disabled
exec "${REPLAY_ENV_ROOT:-$bundle_dir/.venvs}/xiaoxiaobai/bin/python" "$bundle_dir/tools/replay_xiaoxiaobai_catalog.py" "$@"

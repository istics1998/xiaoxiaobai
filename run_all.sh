#!/usr/bin/env bash
set -euo pipefail
bundle_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
for action in walk_low_battery_1 walk_low_battery_2 walk_free_arms skate_glide skate_single_leg gymnastics peek propup chill_lie chill_sit chill_chair wake_stretch; do
 extra=()
 if [[ "$action" == gymnastics ]]; then extra=(--deployment); fi
 bash "$bundle_dir/run.sh" "$action" --seed 42 "${extra[@]}"
done

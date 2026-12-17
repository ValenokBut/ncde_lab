#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

bash "$NCDE_PROJECT_ROOT/commands/train_augmentation.sh"
extra=(--samples 500)
if [[ "$NCDE_QUICK" == 1 ]]; then
  extra=(--synthetic --samples 2 --eps-grid 0,0.2 --pgd-steps 1 --pgd-restarts 1 --random-attacks 1)
fi
run_ncde epsilon --checkpoint-root "$NCDE_AUG_RUNS" --data "$NCDE_DATA" \
  --seeds "$NCDE_SEEDS" --archs "$NCDE_LEGACY_ARCHS" --arms "$NCDE_LEGACY_ARMS" \
  --rhos "$NCDE_RHOS" --device "$NCDE_DEVICE" --fail-fast \
  --out "$NCDE_OUTPUTS/epsilon" "${extra[@]}"

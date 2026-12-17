#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

IFS=',' read -r -a seeds <<< "$NCDE_SEEDS"
IFS=',' read -r -a rhos <<< "$NCDE_RHOS"
IFS=',' read -r -a architectures <<< "$NCDE_LEGACY_ARCHS"
IFS=',' read -r -a arms <<< "$NCDE_LEGACY_ARMS"
extra=(--active-limit 0)
if [[ "$NCDE_QUICK" == 1 ]]; then
  extra=(--active-limit 0 --synthetic --epochs 1 --train-limit 12 --skip-audit)
fi
for rho in "${rhos[@]}"; do
  for arch in "${architectures[@]}"; do
    for arm in "${arms[@]}"; do
      for seed in "${seeds[@]}"; do
        run_ncde augment --checkpoint-root "$NCDE_AUG_RUNS" --data "$NCDE_DATA" \
          --device "$NCDE_DEVICE" --arch "$arch" --arm "$arm" --rho "$rho" --seed "$seed" \
          "${extra[@]}"
      done
    done
  done
done
run_ncde compare --checkpoint-root "$NCDE_AUG_RUNS" --expected-seeds "${#seeds[@]}"

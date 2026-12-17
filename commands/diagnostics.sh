#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

seed="${NCDE_BOUND_SEED:-0}"
ensure_model mixed cubic "$seed"
extra=(--samples 40 --nobs 9,17,33,65)
if [[ "$NCDE_QUICK" == 1 ]]; then
  extra=(--synthetic --samples 1 --nobs 9 --alphas 0.1 --loop-alphas 0.1 --dido-steps 1001)
fi
run_ncde diagnostics --checkpoint-root "$NCDE_RUNS" --data "$NCDE_DATA" --seed "$seed" \
  --device "$NCDE_DEVICE" --out "$NCDE_OUTPUTS/diagnostics" "${extra[@]}"

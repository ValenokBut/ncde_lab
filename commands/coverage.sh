#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

seed="${NCDE_BOUND_SEED:-0}"
ensure_model mixed cubic "$seed"
extra=(--samples 80 --nobs 9,17 --calibrate-output --plot)
if [[ "$NCDE_QUICK" == 1 ]]; then
  extra=(--smoke --samples 2 --nobs 9 --skip-probes --dido-steps 1001)
fi
out="$NCDE_OUTPUTS/coverage"
run_ncde coverage --checkpoint-root "$NCDE_RUNS" --data "$NCDE_DATA" --seeds "$seed" \
  --device "$NCDE_DEVICE" --out "$out" "${extra[@]}"
run_ncde tightness --input "$out" --out "$NCDE_OUTPUTS/tightness" --plot

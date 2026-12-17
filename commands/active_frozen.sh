#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

ensure_model_grid
extra=()
if [[ "$NCDE_QUICK" == 1 ]]; then
  extra=(--synthetic --samples 2 --extra 2 --score-steps 3 --dido-steps 1001)
fi
out="$NCDE_OUTPUTS/active-frozen"
run_ncde active --protocol frozen --checkpoint-root "$NCDE_RUNS" --data "$NCDE_DATA" \
  --device "$NCDE_DEVICE" --seeds "$NCDE_SEEDS" --out "$out" --plot "${extra[@]}"
run_ncde paired --input "$out/per_sample_auc.csv" --out "$out/paired.csv"

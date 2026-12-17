#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

ensure_model_grid
extra=(--samples 48)
if [[ "$NCDE_QUICK" == 1 ]]; then
  extra=(--samples 2 --example-plots 0)
fi
out="$NCDE_OUTPUTS/sensitivity"
for pair in shared own; do
  run_ncde sensitivity --checkpoint-root "$NCDE_RUNS" --data "$NCDE_DATA" \
    --device "$NCDE_DEVICE" --seeds "$NCDE_SEEDS" --target-pair "$pair" \
    --out "$out" "${extra[@]}"
  run_ncde slopes --input "$out/$pair/intervals.csv" --out "$out/$pair/slopes.csv"
done

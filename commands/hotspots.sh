#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

ensure_model_grid
extra=(--samples 48)
if [[ "$NCDE_QUICK" == 1 ]]; then
  extra=(--samples 2 --max-example-plots 0)
fi
analysis="$NCDE_OUTPUTS/hotspots/analysis"
summary="$NCDE_OUTPUTS/hotspots/summary"
run_ncde hotspots --checkpoint-root "$NCDE_RUNS" --data "$NCDE_DATA" \
  --device "$NCDE_DEVICE" --seeds "$NCDE_SEEDS" --out "$analysis" "${extra[@]}"
run_ncde summarize --checkpoint-root "$NCDE_RUNS" --analysis "$analysis" --out "$summary"
run_ncde time --analysis "$analysis" --out "$summary/time_corr"

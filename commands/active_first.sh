#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

extra=()
if [[ "$NCDE_QUICK" == 1 ]]; then
  extra=(--smoke)
fi
run_ncde active-first --data "$NCDE_DATA" --device "$NCDE_DEVICE" \
  --out "$NCDE_OUTPUTS/active-first" "${extra[@]}"

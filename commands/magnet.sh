#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

grid="$NCDE_OUTPUTS/magnet-grid"
lie="$NCDE_OUTPUTS/magnet-lie"
workers="${NCDE_MAGNET_WORKERS:-4}"
prepared="${NCDE_MAGNET_PREPARED:-}"
raw="${NCDE_MAGNET_RAW:-}"
if [[ -z "$prepared" && -z "$raw" ]]; then
  printf '%s\n' 'Укажите NCDE_MAGNET_PREPARED с готовыми T37/N87 или NCDE_MAGNET_RAW с Parquet.' >&2
  exit 2
fi
extra=(--workers "$workers")
if [[ "$NCDE_QUICK" == 1 ]]; then
  extra+=(--n-test 7 --n-calib 30 --scale-count 8 --max-test 2 --max-budget 4 --bootstrap 100)
fi
if [[ -n "$prepared" ]]; then
  run_ncde magnet --suite grid --prepared "$prepared" --out "$grid" "${extra[@]}"
  run_ncde magnet --suite lie --prepared "$prepared" --out "$lie" "${extra[@]}"
else
  run_ncde magnet --suite grid --data-dir "$raw" --out "$grid" "${extra[@]}"
  run_ncde magnet --suite lie --prepared "$grid/data" --out "$lie" "${extra[@]}"
fi

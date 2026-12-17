#!/usr/bin/env bash

set -euo pipefail

NCDE_PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$NCDE_PROJECT_ROOT"

NCDE_PYTHON="${NCDE_PYTHON:-python}"
NCDE_DEVICE="${NCDE_DEVICE:-auto}"
NCDE_SEEDS="${NCDE_SEEDS:-0}"
NCDE_QUICK="${NCDE_QUICK:-0}"
NCDE_DRY_RUN="${NCDE_DRY_RUN:-0}"
NCDE_DATA="${NCDE_DATA:-$NCDE_PROJECT_ROOT/data/CharacterTrajectories.zip}"
if [[ "$NCDE_QUICK" == 1 ]]; then
  NCDE_OUTPUTS="${NCDE_OUTPUTS:-$NCDE_PROJECT_ROOT/outputs/smoke}"
else
  NCDE_OUTPUTS="${NCDE_OUTPUTS:-$NCDE_PROJECT_ROOT/outputs/reproduction}"
fi
if [[ "$NCDE_QUICK" != 1 && -d "$NCDE_PROJECT_ROOT/weights/frozen" ]]; then
  NCDE_RUNS="${NCDE_RUNS:-$NCDE_PROJECT_ROOT/weights/frozen}"
else
  NCDE_RUNS="${NCDE_RUNS:-$NCDE_OUTPUTS/checkpoints}"
fi
NCDE_AUG_RUNS="${NCDE_AUG_RUNS:-$NCDE_OUTPUTS/augmentation/checkpoints}"
if [[ "$NCDE_QUICK" == 1 ]]; then
  NCDE_LEGACY_ARMS="${NCDE_LEGACY_ARMS:-baseline,random,bracket}"
  NCDE_LEGACY_ARCHS="${NCDE_LEGACY_ARCHS:-original}"
  NCDE_RHOS="${NCDE_RHOS:-0.25}"
else
  NCDE_LEGACY_ARMS="${NCDE_LEGACY_ARMS:-baseline,random,bracket,bracket_reg,random_reg,bracket_reg_aug,random_consistency}"
  NCDE_LEGACY_ARCHS="${NCDE_LEGACY_ARCHS:-original,no_endpoint}"
  NCDE_RHOS="${NCDE_RHOS:-0.25,1.25}"
fi
NCDE_ROBUST_SEED="${NCDE_ROBUST_SEED:-0}"
export NCDE_PYTHON NCDE_DEVICE NCDE_SEEDS NCDE_QUICK NCDE_DRY_RUN NCDE_DATA
export NCDE_OUTPUTS NCDE_RUNS NCDE_AUG_RUNS NCDE_LEGACY_ARMS NCDE_LEGACY_ARCHS NCDE_RHOS NCDE_ROBUST_SEED

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MPLBACKEND="${MPLBACKEND:-Agg}"

run_ncde() {
  printf '\n$ %q -u main.py' "$NCDE_PYTHON"
  printf ' %q' "$@"
  printf '\n'
  if [[ "$NCDE_DRY_RUN" != 1 ]]; then
    "$NCDE_PYTHON" -u main.py "$@"
  fi
}

ensure_model() {
  local mode="$1" interp="$2" seed="$3"
  local dir="$NCDE_RUNS/$mode/$interp/seed_$seed"
  if [[ -s "$dir/best.pt" && -s "$dir/config.json" && ( -f "$dir/DONE" || ! -f "$dir/last.pt" ) ]]; then
    printf 'Using checkpoint %s\n' "$dir/best.pt"
    return
  fi
  local -a extra=()
  if [[ "$NCDE_QUICK" == 1 ]]; then
    extra=(--synthetic --epochs 1 --grid 24 --hidden 8 --width 10 --min-substeps 1)
  fi
  run_ncde train --train-mode "$mode" --interp "$interp" --seed "$seed" \
    --checkpoint-root "$NCDE_RUNS" --data "$NCDE_DATA" --device "$NCDE_DEVICE" "${extra[@]}"
}

ensure_model_grid() {
  local seed mode interp
  local -a selected_seeds
  IFS=',' read -r -a selected_seeds <<< "$NCDE_SEEDS"
  for seed in "${selected_seeds[@]}"; do
    for mode in dense mixed; do
      for interp in linear cubic; do
        ensure_model "$mode" "$interp" "$seed"
      done
    done
  done
}

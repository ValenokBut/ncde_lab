#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

ensure_model mixed cubic "$NCDE_ROBUST_SEED"
out="$NCDE_OUTPUTS/robust-seed$NCDE_ROBUST_SEED"
common=(--checkpoint-root "$NCDE_RUNS" --data "$NCDE_DATA" --seed "$NCDE_ROBUST_SEED" \
  --device "$NCDE_DEVICE" --out "$out")
training=(--epochs 12 --grid 193)
evaluation=(--grid 193 --eval-samples 500 --cert-iterations 8)
if [[ "$NCDE_QUICK" == 1 ]]; then
  common+=(--synthetic)
  training=(--epochs 1 --grid 33)
  evaluation=(--grid 33 --eval-samples 2 --eps-grid 0,0.2 --pgd-steps 1 \
    --pgd-restarts 1 --random-attacks 1 --cert-iterations 0)
fi
for branch in clean random_full bracket_select5 bracket_direct; do
  run_ncde robust train "${common[@]}" --branch "$branch" "${training[@]}"
done
for branch in pretrained clean random_full bracket_select5 bracket_direct; do
  run_ncde robust evaluate "${common[@]}" --branch "$branch" "${evaluation[@]}"
done
run_ncde robust summarize "${common[@]}"

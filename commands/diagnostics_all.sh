#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

seed="${NCDE_BOUND_SEED:-0}"
ensure_model mixed cubic "$seed"
l_methods="${NCDE_L_METHODS:-secant,local_fit,local_90,local_95,local_99,global_train,global_cal_95,oracle_dense}"
m_methods="${NCDE_M_METHODS:-accel_fit,accel_cal90,accel_cal95,accel_cal99,global_cal95,global_train_max,oracle_dense}"
extra=(--samples 40 --nobs 9,17,33,65)
if [[ "$NCDE_QUICK" == 1 ]]; then
  extra=(--synthetic --samples 1 --nobs 9 --alphas 0.1 --loop-alphas 0.1 --dido-steps 1001)
fi
run_ncde diagnostics --checkpoint-root "$NCDE_RUNS" --data "$NCDE_DATA" --seed "$seed" \
  --device "$NCDE_DEVICE" --L-methods "$l_methods" --M-methods "$m_methods" --combine-all \
  --out "$NCDE_OUTPUTS/diagnostics-all" "${extra[@]}"

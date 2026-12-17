#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

run_ncde verify --out "$NCDE_OUTPUTS/saved-results-verification.csv"
run_ncde paired --input reference/active/per_sample_auc.csv \
  --out "$NCDE_OUTPUTS/saved-results-paired.csv"
run_ncde slopes --input reference/sensitivity/intervals.csv \
  --out "$NCDE_OUTPUTS/saved-results-slopes.csv"
run_ncde tightness --input reference/coverage --out "$NCDE_OUTPUTS/saved-results-tightness"

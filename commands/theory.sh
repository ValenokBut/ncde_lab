#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

run_ncde theory --only T1 T2 T3b T3c --out "$NCDE_OUTPUTS/theory"

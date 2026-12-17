#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

missing_magnet=0
if [[ -z "${NCDE_MAGNET_PREPARED:-}" && -z "${NCDE_MAGNET_RAW:-}" ]]; then
  printf '%s\n' 'Данные MagNet не указаны. Остальные эксперименты будут выполнены.' >&2
  missing_magnet=1
fi
for script in train_models active_first active_frozen active_pilots hotspots sensitivity \
              coverage diagnostics diagnostics_all train_augmentation epsilon robustness theory; do
  printf '\n===== %s =====\n' "$script"
  bash "$NCDE_PROJECT_ROOT/commands/$script.sh"
done
if [[ "$missing_magnet" == 0 ]]; then
  bash "$NCDE_PROJECT_ROOT/commands/magnet.sh"
else
  printf '%s\n' 'MagNet не выполнен. Укажите NCDE_MAGNET_PREPARED или NCDE_MAGNET_RAW и запустите commands/magnet.sh.' >&2
  exit 2
fi

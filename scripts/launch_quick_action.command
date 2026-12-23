#!/bin/zsh
# Reusable macOS launcher for Trip Media Sorter (wire into Automator Quick Action or run directly).
set -euo pipefail

SRC="${1:-}"
if [[ -z "$SRC" ]]; then
  echo "Usage: $0 <path-to-trip-folder>"
  read -r "SRC?Drop trip folder here and press Enter: "
  SRC="${SRC% }"
  SRC="${SRC#\'}"
  SRC="${SRC%\'}"
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PY="${TRIP_SORTER_PYTHON:-python3}"
SORT="$SCRIPT_DIR/sort_trip.py"

echo "Running DRY-RUN preview on: $SRC"
"$PY" "$SORT" --src "$SRC" --dry-run --cluster-unknowns

echo ""
read -r "ANS?Apply symlinks + Finder Tags to ~/Pictures/SortedTrips? [y/N]: "
if [[ "$ANS" == "y" || "$ANS" == "Y" ]]; then
  "$PY" "$SORT" --src "$SRC" --apply
  open "$HOME/Pictures/SortedTrips"
else
  echo "Dry-run only. No files changed."
fi

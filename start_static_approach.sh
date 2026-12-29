#!/usr/bin/env bash
# Station-specific launcher. A stored, historical grip is for measurement only.
set -eo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
profile="${DPI_STATION_FILE:-$PWD/results/static_station/station.json}"
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    exec ./start_ground_pin_ui.sh --static --help
fi
exec ./start_ground_pin_ui.sh --static --station "$profile" "$@"

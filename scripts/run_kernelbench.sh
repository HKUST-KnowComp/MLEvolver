#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -lt 2 ]; then
  echo "usage: $0 <config> <gpu> [problems: subset|level3|<csv>|L1P13,...] [extra mlevolver arguments...]" >&2
  exit 2
fi
config="$1"
gpu="$2"
problems="${3:-subset}"
shift "$(( $# < 3 ? $# : 3 ))"
out="runs/${config}_kernelbench_$(date -u +%Y%m%d_%H%M%S)"
exec python -m mlevolver.cli kernelbench run --config "$config" --gpu "$gpu" --problems "$problems" --out "$out" "$@"

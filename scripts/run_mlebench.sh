#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -lt 2 ]; then
  echo "usage: $0 <config> <competitions: grid10|lite22|<file>|id,...> [extra mlevolver arguments...]" >&2
  exit 2
fi
config="$1"
competitions="$2"
shift 2
out="runs/${config}_mlebench_$(date -u +%Y%m%d_%H%M%S)"
exec python -m mlevolver.cli mlebench run --config "$config" --competitions "$competitions" --out "$out" "$@"

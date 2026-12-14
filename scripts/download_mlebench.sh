#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: bash scripts/download_mlebench.sh [grid10|lite22|<file>|id,...] [data-dir]"
  echo "Download and prepare MLE-Bench data from Kaggle (defaults: grid10, data)."
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  usage
  exit 0
fi
if (( $# > 2 )); then
  usage >&2
  exit 2
fi

competitions="${1:-grid10}"
data_dir="${2:-data}"
mlevolver mlebench download --competitions "$competitions" --data-dir "$data_dir"
mlevolver mlebench prepare --competitions "$competitions" --data-dir "$data_dir"

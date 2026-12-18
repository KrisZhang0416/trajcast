#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
exec "${TRAJCAST_PYTHON:-python}" -m trajcast.pretraining.train \
  --config configs/pretrain_mp20.yaml "$@"

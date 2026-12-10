#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p results
make
./cuda_edge_detector \
  --input data/sample.ppm \
  --output results/edges.pgm \
  --threshold 100 | tee results/run.log

#!/bin/bash
# From the staged run directory, choose the queue and the library source tree.
set -eu
queue=$1
library=$2
output=experiments/released-proportional-decay
mkdir -p "$output" gpu/cache
exec podman run --rm --device /dev/kfd --device /dev/dri --group-add keep-groups \
    --ipc=host --ulimit memlock=-1:-1 -v "$PWD":/work:ro,z \
    -v "$PWD/$output":/work/"$output":rw,z \
    -v "$PWD/gpu/cache":/cache:rw,z -w /work \
    -e PYTHONPATH="/work/$library:/work/gpu/site:/work" \
    -e JAX_PLATFORMS=rocm -e XLA_PYTHON_CLIENT_PREALLOCATE=false \
    -e JAX_COMPILATION_CACHE_DIR=/cache -e JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 \
    -e XLA_FLAGS=--xla_allow_excess_precision=false \
    localhost/iqp-rocm-jax:0.11.0 bash runs/released_proportional_decay.sh "$queue"

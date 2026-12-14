#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="$(dirname "${SCRIPT_DIR}")"
BASE_DIR="$(dirname "${BENCH_DIR}")"

if [ -d "${BASE_DIR}/data/ROIs1158_spring_s1" ] || [ -d "${BASE_DIR}/data/ROIs1158_spring" ]; then
    DATA_DIR="${BASE_DIR}/data"
else
    DATA_DIR="${BASE_DIR}"
fi

# shellcheck disable=SC1091
source "${BASE_DIR}/venv/bin/activate"
cd "${BENCH_DIR}"

if [ -z "${CUDA_VISIBLE_DEVICES:-}" ] && command -v nvidia-smi >/dev/null 2>&1; then
    BEST_GPU=$(nvidia-smi --query-gpu=index,memory.total --format=csv,noheader,nounits | sort -t',' -k2 -nr | head -n1 | cut -d',' -f1 | tr -d ' ')
    [ -n "${BEST_GPU}" ] && export CUDA_VISIBLE_DEVICES="${BEST_GPU}"
fi

python run_benchmark.py \
    --data-dir "${DATA_DIR}" \
    --max-scenes 41 \
    --max-patches 25000 \
    --epochs 10 \
    --batch-size 8 \
    --max-vram-gb 0 \
    --models dsen2_cr sar_opt_cgan proposed_swin_cgan \
    --out-dir outputs_full \
    "$@"

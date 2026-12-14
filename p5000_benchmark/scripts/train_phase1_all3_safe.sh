#!/usr/bin/env bash
set -euo pipefail

# Phase 1 Fair 3-Model Comparison Benchmark:
#   - 20 scenes (non-leaking scene split)
#   - 2,000 train / 500 val / 500 test patches (~11 GB, fits in 54 GB RAM page cache)
#   - Trains: dsen2_cr -> sar_opt_cgan -> proposed_swin_cgan
#   - Generates combined outputs_phase1_20s/benchmark_comparison.md
#
# Safety guards:
#   - Checks mount is rw (not emergency_ro) + real write probe before start & between models
#   - Checks free disk >= 5 GB and runs `sync` after each model
#   - Caps Quadro P5000 VRAM at 14 GB (--max-vram-gb 14)
#   - Model-safe batch sizes to prevent OOM on the 14 GB cap
#   - Resumable checkpoints (no --no-resume) + nice/ionice gentle I/O

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="$(dirname "${SCRIPT_DIR}")"
BASE_DIR="$(dirname "${BENCH_DIR}")"

DATA_DIR="${DATA_DIR:-${BASE_DIR}}"
OUT_DIR="${OUT_DIR:-outputs_phase1_20s}"
MAX_SCENES="${MAX_SCENES:-20}"
MAX_PATCHES="${MAX_PATCHES:-2000}"
EPOCHS="${EPOCHS:-10}"
BASE_CH="${BASE_CH:-48}"
LR="${LR:-3e-4}"
MAX_VRAM_GB="${MAX_VRAM_GB:-14}"
MIN_FREE_GB="${MIN_FREE_GB:-5}"

mkdir -p "${BENCH_DIR}/${OUT_DIR}"

check_fs_safe() {
    local target="$1"
    local mount_pt
    mount_pt="$(df -P "${target}" | tail -n 1 | awk '{print $6}')"
    if grep -qE " ${mount_pt} .*emergency_ro" /proc/mounts || grep -qE " ${mount_pt} .*[(,]ro[,)]" /proc/mounts; then
        echo "[ABORT] Filesystem on ${mount_pt} is READ-ONLY / emergency_ro!" >&2
        exit 2
    fi
    local probe="${target}/.rw_probe_$$"
    if ! (touch "${probe}" && echo ok > "${probe}" && rm -f "${probe}"); then
        echo "[ABORT] Write probe failed on ${target}!" >&2
        exit 2
    fi
    local avail_kb
    avail_kb="$(df -Pk "${target}" | tail -n 1 | awk '{print $4}')"
    local min_kb=$((MIN_FREE_GB * 1024 * 1024))
    if [ "${avail_kb}" -lt "${min_kb}" ]; then
        echo "[ABORT] Low disk space on ${mount_pt}: $((avail_kb / 1024 / 1024)) GB free < ${MIN_FREE_GB} GB required." >&2
        exit 2
    fi
    echo "[SAFE] Mount ${mount_pt} is rw | $((avail_kb / 1024 / 1024)) GB free | write probe OK"
}

echo "=== Phase 1 Pre-flight Safety Checks ==="
check_fs_safe "${BENCH_DIR}/${OUT_DIR}"

# shellcheck disable=SC1091
source "${BASE_DIR}/venv/bin/activate"
cd "${BENCH_DIR}"

python3 - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA is NOT available! Refusing to run on CPU."
name = torch.cuda.get_device_name(0)
total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
print(f"[SAFE] CUDA OK -> {name} ({total_gb:.2f} GiB total)")
PY

echo "=== Phase 1 Plan (20 scenes, 2000 train / 500 val / 500 test) ==="
echo "  DATA_DIR    = ${DATA_DIR}"
echo "  OUT_DIR     = ${BENCH_DIR}/${OUT_DIR}"
echo "  EPOCHS      = ${EPOCHS} | BASE_CH = ${BASE_CH} | LR = ${LR} | MAX_VRAM_GB = ${MAX_VRAM_GB}"
echo "  BATCH_SIZES = dsen2_cr:24, sar_opt_cgan:16, proposed_swin_cgan:8"
echo ""

run_model() {
    local m="$1"
    local bs="$2"
    echo "=== Starting / Resuming ${m} (batch_size=${bs}) ==="
    check_fs_safe "${BENCH_DIR}/${OUT_DIR}"
    nice -n 5 ionice -c2 -n6 python -u run_benchmark.py \
        --data-dir "${DATA_DIR}" \
        --max-scenes "${MAX_SCENES}" \
        --max-patches "${MAX_PATCHES}" \
        --epochs "${EPOCHS}" \
        --batch-size "${bs}" \
        --base-ch "${BASE_CH}" \
        --lr "${LR}" \
        --max-vram-gb "${MAX_VRAM_GB}" \
        --models "${m}" \
        --out-dir "${OUT_DIR}"
    sync
    echo "[OK] Finished ${m} and synced to disk."
}

run_model dsen2_cr 24
run_model sar_opt_cgan 16
run_model proposed_swin_cgan 8

echo "=== Generating Combined 3-Model Comparison Table ==="
check_fs_safe "${BENCH_DIR}/${OUT_DIR}"
nice -n 5 ionice -c2 -n6 python -u run_benchmark.py \
    --data-dir "${DATA_DIR}" \
    --max-scenes "${MAX_SCENES}" \
    --max-patches "${MAX_PATCHES}" \
    --epochs "${EPOCHS}" \
    --batch-size 8 \
    --base-ch "${BASE_CH}" \
    --lr "${LR}" \
    --max-vram-gb "${MAX_VRAM_GB}" \
    --models dsen2_cr sar_opt_cgan proposed_swin_cgan \
    --out-dir "${OUT_DIR}"
sync
echo "[DONE] Phase 1 complete! Results in ${BENCH_DIR}/${OUT_DIR}/"

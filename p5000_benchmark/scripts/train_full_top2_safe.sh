#!/usr/bin/env bash
set -euo pipefail

# Safe, resumable full-dataset (all 41 scenes) trainer for the 2 main comparison models:
#   1. dsen2_cr (Rank #1 baseline)
#   2. sar_opt_cgan (Rank #2 baseline)
#
# Safety guards:
#   - Verifies root filesystem is mounted rw (not emergency_ro) + real write probe before start and between models
#   - Checks minimum free disk space (>= 5 GB)
#   - Caps Quadro P5000 VRAM at 14 GB (--max-vram-gb 14) to leave 2 GB headroom for Xorg/driver stability
#   - Checks GPU CUDA availability before starting (never silently falls back to CPU)
#   - Runs each model sequentially with `sync` between models and resumable checkpoints (no --no-resume)
#   - Uses gentle CPU/I/O scheduling (nice/ionice) to avoid disk I/O bursts

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="$(dirname "${SCRIPT_DIR}")"
BASE_DIR="$(dirname "${BENCH_DIR}")"

DATA_DIR="${DATA_DIR:-${BASE_DIR}}"
OUT_DIR="${OUT_DIR:-outputs_full_top2}"
MAX_SCENES="${MAX_SCENES:-41}"
MAX_PATCHES="${MAX_PATCHES:-25000}"
EPOCHS="${EPOCHS:-10}"
BATCH_SIZE="${BATCH_SIZE:-8}"
BASE_CH="${BASE_CH:-48}"
LR="${LR:-3e-4}"
MAX_VRAM_GB="${MAX_VRAM_GB:-14}"
MIN_FREE_GB="${MIN_FREE_GB:-5}"
MODELS=(dsen2_cr sar_opt_cgan)

mkdir -p "${BENCH_DIR}/${OUT_DIR}"

check_fs_safe() {
    local target="$1"
    local mount_pt
    mount_pt="$(df -P "${target}" | tail -n 1 | awk '{print $6}')"
    if grep -qE " ${mount_pt} .*emergency_ro" /proc/mounts || grep -qE " ${mount_pt} .*[(,]ro[,)]" /proc/mounts; then
        echo "[ABORT] Filesystem on ${mount_pt} is READ-ONLY / emergency_ro!" >&2
        grep -E " ${mount_pt} " /proc/mounts | head -n 1 >&2 || true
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

echo "=== Pre-flight Safety Checks ==="
check_fs_safe "${BENCH_DIR}/${OUT_DIR}"

# shellcheck disable=SC1091
source "${BASE_DIR}/venv/bin/activate"
cd "${BENCH_DIR}"

echo "=== Checking CUDA GPU ==="
python3 - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA is NOT available! Refusing to run full training on CPU."
name = torch.cuda.get_device_name(0)
total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
print(f"[SAFE] CUDA OK -> {name} ({total_gb:.2f} GiB total)")
PY

if [ -z "${CUDA_VISIBLE_DEVICES:-}" ] && command -v nvidia-smi >/dev/null 2>&1; then
    BEST_GPU=$(nvidia-smi --query-gpu=index,memory.total --format=csv,noheader,nounits | sort -t',' -k2 -nr | head -n1 | cut -d',' -f1 | tr -d ' ')
    [ -n "${BEST_GPU}" ] && export CUDA_VISIBLE_DEVICES="${BEST_GPU}"
fi

echo "=== Training Plan ==="
echo "  DATA_DIR    = ${DATA_DIR}"
echo "  OUT_DIR     = ${BENCH_DIR}/${OUT_DIR}"
echo "  MODELS      = ${MODELS[*]}"
echo "  MAX_SCENES  = ${MAX_SCENES} | MAX_PATCHES = ${MAX_PATCHES}"
echo "  EPOCHS      = ${EPOCHS} | BATCH_SIZE = ${BATCH_SIZE} | BASE_CH = ${BASE_CH} | LR = ${LR}"
echo "  MAX_VRAM_GB = ${MAX_VRAM_GB} GB"
echo "  RESUME      = enabled (no --no-resume)"
echo ""

for m in "${MODELS[@]}"; do
    echo "=== Starting / Resuming Model: ${m} ==="
    check_fs_safe "${BENCH_DIR}/${OUT_DIR}"
    nice -n 5 ionice -c2 -n6 python -u run_benchmark.py \
        --data-dir "${DATA_DIR}" \
        --max-scenes "${MAX_SCENES}" \
        --max-patches "${MAX_PATCHES}" \
        --epochs "${EPOCHS}" \
        --batch-size "${BATCH_SIZE}" \
        --base-ch "${BASE_CH}" \
        --lr "${LR}" \
        --max-vram-gb "${MAX_VRAM_GB}" \
        --models "${m}" \
        --out-dir "${OUT_DIR}"
    sync
    echo "[OK] Finished ${m} and synced to disk."
done

# Build combined comparison report across both completed models
echo "=== Generating Combined 2-Model Comparison Report ==="
check_fs_safe "${BENCH_DIR}/${OUT_DIR}"
nice -n 5 ionice -c2 -n6 python -u run_benchmark.py \
    --data-dir "${DATA_DIR}" \
    --max-scenes "${MAX_SCENES}" \
    --max-patches "${MAX_PATCHES}" \
    --epochs "${EPOCHS}" \
    --batch-size "${BATCH_SIZE}" \
    --base-ch "${BASE_CH}" \
    --lr "${LR}" \
    --max-vram-gb "${MAX_VRAM_GB}" \
    --models "${MODELS[@]}" \
    --out-dir "${OUT_DIR}"
sync
echo "[DONE] Full top-2 benchmark finished cleanly in ${BENCH_DIR}/${OUT_DIR}/"

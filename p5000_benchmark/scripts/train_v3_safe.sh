#!/usr/bin/env bash
set -euo pipefail

# Fine-tune proposed_swin_cgan_v3 from proposed_swin_cgan_v2_best.pt
#   - 8 epochs @ lr=8e-5 (gentle cosine decay)
#   - Boosted NDVI loss weight (0.30) to beat v1 NDVI (0.0973) while keeping/improving PSNR (>30 dB), SSIM, SAM, MAE
#   - Preserves all 4 completed models in outputs_phase1_20s/completed_models.json

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="$(dirname "${SCRIPT_DIR}")"
BASE_DIR="$(dirname "${BENCH_DIR}")"

DATA_DIR="${DATA_DIR:-${BASE_DIR}}"
OUT_DIR="${OUT_DIR:-outputs_phase1_20s}"
MAX_SCENES="${MAX_SCENES:-20}"
MAX_PATCHES="${MAX_PATCHES:-2000}"
EPOCHS="${EPOCHS:-8}"
BATCH_SIZE="${BATCH_SIZE:-8}"
BASE_CH="${BASE_CH:-48}"
LR="${LR:-8e-5}"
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

echo "=== V3 Fine-Tune Pre-flight Safety Checks ==="
check_fs_safe "${BENCH_DIR}/${OUT_DIR}"

# shellcheck disable=SC1091
source "${BASE_DIR}/venv/bin/activate"
cd "${BENCH_DIR}"

python3 - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA is NOT available!"
print(f"[SAFE] CUDA OK -> {torch.cuda.get_device_name(0)}")
PY

echo "=== Fine-tuning proposed_swin_cgan_v3 from v2_best (epochs=${EPOCHS}, batch_size=${BATCH_SIZE}, lr=${LR}) ==="
nice -n 5 ionice -c2 -n6 python -u run_benchmark.py \
    --data-dir "${DATA_DIR}" \
    --max-scenes "${MAX_SCENES}" \
    --max-patches "${MAX_PATCHES}" \
    --epochs "${EPOCHS}" \
    --batch-size "${BATCH_SIZE}" \
    --base-ch "${BASE_CH}" \
    --lr "${LR}" \
    --max-vram-gb "${MAX_VRAM_GB}" \
    --models dsen2_cr sar_opt_cgan proposed_swin_cgan proposed_swin_cgan_v2 proposed_swin_cgan_v3 \
    --out-dir "${OUT_DIR}"
sync
echo "[DONE] V3 fine-tune complete! Updated 5-model table in ${BENCH_DIR}/${OUT_DIR}/benchmark_comparison.md"

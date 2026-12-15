#!/usr/bin/env bash
set -euo pipefail

# Phase 2 Scale-Up: Train winning proposed_swin_cgan_v2 on ALL 41 scenes of ROIs1158_spring
#   - 6,000 train / 1,500 val / 1,500 test patches (3x more data than saturated 20-scene split)
#   - Saves to NEW folder outputs_phase2_full41/ (preserves outputs_phase1_20s/ untouched)
#   - Resumable checkpoints + filesystem safety guards + 14 GB VRAM cap

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="$(dirname "${SCRIPT_DIR}")"
BASE_DIR="$(dirname "${BENCH_DIR}")"

DATA_DIR="${DATA_DIR:-${BASE_DIR}}"
OUT_DIR="${OUT_DIR:-outputs_phase2_full41}"
MAX_SCENES="${MAX_SCENES:-41}"
MAX_PATCHES="${MAX_PATCHES:-6000}"
EPOCHS="${EPOCHS:-12}"
BATCH_SIZE="${BATCH_SIZE:-8}"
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

echo "=== Phase 2 (Full 41-Scene) Pre-flight Safety Checks ==="
check_fs_safe "${BENCH_DIR}/${OUT_DIR}"

# shellcheck disable=SC1091
source "${BASE_DIR}/venv/bin/activate"
cd "${BENCH_DIR}"

python3 - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA is NOT available!"
print(f"[SAFE] CUDA OK -> {torch.cuda.get_device_name(0)}")
PY

echo "=== Training proposed_swin_cgan_v2 (41 scenes, ${MAX_PATCHES} train patches, ${EPOCHS} epochs, bs=${BATCH_SIZE}, lr=${LR}) ==="
nice -n 5 ionice -c2 -n6 python -u run_benchmark.py \
    --data-dir "${DATA_DIR}" \
    --max-scenes "${MAX_SCENES}" \
    --max-patches "${MAX_PATCHES}" \
    --epochs "${EPOCHS}" \
    --batch-size "${BATCH_SIZE}" \
    --base-ch "${BASE_CH}" \
    --lr "${LR}" \
    --max-vram-gb "${MAX_VRAM_GB}" \
    --models proposed_swin_cgan_v2 \
    --out-dir "${OUT_DIR}"
sync
echo "[DONE] Phase 2 (41-scene) training complete! Results in ${BENCH_DIR}/${OUT_DIR}/"

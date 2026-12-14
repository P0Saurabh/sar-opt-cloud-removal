#!/usr/bin/env bash
set -euo pipefail

# Safe, resumable full-dataset (all 41 scenes) trainer for the single best baseline model:
#   dsen2_cr (Rank #1 baseline)
#
# Safety guards:
#   - Verifies root filesystem is mounted rw (not emergency_ro) + real write probe
#   - Checks minimum free disk space (>= 5 GB)
#   - Caps Quadro P5000 VRAM at 14 GB (--max-vram-gb 14) to leave 2 GB headroom
#   - Refuses to silently fall back to CPU if CUDA is unavailable
#   - Runs resumable checkpoints (no --no-resume) + `sync` on completion
#   - Uses gentle CPU/I/O scheduling (nice/ionice)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="$(dirname "${SCRIPT_DIR}")"
BASE_DIR="$(dirname "${BENCH_DIR}")"

DATA_DIR="${DATA_DIR:-${BASE_DIR}}"
OUT_DIR="${OUT_DIR:-outputs_full_dsen2}"
MAX_SCENES="${MAX_SCENES:-41}"
MAX_PATCHES="${MAX_PATCHES:-25000}"
EPOCHS="${EPOCHS:-10}"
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

echo "=== Training Plan (1 Best Baseline Model) ==="
echo "  MODEL       = dsen2_cr"
echo "  DATA_DIR    = ${DATA_DIR}"
echo "  OUT_DIR     = ${BENCH_DIR}/${OUT_DIR}"
echo "  MAX_SCENES  = ${MAX_SCENES} | MAX_PATCHES = ${MAX_PATCHES}"
echo "  EPOCHS      = ${EPOCHS} | BATCH_SIZE = ${BATCH_SIZE} | BASE_CH = ${BASE_CH} | LR = ${LR}"
echo "  MAX_VRAM_GB = ${MAX_VRAM_GB} GB"
echo "  RESUME      = enabled"
echo ""

nice -n 5 ionice -c2 -n6 python -u run_benchmark.py \
    --data-dir "${DATA_DIR}" \
    --max-scenes "${MAX_SCENES}" \
    --max-patches "${MAX_PATCHES}" \
    --epochs "${EPOCHS}" \
    --batch-size "${BATCH_SIZE}" \
    --base-ch "${BASE_CH}" \
    --lr "${LR}" \
    --max-vram-gb "${MAX_VRAM_GB}" \
    --models dsen2_cr \
    --out-dir "${OUT_DIR}"

sync
echo "[DONE] Full dsen2_cr run finished cleanly in ${BENCH_DIR}/${OUT_DIR}/"

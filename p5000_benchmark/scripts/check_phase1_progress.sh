#!/usr/bin/env bash
set -euo pipefail

# Live status, epoch %, ETA, and filesystem safety viewer for Phase 1 on shavak.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="$(dirname "${SCRIPT_DIR}")"
OUT_DIR="${BENCH_DIR}/outputs_phase1_20s"
LOG_FILE="${BENCH_DIR}/train_phase1.log"

echo "=== Filesystem Safety ==="
mount_pt="$(df -P "${BENCH_DIR}" | tail -n 1 | awk '{print $6}')"
grep -E " ${mount_pt} " /proc/mounts | head -n 1 || true
df -h "${BENCH_DIR}" | tail -n 1

echo ""
echo "=== GPU Status ==="
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader 2>/dev/null || echo "nvidia-smi unavailable"

echo ""
echo "=== Active Training Process ==="
MAIN_PID="$(ps -ef | grep "[r]un_benchmark.py" | awk 'NR==1{print $2}' || true)"
if [ -n "${MAIN_PID}" ]; then
    ELAPSED="$(ps -p "${MAIN_PID}" -o etime= | tr -d ' ')"
    CPU="$(ps -p "${MAIN_PID}" -o %cpu= | tr -d ' ')"
    MODEL="$(ps -p "${MAIN_PID}" -o args= | grep -oE '(dsen2_cr|sar_opt_cgan|proposed_swin_cgan)' | head -n 1 || echo '?')"
    echo "RUNNING | Model=${MODEL} | PID=${MAIN_PID} | Elapsed=${ELAPSED} | CPU=${CPU}%"
else
    echo "NOT RUNNING (finished or stopped)"
fi

echo ""
echo "=== Completed Models Summary ==="
if [ -f "${OUT_DIR}/completed_models.json" ]; then
    python3 - "${OUT_DIR}/completed_models.json" <<'PY'
import json, sys
data = json.load(open(sys.argv[1], "r", encoding="utf-8"))
for k, v in data.items():
    r = v["result"]
    print(f"  [DONE] {k:20s} | MAE={r['MAE']:.4f} | SAM={r['SAM']:.3f} | PSNR={r['PSNR']:.2f} | SSIM={r['SSIM']:.3f} | NDVI={r['NDVI_Err']:.4f}")
PY
else
    echo "  (none completed yet)"
fi

echo ""
echo "=== Latest Live Log (last 18 lines) ==="
if [ -f "${LOG_FILE}" ]; then
    tail -n 18 "${LOG_FILE}"
else
    echo "No log file at ${LOG_FILE}"
fi

if [ -f "${OUT_DIR}/benchmark_comparison.md" ]; then
    echo ""
    echo "=== Final Phase 1 Comparison Table ==="
    cat "${OUT_DIR}/benchmark_comparison.md"
fi

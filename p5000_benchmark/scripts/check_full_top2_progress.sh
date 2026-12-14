#!/usr/bin/env bash
set -euo pipefail

# Live status & safety viewer for the full-data top-2 run on shavak.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="$(dirname "${SCRIPT_DIR}")"
OUT_DIR="${BENCH_DIR}/${OUT_DIR:-outputs_full_top2}"
LOG_FILE="${BENCH_DIR}/${LOG_FILE:-train_full_top2.log}"

echo "=== Filesystem Safety ==="
mount_pt="$(df -P "${BENCH_DIR}" | tail -n 1 | awk '{print $6}')"
grep -E " ${mount_pt} " /proc/mounts | head -n 1 || true
df -h "${BENCH_DIR}" | tail -n 1

echo ""
echo "=== GPU Status ==="
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader 2>/dev/null || echo "nvidia-smi unavailable"

echo ""
echo "=== Active Training Processes ==="
ps -ef | grep "[r]un_benchmark.py" | awk '{print "PID=" $2, "CPU=" $4 "%", "TIME=" $7, $8, $9}' || echo "None (finished or stopped)"

echo ""
echo "=== Latest Log (last 25 lines) ==="
if [ -f "${LOG_FILE}" ]; then
    tail -n 25 "${LOG_FILE}"
else
    echo "No log file at ${LOG_FILE}"
fi

if [ -f "${OUT_DIR}/completed_models.json" ]; then
    echo ""
    echo "=== Completed Models Summary ==="
    python3 - "${OUT_DIR}/completed_models.json" <<'PY'
import json
import sys

with open(sys.argv[1], "r", encoding="utf-8") as f:
    data = json.load(f)
for k, v in data.items():
    r = v["result"]
    print(f"  {k:20s} | MAE={r['MAE']:.4f} | SAM={r['SAM']:.3f} | PSNR={r['PSNR']:.2f} | SSIM={r['SSIM']:.3f} | NDVI={r['NDVI_Err']:.4f}")
PY
fi

if [ -f "${OUT_DIR}/benchmark_comparison.md" ]; then
    echo ""
    echo "=== Benchmark Table ==="
    cat "${OUT_DIR}/benchmark_comparison.md"
fi

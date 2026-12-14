#!/usr/bin/env bash
set -euo pipefail

# Dedicated progress & safety monitor for the full-dataset dsen2_cr run on shavak.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="$(dirname "${SCRIPT_DIR}")"
OUT_DIR="${BENCH_DIR}/outputs_full_dsen2"
LOG_FILE="${BENCH_DIR}/train_full_dsen2.log"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-10}"

echo "=== Filesystem Safety ==="
mount_pt="$(df -P "${BENCH_DIR}" | tail -n 1 | awk '{print $6}')"
grep -E " ${mount_pt} " /proc/mounts | head -n 1 || true
df -h "${BENCH_DIR}" | tail -n 1

echo ""
echo "=== GPU Status ==="
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader 2>/dev/null || echo "nvidia-smi unavailable"

echo ""
echo "=== Active dsen2_cr Process ==="
MAIN_PID="$(ps -ef | grep "[r]un_benchmark.py" | grep "dsen2_cr" | awk 'NR==1{print $2}' || true)"
if [ -n "${MAIN_PID}" ]; then
    ELAPSED="$(ps -p "${MAIN_PID}" -o etime= | tr -d ' ')"
    CPU="$(ps -p "${MAIN_PID}" -o %cpu= | tr -d ' ')"
    echo "RUNNING | PID=${MAIN_PID} | Elapsed=${ELAPSED} | CPU=${CPU}%"
else
    echo "NOT RUNNING (finished or stopped)"
fi

echo ""
echo "=== Epoch Progress & ETA ==="
DONE_EPOCHS=0
if [ -f "${OUT_DIR}/dsen2_cr_last.pt" ]; then
    python3 - "${OUT_DIR}/dsen2_cr_last.pt" "${TOTAL_EPOCHS}" <<'PY'
import sys, torch
ckpt = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
total = int(sys.argv[2])
ep = int(ckpt.get("epoch", 0))
best = float(ckpt.get("best_psnr", -1.0))
pct = (ep / max(1, total)) * 100.0
print(f"Saved epoch checkpoint: {ep}/{total} ({pct:.1f}%) | Best Val PSNR: {best:.2f} dB")
for h in ckpt.get("history", [])[-5:]:
    print(f"  Epoch {int(h['epoch']):02d}/{total} | Loss: {h['train_loss']:.4f} | Val PSNR: {h['val_psnr']:.2f} dB | SSIM: {h['val_ssim']:.3f} | SAM: {h['val_sam']:.2f} | MAE: {h['val_mae']:.4f}")
PY
    DONE_EPOCHS=1
elif [ -f "${OUT_DIR}/dsen2_cr_history.csv" ]; then
    echo "Completed history (last 5 rows):"
    tail -n 5 "${OUT_DIR}/dsen2_cr_history.csv"
    DONE_EPOCHS=1
else
    echo "Still inside Epoch 01/${TOTAL_EPOCHS} (first checkpoint saves when Epoch 1 finishes)."
    echo "Estimated pace on Quadro P5000 (21,010 train + 4,410 val): ~15-25 min/epoch (~2.5-4 hours total for ${TOTAL_EPOCHS} epochs)."
fi

echo ""
echo "=== Latest Log (last 15 lines) ==="
if [ -f "${LOG_FILE}" ]; then
    tail -n 15 "${LOG_FILE}"
else
    echo "No log file at ${LOG_FILE}"
fi

if [ -f "${OUT_DIR}/benchmark_comparison.md" ]; then
    echo ""
    echo "=== Final Results ==="
    cat "${OUT_DIR}/benchmark_comparison.md"
fi

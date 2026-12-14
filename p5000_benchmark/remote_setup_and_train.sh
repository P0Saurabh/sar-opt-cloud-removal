#!/usr/bin/env bash
set -euo pipefail

# Auto-detect the exact pgcpai.group10 directory wherever it resides on the Ubuntu server
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(dirname "${SCRIPT_DIR}")"
BENCH_DIR="${SCRIPT_DIR}"
VENV_DIR="${BASE_DIR}/venv"

# Auto-detect dataset root if not explicitly passed
if [ -n "${1:-}" ]; then
    DATA_DIR="$1"
elif [ -d "${BASE_DIR}/data/ROIs1158_spring_s1" ] || [ -d "${BASE_DIR}/data/ROIs1158_spring" ]; then
    DATA_DIR="${BASE_DIR}/data"
else
    DATA_DIR="${BASE_DIR}"
fi

MAX_SCENES="${2:-10}"
MAX_PATCHES="${3:-600}"
EPOCHS="${4:-10}"
BATCH_SIZE="${5:-8}"
SYNTH_FLAG="${6:-}"

echo "Using BASE_DIR=${BASE_DIR} | DATA_DIR=${DATA_DIR}"

mkdir -p "${BASE_DIR}" "${BENCH_DIR}"
cd "${BASE_DIR}"

echo "[1/5] Creating isolated Python virtual environment in ${VENV_DIR}..."
if [ ! -d "${VENV_DIR}" ]; then
    python3 -m venv "${VENV_DIR}"
fi
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
python -m pip install --upgrade pip setuptools wheel -q

echo "[2/5] Checking/installing PyTorch + dependencies in ${VENV_DIR}..."
if python -c "import torch, rasterio, numpy, matplotlib; assert torch.cuda.is_available()" 2>/dev/null; then
    echo "Environment already verified (torch + CUDA + rasterio + matplotlib); skipping pip install."
else
    CUDA_VER=$(nvidia-smi 2>/dev/null | grep -oE "CUDA Version: [0-9]+\.[0-9]+" | awk '{print $3}' | head -n1 || echo "")
    echo "Detected driver CUDA Version: ${CUDA_VER:-none}"

    if [ -n "${CUDA_VER}" ]; then
        CUDA_MAJOR=$(echo "${CUDA_VER}" | cut -d. -f1)
        CUDA_MINOR=$(echo "${CUDA_VER}" | cut -d. -f2)
        if [ "${CUDA_MAJOR}" -gt 12 ] || { [ "${CUDA_MAJOR}" -eq 12 ] && [ "${CUDA_MINOR}" -ge 4 ]; }; then
            TORCH_INDEX="https://download.pytorch.org/whl/cu124"
        elif [ "${CUDA_MAJOR}" -eq 12 ] && [ "${CUDA_MINOR}" -ge 1 ]; then
            TORCH_INDEX="https://download.pytorch.org/whl/cu121"
        else
            TORCH_INDEX="https://download.pytorch.org/whl/cu118"
        fi
        echo "Installing PyTorch 2.5.1 from ${TORCH_INDEX} (Pascal sm_61 / P5000 compatible)..."
        pip install --no-cache-dir "torch==2.5.1" --index-url "${TORCH_INDEX}"
    else
        echo "No NVIDIA GPU detected; installing CPU PyTorch..."
        pip install --no-cache-dir "torch==2.5.1"
    fi

    echo "[3/5] Installing geospatial & plotting libraries (pinned numpy<2.0 to avoid ABI conflicts)..."
    pip install --no-cache-dir -r "${BENCH_DIR}/requirements.txt"
fi

echo "[4/5] Verifying imports and CUDA kernel execution..."
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ] && command -v nvidia-smi >/dev/null 2>&1; then
    BEST_GPU=$(nvidia-smi --query-gpu=index,memory.total --format=csv,noheader,nounits | sort -t',' -k2 -nr | head -n1 | cut -d',' -f1 | tr -d ' ')
    if [ -n "${BEST_GPU}" ]; then
        export CUDA_VISIBLE_DEVICES="${BEST_GPU}"
        echo "Auto-selected GPU index ${CUDA_VISIBLE_DEVICES} (largest VRAM: Quadro P5000)"
    fi
fi
python - <<'PY'
import numpy, rasterio, matplotlib, torch
print("numpy:", numpy.__version__, "| rasterio:", rasterio.__version__, "| torch:", torch.__version__)
if torch.cuda.is_available():
    dev = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    print(f"CUDA OK -> {dev} (compute capability {cap[0]}.{cap[1]})")
    x = torch.randn(1, 13, 32, 32, device="cuda")
    w = torch.nn.Conv2d(13, 13, 3, padding=1).cuda()
    y = w(x)
    print("GPU conv2d smoke test OK:", tuple(y.shape))
else:
    print("WARNING: CUDA not available, running on CPU.")
PY

if [ "${SYNTH_FLAG}" = "--setup-only" ]; then
    echo "Setup and CUDA verification complete!"
    exit 0
fi

echo "[5/5] Starting P5000 benchmark training in ${BENCH_DIR}..."
cd "${BENCH_DIR}"
python run_benchmark.py \
    --data-dir "${DATA_DIR}" \
    --max-scenes "${MAX_SCENES}" \
    --max-patches "${MAX_PATCHES}" \
    --epochs "${EPOCHS}" \
    --batch-size "${BATCH_SIZE}" \
    --max-vram-gb 0 \
    ${SYNTH_FLAG}

echo "Done! Results saved to ${BENCH_DIR}/outputs/"

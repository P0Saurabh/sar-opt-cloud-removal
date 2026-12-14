#!/usr/bin/env bash
set -euo pipefail

# Build (if missing) a balanced ~1 GB subset from extracted ROIs1158_spring_* data
# and train all 3 models: dsen2_cr, sar_opt_cgan, proposed_swin_cgan.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="$(dirname "${SCRIPT_DIR}")"
BASE_DIR="$(dirname "${BENCH_DIR}")"

SRC_DATA_DIR="${SRC_DATA_DIR:-${BASE_DIR}}"
SUBSET_DIR="${SUBSET_DIR:-${BASE_DIR}/data_1gb}"
OUT_DIR="${OUT_DIR:-outputs_1gb}"
N_SCENES="${N_SCENES:-10}"
PATCHES_PER_SCENE="${PATCHES_PER_SCENE:-27}"
EPOCHS="${EPOCHS:-10}"
BATCH_SIZE="${BATCH_SIZE:-8}"
BASE_CH="${BASE_CH:-48}"
LR="${LR:-3e-4}"

if [ ! -d "${SUBSET_DIR}/ROIs1158_spring_s1" ]; then
    echo "[1/3] Creating ~1 GB subset in ${SUBSET_DIR} from ${SRC_DATA_DIR}..."
    python3 - "${SRC_DATA_DIR}" "${SUBSET_DIR}" "${N_SCENES}" "${PATCHES_PER_SCENE}" <<'PY'
import glob
import os
import shutil
import sys

src_root = sys.argv[1]
out_root = sys.argv[2]
n_scenes = int(sys.argv[3])
patches_per_scene = int(sys.argv[4])

s1_root = os.path.join(src_root, "ROIs1158_spring_s1")
s2_root = os.path.join(src_root, "ROIs1158_spring_s2")
s2c_root = os.path.join(src_root, "ROIs1158_spring_s2_cloudy")

s1_dirs = sorted(glob.glob(os.path.join(s1_root, "s1_*")))
if len(s1_dirs) < n_scenes:
    n_scenes = len(s1_dirs)
if n_scenes == 0:
    raise SystemExit(f"No s1_* scenes found in {s1_root}")

idxs = [int(round(i * (len(s1_dirs) - 1) / max(1, n_scenes - 1))) for i in range(n_scenes)]
chosen_dirs = [s1_dirs[i] for i in idxs]

total_bytes = 0
total_triplets = 0
for s1_dir in chosen_dirs:
    sid = os.path.basename(s1_dir).split("_", 1)[1]
    s2_dir = os.path.join(s2_root, f"s2_{sid}")
    s2c_dir = os.path.join(s2c_root, f"s2_cloudy_{sid}")
    if not (os.path.isdir(s2_dir) and os.path.isdir(s2c_dir)):
        print(f"  [SKIP] scene {sid} (missing s2 or s2_cloudy)")
        continue

    valid = []
    for s1_path in sorted(glob.glob(os.path.join(s1_dir, "*.tif"))):
        pid = os.path.basename(s1_path).split("_p")[-1]
        s2_path = os.path.join(s2_dir, f"ROIs1158_spring_s2_{sid}_p{pid}")
        s2c_path = os.path.join(s2c_dir, f"ROIs1158_spring_s2_cloudy_{sid}_p{pid}")
        if os.path.isfile(s2_path) and os.path.isfile(s2c_path):
            valid.append((s1_path, s2_path, s2c_path))

    if len(valid) <= patches_per_scene:
        selected = valid
    else:
        p_idxs = [int(round(i * (len(valid) - 1) / max(1, patches_per_scene - 1))) for i in range(patches_per_scene)]
        selected = [valid[i] for i in p_idxs]

    out_s1 = os.path.join(out_root, "ROIs1158_spring_s1", f"s1_{sid}")
    out_s2 = os.path.join(out_root, "ROIs1158_spring_s2", f"s2_{sid}")
    out_s2c = os.path.join(out_root, "ROIs1158_spring_s2_cloudy", f"s2_cloudy_{sid}")
    os.makedirs(out_s1, exist_ok=True)
    os.makedirs(out_s2, exist_ok=True)
    os.makedirs(out_s2c, exist_ok=True)

    for s1_p, s2_p, s2c_p in selected:
        for src, dst_dir in ((s1_p, out_s1), (s2_p, out_s2), (s2c_p, out_s2c)):
            dst = os.path.join(dst_dir, os.path.basename(src))
            shutil.copy2(src, dst)
            total_bytes += os.path.getsize(dst)
        total_triplets += 1
    print(f"  Scene {sid}: {len(selected)} triplets")

print(f"Subset ready -> {total_triplets} triplets ({total_triplets * 3} .tif) | {total_bytes / (1024**3):.3f} GiB")
PY
else
    echo "[1/3] Reusing existing ~1 GB subset at ${SUBSET_DIR}"
fi

# shellcheck disable=SC1091
source "${BASE_DIR}/venv/bin/activate"
cd "${BENCH_DIR}"

if [ -z "${CUDA_VISIBLE_DEVICES:-}" ] && command -v nvidia-smi >/dev/null 2>&1; then
    BEST_GPU=$(nvidia-smi --query-gpu=index,memory.total --format=csv,noheader,nounits | sort -t',' -k2 -nr | head -n1 | cut -d',' -f1 | tr -d ' ')
    [ -n "${BEST_GPU}" ] && export CUDA_VISIBLE_DEVICES="${BEST_GPU}"
fi

echo "[2/3] Training all 3 models (dsen2_cr, sar_opt_cgan, proposed_swin_cgan) on ${SUBSET_DIR}..."
python run_benchmark.py \
    --data-dir "${SUBSET_DIR}" \
    --max-scenes "${N_SCENES}" \
    --max-patches 1000 \
    --epochs "${EPOCHS}" \
    --batch-size "${BATCH_SIZE}" \
    --base-ch "${BASE_CH}" \
    --lr "${LR}" \
    --max-vram-gb 0 \
    --models dsen2_cr sar_opt_cgan proposed_swin_cgan \
    --out-dir "${OUT_DIR}" \
    "$@"

echo "[3/3] Done! Results saved to ${BENCH_DIR}/${OUT_DIR}/"

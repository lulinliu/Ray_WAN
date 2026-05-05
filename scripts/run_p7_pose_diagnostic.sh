#!/bin/bash
# Pose multiplier diagnostic: take step_1000 ckpt, run inference with pose
# features scaled by various multipliers.  Shows whether weak pose conditioning
# is the reason rear views look "front-like".
# Usage: bash scripts/run_p7_pose_diagnostic.sh <gpu_id> <multiplier1> [<multiplier2> ...]

set -euo pipefail

GPU_ID="${1:?gpu_id required}"
shift
MULTIPLIERS=("$@")
if [ ${#MULTIPLIERS[@]} -eq 0 ]; then
  echo "usage: $0 <gpu_id> <m1> [<m2> ...]"
  exit 1
fi

REPO="${REPO_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
PYTHON="${PYTHON_BIN:-python}"
P7_CKPT="${P7_CKPT:?set P7_CKPT to a P7 step_NNNNNNNN/ dir}"
LATENT_CACHE="${LATENT_CACHE:-$REPO/cache/latent_t41_stride4_v1}"
TEXT_CACHE="${TEXT_CACHE:?set TEXT_CACHE to the text-embedding cache dir (contains null.pt)}"
WAN_DIR="${WAN_DIR:-$REPO/checkpoints/Wan2.1-VACE-1.3B}"
OUT_ROOT="${OUT_ROOT:-$REPO/outputs/p7_smoke_inference}"

cd "$REPO"

for MULT in "${MULTIPLIERS[@]}"; do
  OUT="$OUT_ROOT/step_1000_modeGT_pose${MULT}x"
  if [ -f "$OUT/summary.json" ]; then
    echo "[skip] $OUT already done"
    continue
  fi
  rm -rf "$OUT"
  mkdir -p "$OUT"
  echo "===== pose_multiplier=$MULT gpu=$GPU_ID =====" | tee -a "$OUT_ROOT/posediag_gpu${GPU_ID}.log"
  CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON" -u -m ray_wan.scripts.inference_p7_smoke \
    --config stage_a41_p7_vace_1p3b \
    --checkpoint-dir "$P7_CKPT" \
    --output-dir "$OUT" \
    --wan21-vace-dir "$WAN_DIR" \
    --latent-cache-root "$LATENT_CACHE" \
    --text-emb-cache-root "$TEXT_CACHE" \
    --cross-input-mode GT \
    --num-steps 10 \
    --start-sigma 1.0 \
    --guide-scale 3.5 \
    --shared-noise-alpha 0.5 \
    --pose-multiplier "$MULT" \
    --device cuda 2>&1 | tee -a "$OUT_ROOT/posediag_gpu${GPU_ID}.log"
done
echo "===== pose diag gpu=$GPU_ID done =====" | tee -a "$OUT_ROOT/posediag_gpu${GPU_ID}.log"

#!/bin/bash
# Run P7 inference smoke across 5 ckpts × 2 modes.
# GPU 4: Mode A (GT cross), GPU 5: Mode B (generated cross via P6.5 v1).
# Usage: bash scripts/run_p7_inference_sweep.sh <gpu_id> <mode>
#   gpu_id: 4 or 5
#   mode:   GT or generated

set -euo pipefail

GPU_ID="${1:?gpu_id required (4 or 5)}"
MODE="${2:?mode required (GT or generated)}"

REPO="${REPO_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
PYTHON="${PYTHON_BIN:-python}"
P7_CKPT_ROOT="${P7_CKPT_ROOT:?set P7_CKPT_ROOT to a dir containing step_NNNNNNNN/ subdirs}"
P65_CKPT_DIR="${P65_CKPT_DIR:?set P65_CKPT_DIR to a P6.5 v1 step_NNNNNNNN/ dir for cascaded mode}"
LATENT_CACHE="${LATENT_CACHE:-$REPO/cache/latent_t41_stride4_v1}"
TEXT_CACHE="${TEXT_CACHE:?set TEXT_CACHE to the text-embedding cache dir (contains null.pt)}"
WAN_DIR="${WAN_DIR:-$REPO/checkpoints/Wan2.1-VACE-1.3B}"
OUT_ROOT="${OUT_ROOT:-$REPO/outputs/p7_smoke_inference}"

cd "$REPO"

for STEP in 200 400 600 800 1000; do
  STEP_PADDED=$(printf "%08d" "$STEP")
  CKPT="$P7_CKPT_ROOT/step_${STEP_PADDED}"
  OUT="$OUT_ROOT/step_${STEP}_mode${MODE}"
  if [ -f "$OUT/summary.json" ]; then
    echo "[skip] $OUT already done"
    continue
  fi
  rm -rf "$OUT"
  mkdir -p "$OUT"
  echo "===== step=$STEP mode=$MODE gpu=$GPU_ID =====" | tee -a "$OUT_ROOT/sweep_gpu${GPU_ID}.log"
  EXTRA=()
  if [ "$MODE" == "generated" ]; then
    EXTRA+=(--p65-checkpoint-dir "$P65_CKPT_DIR")
  fi
  CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON" -u -m ray_wan.scripts.inference_p7_smoke \
    --config stage_a41_p7_vace_1p3b \
    --checkpoint-dir "$CKPT" \
    --output-dir "$OUT" \
    --wan21-vace-dir "$WAN_DIR" \
    --latent-cache-root "$LATENT_CACHE" \
    --text-emb-cache-root "$TEXT_CACHE" \
    --cross-input-mode "$MODE" \
    --num-steps 10 \
    --start-sigma 1.0 \
    --guide-scale 3.5 \
    --shared-noise-alpha 0.5 \
    "${EXTRA[@]}" \
    --device cuda 2>&1 | tee -a "$OUT_ROOT/sweep_gpu${GPU_ID}.log"
done
echo "===== sweep gpu=$GPU_ID mode=$MODE done =====" | tee -a "$OUT_ROOT/sweep_gpu${GPU_ID}.log"

#!/usr/bin/env bash
set -euo pipefail

# Turnkey target-following SmolVLA v3 pipeline on RunPod (zero IK, zero depth at runtime):
#   1. Optionally collect fresh wide-gripper + descend_push recovery runs (seeds 2000..).
#   2. Train 14-dim InteractToken + 4x Target Fovea (camera3) SmolVLA on C,D action-step slices.
#   3. Run open-loop + closed-loop Counterfactual Obedience Gate.
#   4. Run 20-seed unseen benchmark (10000..10019) with live 30 Hz wrist tracking & HOME clearing.

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_DIR"

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export HF_HOME="${HF_HOME:-/workspace/.cache/huggingface}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/workspace/.cache/uv}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

RAW_BATCH1="${RAW_BATCH1:-/workspace/raw/batch1}"
RAW_BATCH2="${RAW_BATCH2:-/workspace/raw/batch2_descend_recovery}"
COLLECT_NEW_N="${COLLECT_NEW_N:-100}"
COLLECT_SEED_START="${COLLECT_SEED_START:-2000}"
WIDE_GRIPPER="${WIDE_GRIPPER:-0}"

# Warm-start from stage2-008500 (or set BASE_MODEL=urichard132/so101-smolvla-interact-poc-003000 to continue).
BASE_MODEL="${BASE_MODEL:-urichard132/so101-smolvla-stage2-008500}"
STEPS="${STEPS:-8000}"
SAVE_FREQ="${SAVE_FREQ:-2000}"
OUT_TRAIN="${OUT_TRAIN:-/workspace/checkpoints/smolvla_interact_v3}"
OUT_EVAL="${OUT_EVAL:-/workspace/evals/interact_v3_20seed}"

RAW_ROOTS=("$RAW_BATCH1")

if [ "$COLLECT_NEW_N" -gt 0 ]; then
    WIDE_FLAG=()
    if [ "$WIDE_GRIPPER" = "1" ]; then
        WIDE_FLAG+=(--wide-gripper)
    fi
    echo "=== [1/4] Collecting $COLLECT_NEW_N descend_push + DART recovery raw runs -> $RAW_BATCH2 ==="
    uv run collect-raw \
        --task order_packing \
        --mode continuous \
        --perturb auto \
        "${WIDE_FLAG[@]}" \
        --seed-start "$COLLECT_SEED_START" \
        --n "$COLLECT_NEW_N" \
        --out "$RAW_BATCH2" \
        --gl egl
fi

if [ -d "$RAW_BATCH2" ]; then
    RAW_ROOTS+=("$RAW_BATCH2")
fi

echo "=== [2/4] Training Target-Following SmolVLA v3 (${STEPS} steps, copies=C,D, 640x480 + fovea camera3) ==="
uv run python scripts/train_interact_direct.py \
    --raw-root "${RAW_ROOTS[@]}" \
    --base-model "$BASE_MODEL" \
    --output-dir "$OUT_TRAIN" \
    --copies "C,D" \
    --steps "$STEPS" \
    --save-freq "$SAVE_FREQ" \
    --batch-size 8 \
    --grad-accum 2 \
    --lr 5e-5 \
    --state-proj-lr-mult 15.0 \
    --scene-dropout-prob 0.15 \
    --decode-width 640 \
    --decode-height 480 \
    --pool-runs 3 \
    --steps-per-pool 100

STEP_PAD="$(printf '%06d' "$STEPS")"
CKPT_DIR="$OUT_TRAIN/checkpoints/${STEP_PAD}/pretrained_model"

echo "=== [3/4] Running Open-Loop + Closed-Loop Counterfactual Obedience Gate on $CKPT_DIR ==="
mkdir -p "$OUT_EVAL"
uv run python scripts/probe_interact_obedience.py \
    --smolvla "$CKPT_DIR" \
    --seed 10000 \
    --closed-loop \
    --out "$OUT_EVAL/probe_${STEP_PAD}.json"

echo "=== [4/4] Running 20-Seed Unseen Benchmark (10000..10019, alpha=0.0, zero IK, zero depth) ==="
SEEDS_20="$(seq -s, 10000 10019)"
uv run python scripts/eval_interact_harness.py \
    --seeds "$SEEDS_20" \
    --smolvla "$CKPT_DIR" \
    --out-dir "$OUT_EVAL" \
    --video-seeds "10000,10001,10002,10018"

echo "=== PIPELINE COMPLETE: results saved in $OUT_EVAL ==="

#!/usr/bin/env bash
set -euo pipefail

# One-click Chapter 3 FULL GPU Benchmark Suite (Aligned with Finalized Experiment Manual)
# Usage:
#   MODEL_PATH=/root/vlm/Qwen2.5-VL-7B-Instruct DATA_DIR=/root/vlm_data/datasets OUT_DIR=outputs/ch3_gpu_v2 bash scripts/run_ch3_gpu_full.sh

CONDA_PY="${CONDA_PY:-/usr/local/miniconda3/envs/py312/bin/python}"
if [ -d "/root/vlm/Qwen2.5-VL-7B-Instruct" ]; then
  DEFAULT_MODEL="/root/vlm/Qwen2.5-VL-7B-Instruct"
else
  DEFAULT_MODEL="/root/vlm_data/models/Qwen2.5-VL-7B-Instruct"
fi
MODEL_PATH="${MODEL_PATH:-$DEFAULT_MODEL}"
MODEL_Q3="${MODEL_Q3:-/model/ModelScope/Qwen/Qwen3-VL-8B-Instruct}"
DATA_DIR="${DATA_DIR:-/root/vlm_data/datasets}"
OUT_DIR="${OUT_DIR:-outputs/ch3_gpu_v2}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SCRIPT_DIR"

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$SCRIPT_DIR:$SCRIPT_DIR/src:${PYTHONPATH:-}"

echo "=== [0] Pre-flight GPU environment check & unit tests ==="
"$CONDA_PY" scripts/check_env.py
"$CONDA_PY" -m pytest -v tests/

echo "=== [1] Hard Gate 1 + Gate 2 (SpatialShelf-100% == Full Cache + Fig P1 + Dev-200) ==="
"$CONDA_PY" experiments/ch3/run_dual_gate_check.py \
  --model-q25 "$MODEL_PATH" --data-dir "$DATA_DIR" --out-dir "$OUT_DIR" \
  --p1-sessions 80 --dev-sessions 200 --warmup 5

echo "=== [2] Full Chapter 3 Suite (Tables 3.1 [tight/standard], 3.2 [Diag-80 RAUC], 3.4, Fig 3.5, 3.3 MMDU) ==="
"$CONDA_PY" experiments/ch3/run_ch3_gpu_suite.py \
  --model-q25 "$MODEL_PATH" --model-q3 "$MODEL_Q3" \
  --data-dir "$DATA_DIR" --out-dir "$OUT_DIR" \
  --vqa-sessions 1000 --convbench-sessions 577 \
  --ocr-sessions 400 --oracle-sessions 80 \
  --ablation-sessions 80 --mmdu-q25-sessions 110 --mmdu-q3-sessions 50 \
  --warmup 5 --resume

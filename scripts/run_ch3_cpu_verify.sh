#!/usr/bin/env bash
set -euo pipefail

# Chapter 3 Two-Tier Verification on CPU-only mode (无卡模式, 15 GiB RAM safe)
CONDA_PY="${CONDA_PY:-/usr/local/miniconda3/envs/py312/bin/python}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SCRIPT_DIR"

export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$SCRIPT_DIR:$SCRIPT_DIR/src:${PYTHONPATH:-}"

echo "=== [Tier 1] Running complete pytest mathematical & equivalence suite ==="
"$CONDA_PY" -m pytest -v tests/

echo "=== [Tier 2] Running real pretrained Qwen2.5-VL-3B-Instruct Chapter 3 verification ==="
"$CONDA_PY" experiments/ch3/run_ch3_all.py \
  --model-path "/model/ModelScope/Qwen/Qwen2.5-VL-3B-Instruct" \
  --out-dir "outputs/ch3_cpu_verify" \
  --device cpu \
  --dtype bfloat16 \
  --min-pixels $((64 * 28 * 28)) \
  --max-pixels $((144 * 28 * 28)) \
  --max-sessions 2 \
  --max-new-tokens 16 \
  --tiers standard \
  --oracle-sessions 1 \
  --max-oracle-groups 6 \
  --warmup 1

echo "=== Chapter 3 CPU verification finished cleanly ==="

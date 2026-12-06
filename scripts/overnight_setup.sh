#!/usr/bin/env bash
set -euo pipefail

# Unattended overnight CPU-mode preparation script:
#   1. Reclaims temporary caches and links all local VL models (Qwen2.5-VL-7B & Qwen3-VL-8B/4B)
#   2. Verifies Python 3.12 packages (preserving existing CUDA torch & transformers)
#   3. Downloads & materializes all 6 Chapter 3 official validation datasets under /root/vlm_data/datasets
#   4. Runs lightweight loader checks + pytest unit suite (ZERO VLM benchmark experiments!)
#
# Launch detached so it safely survives SSH disconnect while you sleep:
#   nohup bash /root/vlm/scripts/overnight_setup.sh > /root/vlm_data/overnight_prepare.log 2>&1 < /dev/null &

CONDA_PY="${CONDA_PY:-/usr/local/miniconda3/envs/py312/bin/python}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VLM_DATA_DIR="${VLM_DATA_DIR:-/root/vlm_data}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$SCRIPT_DIR:$SCRIPT_DIR/src:${PYTHONPATH:-}"

cd "$SCRIPT_DIR"
mkdir -p "$VLM_DATA_DIR/models" "$VLM_DATA_DIR/datasets"

echo "======================================================================"
echo "[Overnight Setup] Started at $(date '+%Y-%m-%d %H:%M:%S')"
echo "======================================================================"

echo "=== [1/5] Cleaning pip cache & linking local VL models ==="
rm -rf /root/.cache/pip 2>/dev/null || true

if [ -d "/root/vlm/Qwen2.5-VL-7B-Instruct" ]; then
  if [ -d "$VLM_DATA_DIR/models/Qwen2.5-VL-7B-Instruct" ] && [ ! -L "$VLM_DATA_DIR/models/Qwen2.5-VL-7B-Instruct" ]; then
    rm -rf "$VLM_DATA_DIR/models/Qwen2.5-VL-7B-Instruct"
  fi
  ln -sfn "/root/vlm/Qwen2.5-VL-7B-Instruct" "$VLM_DATA_DIR/models/Qwen2.5-VL-7B-Instruct"
fi

for m in Qwen2.5-VL-3B-Instruct Qwen3-VL-4B-Instruct Qwen3-VL-8B-Instruct; do
  if [ -d "/model/ModelScope/Qwen/$m" ]; then
    ln -sfn "/model/ModelScope/Qwen/$m" "$VLM_DATA_DIR/models/$m"
  fi
done

ls -la "$VLM_DATA_DIR/models"
df -h /

echo "=== [2/5] Verifying Python environment & local model configs (0 weights loaded) ==="
"$CONDA_PY" scripts/check_env.py
"$CONDA_PY" - <<'PY'
from pathlib import Path
from transformers import AutoConfig, AutoProcessor

for name in ["Qwen2.5-VL-7B-Instruct", "Qwen3-VL-8B-Instruct", "Qwen3-VL-4B-Instruct"]:
    p = Path("/root/vlm_data/models") / name
    if not p.exists():
        print(f"  [MISS] {name}")
        continue
    cfg = AutoConfig.from_pretrained(str(p))
    proc = AutoProcessor.from_pretrained(str(p))
    shards = sorted(p.resolve().glob("*.safetensors"))
    total_gb = sum(s.stat().st_size for s in shards) / (1024**3)
    print(f"  [OK] {name}: shards={len(shards)} ({total_gb:.2f} GiB), layers={cfg.text_config.num_hidden_layers}, proc={type(proc).__name__}")
PY

echo "=== [3/5] Downloading & materializing all 6 Chapter 3 validation datasets ==="
"$CONDA_PY" scripts/prepare_ch3_datasets.py --data-dir "$VLM_DATA_DIR/datasets"
rm -rf /tmp/ch3_schema_probe 2>/dev/null || true

echo "=== [4/5] Running lightweight pytest unit & HF-equivalence tests (mock models only) ==="
"$CONDA_PY" -m pytest -v tests/

echo "=== [5/5] Final Disk & Readiness Summary ==="
ls -lh "$VLM_DATA_DIR/datasets"/*.json 2>/dev/null || true
du -sh "$VLM_DATA_DIR/datasets"/* 2>/dev/null || true
df -h /
echo "======================================================================"
echo "[Overnight Setup] ALL DONE at $(date '+%Y-%m-%d %H:%M:%S')"
echo "Ready to switch to GPU mode (有卡模式) and run Chapter 3!"
echo "======================================================================"

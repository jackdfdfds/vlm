#!/usr/bin/env bash
set -euo pipefail

# Idempotent environment setup script for both CPU-only (无卡模式) and GPU (24GB/48GB) instances.
# Preserves existing CUDA PyTorch / Transformers installations.

CONDA_PY="${CONDA_PY:-/usr/local/miniconda3/envs/py312/bin/python}"
CONDA_PIP="${CONDA_PIP:-/usr/local/miniconda3/envs/py312/bin/pip}"
INSTALL_FLASH_ATTN="${INSTALL_FLASH_ATTN:-0}"

if [[ ! -x "$CONDA_PY" ]]; then
  CONDA_PY="$(which python3)"
  CONDA_PIP="$(which pip)"
fi

echo "=== [1/5] Recording baseline PyTorch / Transformers versions ==="
TORCH_VER="$("$CONDA_PY" -c 'import torch; print(torch.__version__)')"
TV_VER="$("$CONDA_PY" -c 'import torchvision; print(torchvision.__version__)')"
TF_VER="$("$CONDA_PY" -c 'import transformers; print(transformers.__version__)')"
echo "Baseline: torch=${TORCH_VER}, torchvision=${TV_VER}, transformers=${TF_VER}"

echo "=== [2/5] Installing Python packages without overwriting torch/transformers ==="
# Write a temporary constraints file to guarantee pip never downgrades/overwrites CUDA torch
CONSTRAINTS="/tmp/vlm_pip_constraints.txt"
cat > "$CONSTRAINTS" <<EOF
torch==${TORCH_VER}
torchvision==${TV_VER}
transformers==${TF_VER}
EOF

"$CONDA_PIP" install --no-input -c "$CONSTRAINTS" \
  datasets modelscope matplotlib seaborn opencv-python-headless \
  tqdm tabulate pyyaml einops rouge-score av packaging requests openpyxl pyarrow

# Install qwen-vl-utils with --no-deps so it never pulls a conflicting CPU torch wheel
"$CONDA_PIP" install --no-input --no-deps qwen-vl-utils
rm -f "$CONSTRAINTS"

echo "=== [3/5] Verifying torch/transformers remained intact ==="
"$CONDA_PY" -c "
import torch, transformers, qwen_vl_utils, datasets, matplotlib, seaborn, cv2, yaml, tabulate, einops
assert torch.__version__ == '${TORCH_VER}', f'torch changed: {torch.__version__}'
assert transformers.__version__ == '${TF_VER}', f'transformers changed: {transformers.__version__}'
print('Verified intact:', torch.__version__, transformers.__version__)
"

echo "=== [4/5] Configuring HF mirror & workspace directories ==="
mkdir -p /root/vlm_data/models /root/vlm_data/datasets
if ! grep -q "HF_ENDPOINT=https://hf-mirror.com" /root/.bashrc 2>/dev/null; then
  {
    echo ""
    echo "# VLM SpatialShelf environment defaults"
    echo "export HF_ENDPOINT=https://hf-mirror.com"
    echo "export VLM_DATA_DIR=/root/vlm_data"
    echo "export TOKENIZERS_PARALLELISM=false"
  } >> /root/.bashrc
fi

if [[ "$INSTALL_FLASH_ATTN" == "1" ]]; then
  echo "=== [4.5/5] Installing flash-attn (GPU mode requested) ==="
  MAX_JOBS=2 "$CONDA_PIP" install --no-input flash-attn --no-build-isolation
fi

echo "=== [5/5] Installing editable vlm-shelf package ==="
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
"$CONDA_PIP" install --no-input --no-deps -e "$SCRIPT_DIR"

echo "=== Environment setup complete ==="
"$CONDA_PY" "$SCRIPT_DIR/scripts/check_env.py"

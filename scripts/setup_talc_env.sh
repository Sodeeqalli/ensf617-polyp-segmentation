#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${1:-polyp-seg}"

# TALC already provides conda as a module.
module load conda/base

if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  conda create -y -n "$ENV_NAME" python=3.10
fi

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

python -m pip install --upgrade pip
# Match the CUDA build expected on the cluster.
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt

python - <<'PY'
import torch
print("Python:", torch.__spec__.origin)
print("Torch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
PY

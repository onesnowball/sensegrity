#!/bin/bash
# One-time environment setup on Great Lakes (run ON the cluster login node).
# Creates ~/venvs/projA_baselines with torch + numpy + scikit-learn.
set -euo pipefail

module purge
module load python/3.11.5 2>/dev/null \
  || module load python3.11-anaconda 2>/dev/null \
  || module load python3.10-anaconda 2>/dev/null \
  || module load python

VENV=~/venvs/projA_baselines
if [ ! -d "$VENV" ]; then
  python -m venv "$VENV"
fi
source "$VENV/bin/activate"
pip install --upgrade pip -q
# cu126 wheels: newest CUDA line that still supports the V100s (sm_70) on the
# gpu partition. Default PyPI wheels are cu130+, which dropped Volta and fail
# with "GET was unable to find an engine" at the first conv.
pip install -q torch --index-url https://download.pytorch.org/whl/cu126
pip install -q numpy scikit-learn
python - <<'EOF'
import torch, sklearn, numpy
print(f"OK: torch {torch.__version__} | sklearn {sklearn.__version__} | numpy {numpy.__version__}")
print(f"CUDA available at runtime on GPU nodes (login node check: {torch.cuda.is_available()})")
EOF
echo "Environment ready: $VENV"

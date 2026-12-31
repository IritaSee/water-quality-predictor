#!/bin/bash
# Latih deep learning di Mac Apple Silicon (GPU Metal). Jalankan: bash run_mac.sh
set -e
cd "$(dirname "$0")"
command -v conda >/dev/null 2>&1 || export PATH="$HOME/miniconda3/bin:$PATH"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda env list | grep -q '^wqtf ' || conda create -y -n wqtf python=3.12
conda activate wqtf
python -m pip install -q -r requirements-mac.txt
python latih_deep.py "$@" 2>&1 | tee hasil/log_deep_learning.txt

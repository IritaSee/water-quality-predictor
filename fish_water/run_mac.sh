#!/bin/bash
# Siapkan environment dan latih di Mac Apple Silicon (GPU Metal). Jalankan: bash run_mac.sh
set -e
cd "$(dirname "$0")"
command -v conda >/dev/null 2>&1 || export PATH="$HOME/miniconda3/bin:$PATH"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda env list | grep -q '^wqtf ' || conda create -y -n wqtf python=3.12
conda activate wqtf
python -m pip install -q -r requirements-mac.txt
echo "== GPU (Metal) =="
python deep_tf.py "$@" 2>&1 | tee hasil/log_mac_gpu.txt
cp hasil/perbandingan_tensorflow.csv hasil/perbandingan_tensorflow_gpu.csv
echo "== CPU (pembanding) =="
python deep_tf.py --cpu "$@" 2>&1 | tee hasil/log_mac_cpu.txt
cp hasil/perbandingan_tensorflow.csv hasil/perbandingan_tensorflow_cpu.csv

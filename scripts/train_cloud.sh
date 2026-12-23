#!/usr/bin/env bash
set -euo pipefail

# One-command cloud GPU launcher (RunPod / Lambda Labs A100/H100)
# Usage: bash scripts/train_cloud.sh

pip install -e ".[dev]"

python scripts/prepare_librispeech.py --subset train-clean-100 --output data/raw

python -m tracemark.train \
  --data data/raw/train \
  --epochs 40 \
  --warmup-epochs 10 \
  --batch-size 16 \
  --steps-per-epoch 500 \
  --channels 64 \
  --output checkpoints/tracemark_v1.pt

python -m tracemark.eval \
  --engine pytorch \
  --checkpoint checkpoints/tracemark_v1.pt \
  --data data/raw/test \
  --clips 50 \
  --output checkpoints/eval_tracemark_v1.json

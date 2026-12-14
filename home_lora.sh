#!/bin/bash
export PYTHONDONTWRITEBYTECODE=1
uv run --env-file .env --with mlx_lm python -W ignore -m main train \
  --lc.train-paths gpqa_test_100.json \
  --lc.lr 1e-5 \
  --lc.max-len 8192 \
  --lc.num-epochs 2 
find . -name .DS_Store -delete
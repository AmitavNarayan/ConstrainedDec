#!/bin/bash
export PYTHONDONTWRITEBYTECODE=1
uv run --env-file .env --with mlx_lm python -W ignore -m main train \
  --lc.train-paths five.json \
  --lc.lr 1e-5 \
  --lc.num-samples 5 \
  --lc.max-len 8192
find . -name .DS_Store -delete
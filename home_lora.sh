#!/bin/bash
export PYTHONDONTWRITEBYTECODE=1
uv run --env-file .env --with mlx_lm python -W ignore -m main train \
  --lc.train-paths gpqa_100_gemini.json \
  --lc.lr 2e-6 \
  --lc.max-len 8192
find . -name .DS_Store -delete
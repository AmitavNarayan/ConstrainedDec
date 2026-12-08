#!/bin/bash
export PYTHONDONTWRITEBYTECODE=1
uv run --env-file .env python -W ignore -m interpret.main \
  --model-name Qwen3-4B-Instruct-2507-4bit \
  --origin mlx \
  --conditions task task,json_placebo_format task,json_insane_format \
  --ds-name gpqa \
  --max-idx 10 \
  --save-dir gpqa
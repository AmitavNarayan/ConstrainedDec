#!/bin/bash
uv run --env-file .env python -m main \
  --model-name Qwen3-4B-Instruct-2507-4bit \
  --max-tokens 8192 \
  --max-model-len 10000 \
  --prompts task task,json_format adv_task,json_format \
  --model-origin mlx \
  --dir home \
  --name gpqa \
  --temp 0.0 
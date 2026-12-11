#!/bin/bash
export PYTHONDONTWRITEBYTECODE=1
export GLOO_SOCKET_IFNAME=lo0
uv run --env-file .env python -W ignore -m main \
  --model-name Qwen3-4B-4bit-DWQ \
  --max-tokens 4096 \
  --max-model-len 5000 \
  --prompts task,json_insane_format \
  --model-origin mlx \
  --name gpqa \
  --temp 0.0 \
  --gpu-mem-util 0.75 \
  --max-val -50 \
  --lora 4
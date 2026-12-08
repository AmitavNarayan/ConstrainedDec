#!/bin/bash
export GLOO_SOCKET_IFNAME=lo0
export PYTHONDONTWRITEBYTECODE=1
uv run --env-file .env python -W ignore -m generate.main \
  --model-name Qwen3-4B-Instruct-2507-4bit \
  --max-tokens 10000 \
  --max-model-len 16000 \
  --prompts task task,json_insane_format task,json_placebo_format \
  --model-origin mlx \
  --name gpqa \
  --temp 0.0 \
  --gpu-mem-util 0.9 \
  --max-val 1
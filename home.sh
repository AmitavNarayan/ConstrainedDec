#!/bin/bash
export PYTHONDONTWRITEBYTECODE=1
export GLOO_SOCKET_IFNAME=lo0
uv run --env-file .env python -W ignore -m main gen \
  --m.name Qwen3-4B-4bit-DWQ \
  --m.origin mlx \
  --m.max-model-len 9000 \
  --m.gpu-mem-util 0.75 \
  --gc.max-tokens 8192 \
  --gc.temp 0.5 \
  --prompts task one_prompt task,json_format \
  --name gpqa 
find . -name .DS_Store -delete
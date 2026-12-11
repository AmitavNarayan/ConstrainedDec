#!/bin/bash
export PYTHONDONTWRITEBYTECODE=1
export GLOO_SOCKET_IFNAME=lo0
uv run --env-file .env python -W ignore -m main gen \
  --m.name Qwen3-4B-4bit-DWQ \
  --m.origin mlx \
  --m.max-model-len 6000 \
  --m.gpu-mem-util 0.75 \
  --m.lora 1 \
  --gc.max-tokens 4096 \
  --gc.temp 0.0 \
  --prompts task,json_insane_format \
  --name gpqa \
  --max-val -50
find . -name .DS_Store -delete
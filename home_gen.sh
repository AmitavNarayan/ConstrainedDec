#!/bin/bash
export PYTHONDONTWRITEBYTECODE=1
uv run --env-file .env python -W ignore -m generate.main \
--model-name Qwen2.5-0.5B-Instruct-4bit \
--model-origin mlx \
--max-tokens 16384 \
--max-model-len 20000 \
--prompts task, \
--name my_math \
--temp 0.5 \
--gpu-mem-util 0.9 \
--max-val 50
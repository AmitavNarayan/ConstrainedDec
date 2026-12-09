#!/bin/bash
export PYTHONDONTWRITEBYTECODE=1
for model in Qwen3-4B-Base-4bit Qwen3-4B-Instruct-2507-4bit; do
  uv run --env-file .env python -W ignore -m generate.main \
    --model-name $model \
    --model-origin mlx \
    --max-tokens 16384 \
    --max-model-len 20000 \
    --prompts task,base_cot_format task,base_json_insane_format \
    --name my_math \
    --temp 0.5 \
    --gpu-mem-util 0.9 \
    --max-val 50
done
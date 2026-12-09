#!/bin/bash
export PYTHONDONTWRITEBYTECODE=1
for run in 1 2 3 4; do
  for model in Qwen3-4B-Base Qwen3-4B-Instruct-2507; do
    uv run --env-file .env python -W ignore -m generate.main \
      --model-name $model \
      --model-origin qwen \
      --max-tokens 16384 \
      --max-model-len 20000 \
      --prompts task,base_cot_format task,base_json_insane_format \
      --name my_math \
      --temp 0.5 \
      --gpu-mem-util 0.9
  done
done
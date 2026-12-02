#!/bin/bash
uv run --env-file .env python -m main \
  --model-name Qwen3-30B-A3B-Instruct-2507 \
  --max-tokens 16384 \
  --max-model-len 17000 \
  --prompts task task,json_insane_format adv_task,json_insane_format  \
  --model-origin qwen \
  --dir hpc \
  --name my_math \
  --temp 0.5 \
  --save-dir 16384_my_math_30B \
  --num-gpus 2
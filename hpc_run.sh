#!/bin/bash
uv run --env-file .env python -m main \
  --model-name Qwen3-4B-Instruct-2507 \
  --max-tokens 16384 \
  --max-model-len 17000 \
  --prompts example_task task,json_insane_example_format  \
  --model-origin qwen \
  --dir hpc \
  --name my_math \
  --temp 0.5 \
  --save-dir 16384_my_math_example \
  --num-gpus 1
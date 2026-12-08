#!/bin/bash
uv run --env-file .env python -B -W ignore -m generate.main \
  --model-name Qwen3-4B-Instruct-2507 \
  --max-tokens 16384 \
  --max-model-len 17000 \
  --prompts task task,json_placebo_format task,json_insane_format  \
  --model-origin qwen \
  --name my_math \
  --temp 0.5 \
  --save-dir 16384/my_math \
  --max-val 10 \
  --num-gpus 1 


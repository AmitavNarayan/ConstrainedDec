#!/bin/bash
uv run --env-file .env python -m main \
  --model-name Qwen3-4B-Instruct-2507 \
  --max-tokens 8192 \
  --max-model-len 10000 \
  --prompts task task,json_insane_format adv_task,json_insane_format \
  --model-origin qwen \
  --dir hpc \
  --name gpqa \
  --temp 0.5 \
  --save-dir insane-placebo
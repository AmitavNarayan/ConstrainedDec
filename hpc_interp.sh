#!/bin/bash
uv run --env-file .env python -B -W ignore -m interpret.main \
  --model-name Qwen3-4B-Instruct-2507 \
  --origin qwen \
  --conditions task task,json_placebo_format task,json_insane_format \
  --ds-name my_math \
  --max-idx -4 \
  --save-dir my_math
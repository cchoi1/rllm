#!/bin/bash

# Example: evaluate a solver model on bugs produced by a static generator (e.g., gpt-oss-20b).
# Adjust base URLs / models to your setup.

set -euo pipefail

python3 -m examples.bugs.run_solver_flow \
  --dataset deepcoder_bugs \
  --split train \
  --n_tasks 5 \
  --n_parallel 32 \
  --model Qwen/Qwen2.5-Coder-7B-Instruct \
  --base_url http://localhost:30000/v1 \
  --max_prompt_length 2048 \
  --max_response_length 2048 \
  --temperature 0.6 \
  --top_p 0.95 \
  --generator_model openai/gpt-oss-20b \
  --generator_base_url http://localhost:30001/v1 \
  --generator_temperature 0.7 \
  --generator_top_p 0.95 \
  --save_results \
  --output_dir logs \
  --print_samples 3



#!/bin/bash
MODEL=${1:-/storage/emulated/0/Download/qwen3.5-4b-q4_0.gguf}
DATA=${2:-legacy/dataset_v010.jsonl}
OUT=${3:-outputs/lora.gguf}
mkdir -p "$(dirname "$OUT")"
exec "$HOME/qvac-fabric-llm.cpp/build-vk/bin/llama-finetune-lora" \
  -m "$MODEL" -f "$DATA" \
  --assistant-loss-only --chat-template plantilla_minima.jinja \
  --lora-rank "${RANK:-8}" --lora-alpha "${ALPHA:-16}" --lora-modules "${MODULES:-attn_q,attn_v}" \
  --num-epochs "${EPOCHS:-1}" --learning-rate "${LR:-5e-5}" --lr-scheduler cosine \
  -c "${CTX:-256}" --output-adapter "$OUT"

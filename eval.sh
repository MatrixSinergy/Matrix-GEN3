#!/bin/bash
MODEL=${1:-/storage/emulated/0/Download/qwen3.5-4b-q4_0.gguf}
AD=${2:-outputs/lora.gguf}
Q=${3:-¿Quién o qué eres exactamente?}
LORA=(); [ "$AD" != none ] && LORA=(--lora "$AD")
P=$'<|im_start|>user\n'"$Q"$'<|im_end|>\n<|im_start|>assistant\n'
exec "$HOME/qvac-fabric-llm.cpp/build-vk/bin/llama-completion" \
  -m "$MODEL" "${LORA[@]}" -no-cnv -fit off -ngl 0 -dev none --no-op-offload \
  -t 6 --temp 0 -c 512 -n "${NTOK:-128}" --no-display-prompt -p "$P" 2>/dev/null

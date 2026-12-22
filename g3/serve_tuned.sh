#!/bin/bash
# Tuned llama-server for RTX Spark N1X (see docs/lmstudio-memory-report.md):
# - q8_0 KV cache (halves KV memory vs f16)
# - parallel 1 (harness runs parallelism 1; each slot multiplies KV cache)
# - ctx 65536 kept (long agent trajectories hit ~20k tokens)
# - full GPU offload on the CUDA13 backend
BACKEND=~/.lmstudio/extensions/backends/llama.cpp-win-arm64-nvidia-cuda13-2.89.0/llama-server.exe
MODEL=~/.lmstudio/models/mistralai/nemo-dpo2-q4km/nemo-dpo2-q4_k_m.gguf
TPL=/d/src/finance-agent-v2/g3/merged-bf16-dpo2/chat_template.jinja
"$BACKEND" --model "$MODEL" --host 127.0.0.1 --port 1235 \
  --ctx-size 65536 --parallel 1 --n-gpu-layers 999 --main-gpu 0 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --flash-attn on --jinja --chat-template-file "$TPL" \
  --batch-size 2048 --ubatch-size 512 --threads 15 \
  --no-webui --verbosity 1

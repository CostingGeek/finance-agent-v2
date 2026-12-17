# G3 export + serve pipeline (run from D:\src\finance-agent-v2 in Git Bash after training)
# 1. convert merged bf16 safetensors -> F16 GGUF
# 2. quantize to Q4_K_M with llama-quantize (prebuilt win-arm64 binary in g3/llama-bin)
# 3. import into LM Studio and pin a 65536-context instance
set -e
cd /d/src/finance-agent-v2
.venv-train/Scripts/python.exe g3/convert_hf_to_gguf.py g3/merged-bf16 --outfile g3/nemo-g3-f16.gguf --outtype f16
g3/llama-bin/llama-quantize.exe g3/nemo-g3-f16.gguf g3/nemo-g3-q4_k_m.gguf Q4_K_M
lms import g3/nemo-g3-q4_k_m.gguf -y --user-repo costinggeek/nemo-g3-q4km -c
lms load costinggeek/nemo-g3-q4km --context-length 65536 --ttl 86400 --identifier mistralai/nemo-g3-q4km
lms ps   # CONTEXT must read 65536
# 4. eval run (harness writes only to logs/ and results/)
#    PYTHONIOENCODING=utf-8 CUSTOM_ENDPOINT=http://127.0.0.1:1234/v1 CUSTOM_API_KEY=lm-studio CUSTOM_CONTEXT_WINDOW=65536 \
#    .venv/Scripts/finance-agent.exe --question-file data/public.txt --model openai/mistralai/nemo-g3-q4km --max-turns 15 --parallelism 1 --log-dir logs/g3-eval

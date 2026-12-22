# G6 — trajectory-level DPO on Nemo 12B (2026-12-21)

## Setup
- Pairs: `g3/dpo_traj_pairs.jsonl` — 28 pairs on synthetic questions; chosen = full clean
  teacher transcript, rejected = full nemo-g4 transcript (incl. messy turns) from
  `logs/g5-reject2`, rebuilt via `g3/build_dpo_traj_pairs.py` (reuses logs_to_sft.py;
  tool_call ids sanitized to 9-char alnum for the chat template; tool results capped 6k).
- Trainer: `g3/train_dpo.py` on `merged-bf16-g4`, LoRA r64/a256, beta 0.1, lr 5e-6,
  2 epochs, max_length 8192 (12288/16384 OOM the 45.9 GB window). 8 steps completed.
- Export: `lora-out-dpo2` -> `merged-bf16-dpo2` -> `nemo-dpo2-q4km`.

## Serving fix (docs/lmstudio-memory-report.md validated)
LM Studio's f16 KV cache at ctx 65536 x 4 slots caused prompt-state eviction
("prompt state 10240 MiB exceeds cache size limit 8192 MiB" x12, "making room" x46).
Fix: direct llama-server (CUDA13 backend) on port 1235 with `--cache-type-k/v q8_0
--parallel 1 --ctx-size 65536` (`g3/serve_tuned.sh`). Verified: repeated 12.5k-token
prompt prefill 16.8s -> 10.7s (prefix caching now engages), 28 t/s decode.

## Result (frontier judge, 27q)
| Run | mean | db_fail |
|---|---|---|
| G6 traj-DPO | **0.0000** | 27/27 |
| G5 answer-DPO | 0.0000 | 27/27 |
| G4 SFT | 0.0000 | 27/27 |
| G1-D Devstral zero-shot | **0.0101** | 26/27 |

## Root cause observed
G6 q001 answered an AAPL price question instead of the CRWD question asked — Nemo 12B
answers the wrong/generic question entirely (not just missing details). All Nemo-based
runs (G1-W 0.009, G4/G5/G6 0.000) share this; fine-tuning has not fixed grounding.

## Conclusion
Local production agent remains Devstral-Small-2 zero-shot (0.0101). Nemo 12B is not
competitive on FAB v2.1 tool-grounding regardless of SFT/DPO at this data scale.

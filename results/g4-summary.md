# G4 results (2026-12-18) — scaled SFT on Nemo base, frontier-judged

- Training: 66 clean trajectories (44 prior + 22 from teacher batch b3), LoRA r=64/alpha=256,
  max_length 8192, 3 epochs, bs1 accum8, lr 1e-4 cosine. Loss 5.95 -> 3.01, token acc 0.46.
- Model: g3/nemo-g4-q4_k_m.gguf (Q4_K_M, 7.48 GB), served as mistralai/nemo-g4-q4km @ ctx 65536.
- Eval: logs/g4-eval, 27/27 answers (results/g4-answers.json), 4/27 real submits (rest turn-cap fallback).
- Frontier judge (results/g4-frontier-judged.json): **mean 0.000/27, all 27 scored 0** —
  same as G3 (0.000), below G1-W (0.009).
- Judge rationales show db_fail-style misses: answers lack the specific rubric items
  (e.g. q001 CRWD: no Falcon platform / Charlotte AI / AIDR mentions) — a grounding/retrieval
  gap, not only hedging. Tool mix degenerate per question (single-tool loops: 45x price_history
  on q009, 41x edgar_search on q001).
- Teacher batch b3 retry (145 q) was poisoned by Mistral API limits (144/146 died at turn 1);
  Tavily budget also exhausted mid-batch (2250 credits spent). Disk cache kept eval costs ~0.

Conclusion: scaling SFT data + LoRA rank + epochs did not move frontier-judged credit off zero.
Local 12B appears capped on this rubric; next levers: Devstral-Small-2 base (documented in
LLM_Research.md 6h), DPO on judged rewards, or frontier model as production agent.

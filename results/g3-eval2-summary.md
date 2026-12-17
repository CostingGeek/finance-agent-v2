# G3 eval2 — hardened harness (H1–H17) + nemo-g3-q4km, full 27-question rerun

Run: 2026-12-17 09:53–12:13, `logs/g3-eval2` (parallelism 1, ctx 65536, max-turns 15,
model `openai/mistralai/nemo-g3-q4km` in LM Studio). Answers: `results/g3-answers2.json`.
Judge: `results/g3-frontier-judged2.json` (frontier, same script as G3/G1-W).

## Frontier-judge result

| Run | Mean score | Perfect (acc=1) |
|---|---|---|
| G3 (pre-hardening) | 0.000 | 0/27 |
| **G3 eval2 (H1–H17)** | **0.000** | 0/27 |
| G1-W (base nemo, old harness) | 0.009 | — |

14/27 questions ended with a real `submit_final_result`; 5 answers empty
(q005, q010, q012, q017, q018); 8 judged "hedged" (score 0 by rule).

## Harness error census (1392 tool results, `g3/analyze2.py`)

- retrieve_information no-key / bad-key: **0**
- edgar_search HTTP 500/400: **0** (H8 backoff+sanitized retry absorbed them)
- calculator invalid expression: **0**
- context-overflow 400s: **0** (H3 trim; one runaway q027 turn hit the cap and was
  truncated, run continued)
- parse_html_page hard blocks: 225 — but note the H15 index-fallback regex had a
  double-escaped `\\.` and never matched in this run; fixed after the run (verified:
  fallback now fires). 139 of the 225 were non-Archives sec.gov URLs (cgi-bin etc.)
  that H15 intentionally does not auto-fetch.

## Interpretation

Harness hardening achieved its goal (zero recoverable tool errors, forced submit at
deadline, non-empty fallback answers), but judged score did not move (0.000 vs 0.000).
The bottleneck is the fine-tuned model itself: hedged answers, question restatement,
loops until the cap. Next levers are model-side (§6g items 9–12): more/longer SFT
trajectories (≥150 @ 8192 tokens, 2–3 epochs), LoRA r=64, constrained tool-call
decoding, DPO on judged reward.

# G2 — Frontier-jury confirmation (FAB v2.1)

- **Judge:** `mistral-large-latest` (Mistral Large 4, GA 2026-11-05) via `api.mistral.ai`, temperature 0, FAB v2.1 rule — dealbreaker (`must_pass`) gated partial credit, hedged = 0
- **Answers judged:** G1 (WSL/Ollama qwen3-14b, 26/27 — q008 has no answer) and G1-W (Windows/LM Studio nemo-12b, 27/27), both against `data/public.csv` rubrics
- **Artifacts:** `results/g1-frontier-judged.json`, `results/g1w-frontier-judged.json`, answers in `results/g1-answers.json` / `results/g1w-answers.json`

## Headline (frontier judge)

| run | mean partial credit | accuracy | nonzero answers |
|-----|--------------------|----------|-----------------|
| G1 (qwen3-14b, WSL) | **0.000** | 0/27 | 0 |
| G1-W (nemo-12b, LM Studio) | **0.009** | 0/27 | 1 (q002 = 0.25) |

Delta G1-W − G1 = **+0.009** — both runs are at the floor under a frontier judge; the local-judge numbers (G1 0.034, G1-W 0.028) were inflated by same-model leniency. Conclusion: **neither local model earns meaningful rubric credit zero-shot; the head-to-head is a tie at ~0, and G3 (fine-tuning) is the lever.**

## Per-category (frontier judge, mean score)

| category | n | G1 | G1-W |
|----------|---|----|------|
| General Qualitative Analysis | 3 | 0.000 | 0.083 |
| General Quantitative Analysis | 3 | 0.000 | 0.000 |
| Market Analysis | 3 | 0.000 | 0.000 |
| Comparables | 3 | 0.000 | 0.000 |
| Precedents | 3 | 0.000 | 0.000 |
| Adjustments | 3 | 0.000 | 0.000 |
| Earnings Analysis | 3 | 0.000 | 0.000 |
| Disclosure Analysis | 3 | 0.000 | 0.000 |
| Financial Modeling | 3 | 0.000 | 0.000 |

## Failure modes (G1-W, frontier judge)

- Dealbreaker (`must_pass`) failures: 24/27
- Hedged answers: 10/27
- Only q002 (loyalty-program economics, MAR vs WH) earned partial credit (1/7 criteria, 0.25); even there the frontier judge was stricter than the local judge (0.75 local → 0.25 frontier).

## Notes

- 4 judge responses needed a retry at higher `max_tokens` (3000 → 8000) due to truncation; final scoring has zero parse errors.
- Judge prompt: strict per-criterion pass/fail + hedged flag, JSON output; scoring identical to the local-judge rule for comparability.

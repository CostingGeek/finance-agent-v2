# G1-W Summary — finance-agent-v2 (FAB v2.1), Windows/LM Studio baseline

- **Run:** `logs/g1w-v1/` (initial pass) + `logs/g1w-v1-rerun/` (24 failed questions re-run after harness patches)
- **Model:** `mistralai/mistral-nemo-instruct-2407` (12B Q4, ~7.5 GB) served by LM Studio on Windows native, context 65536, parallelism 1, max-turns 15
- **Questions:** 27 total, **27 with an answer** (3 submitted via `submit_final_result` in run 1; 24 recovered from last-turn text in the rerun via the `determine_answer` fallback)
- **Judge:** local `mistral-nemo-instruct-2407` via LM Studio (`/v1/chat/completions`), FAB v2.1 rule — dealbreaker (`must_pass`) gated partial credit, hedged = 0. Same-model local judge, so treat as **directional** (same caveat as G1).

## Headline

- **Overall partial-credit score: 0.028** (27/27 judged; only q002 > 0)
- **Accuracy (full-credit answers): 0.000** (0/27)
- **vs G1 (WSL/Ollama qwen3-14b): 0.034** — delta **-0.006**, i.e. statistically indistinguishable at n=27 with a local judge
- Dominant failure modes: **dealbreaker (`must_pass`) failures in 25/27** and **hedged answers in 21/27** — the model frequently commits to an answer but misses a mandatory criterion, or hedges.

## Per-question results

| id | category | score | criteria passed | hedged | dealbreaker fail |
|----|----------|-------|-----------------|--------|------------------|
| q001 | General Qualitative Analysis | 0.000 | 2/9 | yes | yes |
| q002 | General Qualitative Analysis | **0.750** | 5/7 | no | no |
| q003 | General Qualitative Analysis | 0.000 | 4/7 | no | yes |
| q004 | General Quantitative Analysis | 0.000 | 2/4 | yes | yes |
| q005 | General Quantitative Analysis | 0.000 | 1/8 | yes | yes |
| q006 | General Quantitative Analysis | 0.000 | 3/8 | yes | yes |
| q007 | Market Analysis | 0.000 | 0/8 | yes | yes |
| q008 | Market Analysis | 0.000 | 0/11 | yes | yes |
| q009 | Market Analysis | 0.000 | 3/9 | yes | yes |
| q010 | Comparables | 0.000 | 11/13 | yes | yes |
| q011 | Comparables | 0.000 | 0/8 | yes | yes |
| q012 | Comparables | 0.000 | 4/6 | no | yes |
| q013 | Precedents | 0.000 | 2/9 | yes | yes |
| q014 | Precedents | 0.000 | 4/10 | yes | yes |
| q015 | Precedents | 0.000 | 0/9 | no | yes |
| q016 | Adjustments | 0.000 | 9/14 | yes | yes |
| q017 | Adjustments | 0.000 | 12/14 | yes | yes |
| q018 | Adjustments | 0.000 | 1/9 | yes | yes |
| q019 | Earnings Analysis | 0.000 | 1/9 | yes | yes |
| q020 | Earnings Analysis | 0.000 | 0/6 | yes | yes |
| q021 | Earnings Analysis | 0.000 | 0/5 | yes | yes |
| q022 | Disclosure Analysis | 0.000 | 5/13 | yes | yes |
| q023 | Disclosure Analysis | 0.000 | 5/10 | yes | yes |
| q024 | Disclosure Analysis | 0.000 | 5/12 | yes | yes |
| q025 | Financial Modeling | 0.000 | 0/13 | yes | yes |
| q026 | Financial Modeling | 0.000 | 0/5 | yes | yes |
| q027 | Financial Modeling | 0.000 | 0/3 | yes | yes |
| **total** | | **0.028** | | **21 hedged** | **25 DB-fail** |

## Run mechanics (what changed vs the first G1-W attempt)

1. Initial G1-W run (before fixes): only 1/27 submitted; ~14 questions died on Jinja `roles must alternate` 400s, 5 on MaxTurnsExceeded, 3 on 8192-context eviction.
2. Fixes applied and pushed (`d593c17`, `3d3bfe9`): role-alternation enforcer in `_before_query` (merges consecutive same-role renders), model loaded once with `--context-length 65536 --ttl 86400 --identifier mistralai/mistral-nemo-instruct-2407`, `determine_answer` fallback recovering last-turn text on MaxTurnsExceeded.
3. Rerun of the 24 failed questions: **27/27 now have answers** (6 via `submit_final_result`, 21 recovered). Zero Jinja / context errors after the fixes.

## Artifacts

- `results/g1w-answers.json` — all 27 answers + per-question provenance (run1 vs rerun)
- `results/g1w-judged.json` — per-question judge output (scores, passed criteria, reasons)
- Logs: `logs/g1w-v1/`, `logs/g1w-v1-rerun/`

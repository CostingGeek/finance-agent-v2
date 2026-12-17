# G3 — LoRA fine-tune of nemo-12b on clean synthetic EDGAR trajectories (FAB v2.1)

Status: DONE 2026-12-17. Frontier-judge verdict below.

## Data (never the private test set)
- 82 synthetic EDGAR-grounded questions over 49 tickers disjoint from the 27 public
  questions (`g3/tickers.txt`, `g3/gen_questions.py`, batches b1/b2).
- Teacher: harness run with `openai/mistral-large-latest` against `https://api.mistral.ai/v1`
  (`logs/g3-teacher`, `logs/g3-teacher-b2`).
- Filter (`g3/logs_to_sft.py`): keep only trajectories with a tool call on every assistant
  turn, no harness nudges, no error tool results, and a final `submit_final_result`.
  Kept **44/82** (54%); rejections: tool errors (35), nudges (3), no submit (1).

## Training (Windows-side `.venv-train`, torch 2.11.0+cu128 win-arm64, RTX Spark N1X)
- Base `mistralai/Mistral-Nemo-Instruct-2407` bf16 (24 GB) + LoRA r=32 alpha=64 on
  q/k/v/o/gate/up/down (114M trainable, 0.92%), 1 epoch, bs=1, accum=8, lr 1e-4 cosine,
  max_length 4096, gradient checkpointing (non-reentrant).
- Platform notes: win-arm64 has no triton (flex-attention out) and cudnn SDPA has no
  Blackwell plan; fixed by registering a flash-SDPA wrapper that drops all-ones masks
  and expands GQA kv-heads (`g3/train_lora.py`). `USE_HUB_KERNELS=NO` avoids the
  liger-kernels/triton import. int8 torchao base was ~50 tok/s fwd+bwd (too slow);
  bf16 base ran 6 steps in 1727 s, train_loss 13.18 (15.5 -> 10.5).
- Export: merge -> `convert_hf_to_gguf.py` (b13399; needs `gguf` from git `gguf-py`,
  PyPI 0.19.0 lacks `tensor_filter`) -> f16 GGUF -> `llama-quantize` Q4_K_M (7.1 GB) ->
  `lms import` as `nemo-g3-q4km`, pinned 65536-ctx instance `mistralai/nemo-g3-q4km`.

## Eval + frontier judge (mistral-large-latest, FAB v2.1 rule)
- Run: `logs/g3-eval` (27/27 answers, `results/g3-answers.json`), judged by
  `g3/judge_frontier.py` -> `results/g3-frontier-judged.json`.

| run | mean partial credit | accuracy | nonzero |
|-----|--------------------|----------|---------|
| G1-W (base nemo-12b) | 0.009 | 0/27 | q002=0.25 |
| **G3 (LoRA)** | **0.000** | **0/27** | none |

Delta G3 − G1-W = **−0.009**. The 44-trajectory / 4k-truncation / 1-epoch LoRA did not
lift rubric credit above the floor (and lost G1-W's single q002 point, now hedged).

## Behavior deltas (371 turns, logs/g3-eval vs G1-W's 361)
- Tool-call turns: 38% (G3) vs 34% (G1-W); `calculator` finally used (12× vs 0×);
  `submit_final_result` 5× (vs 3×); tool mix shifted toward web_search/parse_html_page.
- Remaining failure modes unchanged in kind: text-only turns still dominate, and answers
  still miss specific figures (e.g. q002 loyalty %, q005 EBITDAR) or hedge.

## Lessons / next levers
- 4096-token truncation cut off the submit/late-turn signal; train at 8192–16384 with the
  flash patch (fits at 8k with checkpointing; 16k OOMs the 45.9 GB window in backward).
- 44 trajectories is thin; regenerate teacher data with the fixed harness (disk cache +
  output cap now active) and keep ≥150 clean trajectories; 2–3 epochs.
- Consider DPO/RL on judged reward or a stronger base; the behavior shift alone didn't
  convert into rubric credit under the frontier judge.

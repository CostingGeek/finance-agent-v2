# G3 harness implementation plan (2026-12-17)

Scope: harness-side only (model/training levers are in §6g items 9–12 of
LLM_Research.md). Evidence base: logs/g3-eval + logs/g1w-v1 + LM Studio server log
2026-12-16.3.log. Target: cut tool-failure rate (~19% → <5%), raise real submits
(5/27 → ~27/27), and cut wasted prefill from oversized prompts (up to 133k tokens
vs 65k ctx).

Code map: `finance_agent/tools.py` (tool impls + `_tool_disk_cache`), `finance_agent/get_agent.py`
(`_before_query`, `_determine_answer`, `_enforce_alternation`, `_sanitize_local_tool_call_ids`).

## Work items (in suggested order)

### H1. URL allowlist for `parse_html_page` — P0
- **Where:** `ParseHtmlPage.execute` in `tools.py` (~line 575).
- **What:** track URLs returned by `edgar_search`/`web_search` outputs in `state["_seen_urls"]`
  (a set the cache wrapper already preserves); on execute, if `url` not in seen set AND
  host is sec.gov/Archives, return an error result: "URL not found in prior tool outputs.
  Call edgar_search/web_search first and use a URL from its results. Seen URLs: …".
  Allow non-SEC hosts through (web_search results) but log them.
- **Test:** unit test with fake state; integration: rerun 3 public questions known to
  hallucinate (q001 CRWD, q004 PANW/CRWD) and count 404s.
- **Impact:** kills the 404 class (9/45 failures in g3-eval).

### H2. `retrieve_information` key feedback — P0
- **Where:** `RetrieveInformation._validate_inputs` / `execute` (~line 824/891).
- **What:** on missing/invalid key, error message already lists available keys — extend it
  to also say "call parse_html_page first if empty" and cap the list at 20 keys. Additionally,
  if prompt has no {{key}} at all, reply with available keys instead of a bare format error.
- **Test:** unit test both error branches; integration: count "must include at least one
  key" in server log after rerun (was 51).

### H3. Proactive context trimming before first 400 — P0
- **Where:** `_before_query` in `get_agent.py` (~line 283).
- **What:** estimate token count (chars/4) of history; if > CUSTOM_CONTEXT_WINDOW*0.9,
  truncate oldest ToolResult texts (keep last 2 tool results full, shrink older ones to
  4k chars) before sending, instead of waiting for the server 400.
- **Test:** unit test with synthetic long history; integration: server log should show zero
  "exceeds the available context size" errors (was 30 in g3-eval window).

### H4. SEC / pricing rate-limit hygiene — P1
- **Where:** `EDGARSearch._execute_search` (~line 380, UA at 444) and `ParseHtmlPage._parse_html_page` (UA line 516), `PriceHistory._fetch` (~line 662).
- **What:** single shared UA constant `ValsAI <contact-email>` (replace placeholder at 444);
  add a process-wide async rate limiter (<=8 req/s to *.sec.gov, <=2 req/s to pricing API);
  on 403/429 raise a ToolOutput error with "rate limited — wait and retry with a different
  query" semantics + exponential backoff >=60s instead of immediate retries.
- **Test:** unit test limiter; integration: 403 count in tool results (was 16).

### H5. Force submit on final turns — P1
- **Where:** `_before_query` nudge logic (~line 300).
- **What:** already nudges at remaining<=2; strengthen: at remaining<=2, also append to the
  nudge a concrete instruction "call submit_final_result with your best answer now; do NOT
  call other tools". Optionally drop the "no tool call" nudge conflict by merging.
- **Test:** integration rerun: count real submit_final_result calls (was 5/27).

### H6. Tool-error recovery hint — P2
- **Where:** `_on_tool_result` (~line 363) or tool error strings in `tools.py`.
- **What:** on parse_html_page/retrieve_information errors, append one-line hint referencing
  H1/H2 guidance. (Feeds training data too — failure→recovery pairs.)

### H7. Serving-side speed (LM Studio) — P2, config only
- **What:** enable KV-cache quantization (q8_0) and speculative decoding with a small
  same-family draft model via `lms load --speculative-draft-model`; measure tg t/s
  (median 25.4 now) and prompt-eval on the 27-question rerun.
- **Test:** benchmark 3 questions before/after; expect 20-50% tg gain and fewer KV evictions.

## Validation

Three-stage protocol; run in order after any harness or serving change.

1. **Static checks** — tests must stay green:
   ```
   .venv/Scripts/python.exe -m pytest tests/ -x -q
   .venv/Scripts/python.exe -m py_compile g3/bench_serve.py
   ```
2. **Smoke (3 questions, serving-config A/B)** — with the G3 model loaded in LM Studio:
   ```
   PYTHONIOENCODING=utf-8 CUSTOM_ENDPOINT=http://127.0.0.1:1234/v1 CUSTOM_API_KEY=lm-studio \
     .venv/Scripts/python.exe g3/bench_serve.py --tag before
   # apply/revert the serving config from g3/serve_config.md, then:
   PYTHONIOENCODING=utf-8 CUSTOM_ENDPOINT=http://127.0.0.1:1234/v1 CUSTOM_API_KEY=lm-studio \
     .venv/Scripts/python.exe g3/bench_serve.py --tag after
   ```
   Compare `g3/bench_serve_before.json` vs `g3/bench_serve_after.json` (wall time,
   tg t/s median, prompt-eval tok/s, KV evictions). H7 target: 20–50% tg gain, fewer
   evictions.
3. **Full 27-question rerun + frontier judge**:
   ```
   PYTHONIOENCODING=utf-8 CUSTOM_ENDPOINT=http://127.0.0.1:1234/v1 CUSTOM_API_KEY=lm-studio CUSTOM_CONTEXT_WINDOW=65536 \
     .venv/Scripts/finance-agent.exe --question-file data/public.txt --model openai/mistralai/nemo-g3-q4km --max-turns 15 --parallelism 1 --log-dir logs/g3-eval2
   .venv/Scripts/python.exe g3/judge_frontier.py results/g3-answers-flat.json results/g3-frontier-judged.json
   ```
   Compare judged scores vs G3 (0.000) and G1-W (0.009); check the new
   `C:/Users/jdelv/.lmstudio/server-logs/` log for zero "exceeds the available
   context size" 400s (H3) and reduced 404/rate-limit counts (H1/H4).

### Smoke results (2026-12-17, hardened harness + G3 model, logs/g3-smoke)

| Metric | G3 eval (before) | Smoke (after H1–H7) |
|---|---|---|
| Context-overflow 400s | 30 | **0** |
| "must include at least one key" | 51 | 24, all in one looping question (q002); 0 in q001/q003 |
| Real `submit_final_result` calls | 5/27 | 2/3 (q002 hit max-turns looping on generic edgar_search queries) |
| Tool mix | noisy retries | q001: 34 edgar + 11 web + 1 submit; q003: 3+3+1, 3 turns |

Notes: LM Studio server must be running (`lms server start`) and the eval needs
`CUSTOM_ENDPOINT=http://127.0.0.1:1234/v1 CUSTOM_API_KEY=lm-studio CUSTOM_CONTEXT_WINDOW=65536`;
without them the run fails with "Model ... not found in registry" or connection errors.
H3 (context trim) is confirmed effective; remaining failure mode is model-side
ntool-loop behavior (q002), which is an SFT-data problem (§6g items 9–12), not harness.

## Round 2 (H8–H14) — added after the 2026-12-17 smoke showed residual tool-call errors

Smoke error census (logs/g3-smoke, `g3/analyze_errors.py`): 27× edgar_search HTTP 500,
24× retrieve_information with no `{{key}}` (all in one looping question), plus in the
aborted g3-eval2: 125× retrieve_information "key not found", 11× calculator invalid
expression. Fixes:

- **H8** `tools.py EDGARSearch.execute` — on HTTP 400/500, retry once with a sanitized
  query (`_sanitize_query`: strips chars the SEC endpoint chokes on, keeps `" * ( )`),
  default date range, top_n≤20; result prefixed with a `[note: ...]` explaining the retry.
- **H9** `tools.py RetrieveInformation` — empty storage now returns "data storage is
  EMPTY … will ALWAYS fail … call parse_html_page"; a missing key requested ≥2× gets a
  `STOP: … does not exist` suffix (tracked in `state["_retrieve_bad_keys"]`).
- **H10** `tools.py Calculator` — invalid expression error now lists the supported grammar.
- **H11** `tools.py TavilyWebSearch._execute_search` — malformed start/end dates fall back
  to defaults with a `[note: ...]` instead of failing the turn; now returns
  `(results, date_notes)`.
- **H12** `get_agent.py` — dynamic tool masking: while the data storage has no documents,
  `retrieve_information` is removed from `Agent._tools` for that query, so the model
  cannot call it at all; re-added once `parse_html_page` stores a key.
- **H13** `get_agent.py` — identical (name, args) tool calls counted; at ≥3 a nudge is
  appended: repeating won't change the result, move on or submit.
- **H14** `get_agent.py` — after ≥3 consecutive failed `retrieve_information` calls, a
  nudge lists the exact available storage keys and the exit ramps.
- **H15** `tools.py ParseHtmlPage.execute` — when H1 blocks a *constructed* document URL
  under a seen filing directory, the filing's `-index.htm` (already in the seen set) is
  fetched and stored instead, with a note telling the model to pick a real document link
  from the index. Converts a wasted turn into the filing's file listing.
- **H16** `get_agent.py _before_query` — with ≤2 turns left, all tools except
  `submit_final_result` are masked from `Agent._tools`, so a looping model is forced to
  submit instead of ending on MaxTurnsExceeded with an empty answer.

Smoke progression (3 questions, `logs/g3-smoke*`):

| Run | Tool-call errors | Submits | Notes |
|---|---|---|---|
| g3-smoke (H1–H7) | 27 edgar 500 + 24 retrieve no-key | 2/3 | first hardened run |
| g3-smoke3 (H8–H14) | 15 edgar 500, 10 calculator, 26 parse_html blocked | 0/3 | loops, no submit |
| g3-smoke4 (H13v2+H15) | 6 parse_html blocked only; 0 edgar/0 retrieve/0 calc | 0/3 | streak nudges fire, model still loops |
| g3-smoke5 (H16) | pending | pending | forced-submit masking at ≤2 turns |
| g3-smoke6 (H16, 1 q) | **0** | 1/1 | forced submit works, clean answer |
| g3-smoke7 (H17, 1 q) | **0** | 0/1 but non-empty answer via text fallback | per-tool caps force diversification (edgar capped at 30, model switched tools) |

- **H17** `get_agent.py` — per-tool call caps per question (web 25, edgar 30, parse 25,
  retrieve 25, price 15, calc 15); past the cap the tool is masked for the rest of the
  question with an explanatory nudge. Smoke7: edgar_search hit its 30-call cap and the
  model switched to retrieve/web instead of looping to 124 calls.

Harness error budget on the 1-question smoke is now zero tool-call errors; remaining
weakness is model-side (loops, restates the question in the answer) → SFT data quality
(§6g items 9–12), not harness.

### Round 3 (2026-12-17, smoke8/smoke9/smoke10 — 3 fresh questions: CZR EBITDAR, FTAI/AER/WLFC leverage, PFE/SGEN 8-K)

- **Root-cause fix for masking:** the request schema is built from `Agent._tool_defs`,
  not `Agent._tools`, so H12/H16/H17 previously only affected execution, not the schema.
  Masking now goes through `TurnLimit.tool_filter` (schema) plus `_tools.pop` in
  `_before_query` (execution), so a masked tool can neither be called nor executed.
- **H15 v2:** blocked `www.sec.gov/Archives/...` URLs now always fall back to fetching
  the filing's `-index.htm` (public read-only data), even when no search surfaced it.
- **Smoke10 result:** 0 tool-call errors across all 3 questions; 2/3 clean
  `submit_final_result`, 1/3 MaxTurnsExceeded with non-empty fallback answer (model
  emitted text-only turns and never called any tool — model-side, not harness).
- New analysis helper `g3/analyze2.py` counts only `kind == "tool_result"` records
  (the old regex also matched tool names inside the schema JSON, inflating counts).

Tests: `tests/test_g3_tools.py` (H8/H9/H10/H11), full suite 49 passed / 6 pre-existing
failures (unchanged from clean HEAD).

## Out of scope here
LoRA data scale/length, rank/alpha, constrained decoding, DPO (§6g items 9–12).

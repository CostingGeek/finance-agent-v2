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

## Out of scope here
LoRA data scale/length, rank/alpha, constrained decoding, DPO (§6g items 9–12).

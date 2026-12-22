# LLM Research Log — Handover Brief: FAB v2.1 fine-tuning project

## 1. Who / why
Julien D., incoming AI Forward Deployed Engineer at Mistral. Background: corporate
finance (not market finance). Long-term goal: publish a research paper in applied AI
for corporate finance. Strategy: reproduce existing research as a gate, then produce
a novel contribution. Target: first submission within 12–24 months.

## 2. Thesis
A LoRA-fine-tuned small open-weight model (7–14B, runs locally on the dev laptop)
can close most of the accuracy gap vs frontier models on finance-analyst agent tasks,
at a fraction of cost/latency — the FDE-relevant deployment angle. FAB's own
leaderboard shows mid-tier models within a few points of frontier at ~1/50th the cost.

## 3. Benchmark
Vals AI Finance Agent v2.1 (https://www.vals.ai/benchmarks/fabv2-1, paper
arXiv:2508.00828, cs.CE). 27 public questions / 450 licensed validation / 449 private
test. Six tools, 2h limit, dealbreaker-gated partial credit, 3-model LLM jury.
Repo: github.com/vals-ai/finance-agent-v2 (MIT code, CC-BY data). Public questions in
data/public.txt; rubrics in data/public.csv. Hardest categories: Comparables (~52%),
Adjustments (~60%). Mistral Large 4 is already on the leaderboard — our angle is the
small fine-tuned model, not re-running Large 4.

## 4. Hardware (Surface Laptop Ultra, NVIDIA RTX Spark N1X)
32 GB unified (NOT 64), 20-core Arm CPU, Blackwell GPU 6,144 CUDA cores, sm_121,
~229 GB/s bandwidth, 45 GB allocatable to CUDA from WSL. Validated: PyTorch
2.11.0+cu128 in WSL, nvidia-smi works, Ollama inside WSL (systemd), qwen3:14b and
qwen3:32b-q4 pulled. Full config doc: D:\src\docs\Laptop-Setup-2026-12-04.md.

## 5. Gates
G0 hardware validation — DONE 2026-12-05.
G1 baseline (WSL/Ollama runtime): 27 public questions, qwen3:14b zero-shot — DONE
2026-12-05: 26/27 submitted, 324,662 in / 102,243 out tokens (aggregated per question;
~1.12M only if summing per-turn total_input_tokens, which double-counts context across
turns), 0 rate-limit errors. q008 failed on context overflow (see patch 6; that run
predates the fix, not yet rerun). Artifacts: logs/g1-baseline-v2/**/result.json.
G1 initial scoring — DONE 2026-12-06: results/g1-summary.md. Headline: partial credit
0.035 over the 26 judged answers (0.034 over all 27), accuracy 0/26 — zero full-credit
answers. Dominant failure modes: hedged / refusal answers plus a dealbreaker failure in
nearly every category; only General Qualitative (avg 0.121) and Precedents (avg 0.185)
earned partial credit. Local judge is the same 14B model that produced the answers, so
treat these numbers as directional until the frontier-jury confirmation run. NOTE:
"success=true" in result.json means an answer was submitted, NOT that it's correct —
scoring against rubrics is required.
G1-W (NEW, Windows/LM Studio runtime): same 27 public questions on mistral-nemo-12b
(mistral-nemo-instruct-2407, Q4, 64K context) served by LM Studio on Windows native.
Rationale: WSL/Ollama hit memory constraints; the LM Studio run is a NEW BASELINE on the
new runtime, NOT a comparable re-run of G1 (harness patches + model + runtime all changed).
Logs: logs/g1w-v1/ (use this name; early smoke runs used logs/g2-smoke*, logs/par2..4).
G1-W run — DONE 2026-12-16: 27/27 answers produced (initial pass + rerun of 24 failed
questions; see results/g1w-summary.md). Scored vs rubrics with the local nemo-12b judge:
partial credit 0.028, accuracy 0/27 — vs G1's 0.034/0.000, delta -0.006 (directional,
n=27, same-model judge). Dominant failure modes: dealbreaker (must_pass) misses (25/27)
and hedged answers (21/27). Harness bugs found and fixed this run (commits d593c17,
3d3bfe9): Jinja "roles must alternate" 400s killed ~14/27 questions — fixed by merging
consecutive same-role history items in _before_query (CUSTOM_ENDPOINT only); MaxTurnsExceeded
yielded empty answers — fixed with a determine_answer fallback (any submit_final_result
output, else last assistant text).
G2: head-to-head — DONE 2026-12-16 (see results/g1w-summary.md): G1 0.034 vs G1-W 0.028
partial credit, both 0 accuracy (local judge). Frontier-jury confirmation — DONE
2026-12-16 with mistral-large-latest (Mistral Large 4, api.mistral.ai, MISTRAL_API_KEY
in .env): G1 0.000 vs G1-W 0.009 partial credit, both 0/27 accuracy, only q002 nonzero
(0.25). Local-judge scores were inflated by same-model leniency; frontier judge puts both
runs at the floor — see results/g2-frontier-judge.md. Conclusion: zero-shot local models
earn ~no rubric credit; G3 fine-tuning is the lever.
G3: LoRA fine-tune (7–14B) on clean data (licensed validation split or synthetic
EDGAR-derived tasks; NEVER the private test set), re-eval zero-shot, report delta.
G4: draft, arXiv preprint + workshop/applied submission, months 8–12.

Naming decision (2026-12-16): do NOT rename G1 to G0 (G0 is already hardware validation)
and do NOT archive/delete G1 (git history + results/g1-summary.md preserve it). G1 =
WSL/Ollama baseline, G1-W = Windows/LM Studio baseline, G2 = comparison of the two.

## 6. Harness patches (already applied in D:\src\finance-agent-v2 — do not re-clone over)
1. finance_agent/tools.py: EDGARSearch uses SEC free EDGAR FTS
   (https://efts.sec.gov/LATEST/search-index, GET, real-contact User-Agent) instead of
   rate-limited sec-api.io; response normalized to "filings" shape.
2. finance_agent/get_agent.py: create_llm sets metadata.properties.context_window=40960
   for CUSTOM_ENDPOINT models (Ollama clamps num_ctx to GGUF native 40960).
3. Local model wiring: CUSTOM_ENDPOINT=http://localhost:11434/v1, CUSTOM_API_KEY=ollama,
   --model openai/qwen3-14b-ctx128k (ctx128k = qwen3:14b with num_ctx 131072 Modelfile,
   effectively clamped to 40960).
4. finance_agent/tools.py: read-only search tools (edgar_search, web_search) are cached
   on disk under TOOL_CACHE_DIR (default "cache/", gitignored; set TOOL_CACHE_DIR=off to
   disable), keyed by tool name + args, so repeated identical queries don't re-hit APIs.
5. finance_agent/tools.py: EDGARSearch.sec_api_url is env-overridable via SEC_API_URL
   (default unchanged: https://efts.sec.gov/LATEST/search-index); top_n_results default
   lowered 100 -> 20 to keep tool outputs small.
6. finance_agent/get_agent.py: _before_query also truncates oldest history when the
   endpoint returns a 400 "exceeds the available context size" error (Ollama raises a
   plain BadRequestError, not MaxContextWindowExceededError), so context overflow no
   longer kills the run (addresses the failure mode that killed q008 in g1-baseline-v2;
   that run predates the patch — fix not yet confirmed by a rerun).
7. finance_agent/get_agent.py: CUSTOM_CONTEXT_WINDOW env var (default 40960) replaces the
   hardcoded context_window. When CUSTOM_ENDPOINT is set, get_raw_model leaves
   _metadata=None (input_context_window would be None and client-side truncation would
   silently never engage), so create_llm now builds a minimal ModelConfig in that case.
8. finance_agent/get_agent.py: context-overflow recovery matches CONTEXT_OVERFLOW_MARKERS
   (Ollama "exceeds the available context size", llama.cpp/LM Studio "prompt is too long" /
   "exceeds the maximum context size", ...) instead of the Ollama-only string.
9. finance_agent/get_agent.py: with CUSTOM_ENDPOINT, tool call id/call_id are remapped in
   place to 9-char alphanumeric across RawResponse items (responses-API list form and
   completions tool_calls) and ToolResult — llama.cpp Mistral templates reject other IDs.
   Turn nudges are merged into at most one message, and when the last history item is a
   ToolResult the nudge is appended to the tool result text instead of a user TextInput —
   llama.cpp templates reject user-after-tool / consecutive same-role messages.

LM Studio findings (2026-12-16, Windows native, RTX Spark N1X 31 GB):
- Server: `lms server start` → port 1234, no API key needed (CUSTOM_API_KEY=lm-studio).
  The internal backend port (e.g. 51181) requires a key — do not use it.
- Model id: use the `openai/` provider prefix (e.g. openai/mistral-nemo-instruct-2407);
  `mistralai/` routes to the Mistral SDK which double-appends /v1 → POST /v1/v1/... 400.
  Avoid `:` in the model id — it lands in log dir names and breaks Windows paths.
- Load with matching context: `lms load <model> --context-length 65536`; the plain load
  defaults to 8192. Set CUSTOM_CONTEXT_WINDOW to the same value. The loaded instance
  auto-evicts after a TTL (default ~1h) and the next request auto-reloads it at 8192 —
  pin it with `--ttl 86400` and the exact `--identifier mistralai/mistral-nemo-instruct-2407`
  so the short model id in requests resolves to the 65536 instance (a bare identifier
  otherwise auto-loads a second, default 8192-context instance that evicts/conflicts).
  Verify with `lms ps` (CONTEXT column must read 65536).
- KV cache is a shared pool of n_ctx cells across slots: two concurrent sequences whose
  token counts sum past n_ctx fail with "Context size has been exceeded" even though each
  fits alone. Use --parallelism 1 for full-fidelity runs on one model instance.
- "Developer role detected - replacing it with system role" is cosmetic (zero overhead).
- LM Studio reuses prompt-prefix KV across requests (LCP similarity, f_keep ~1.0), so
  follow-up turns in one question are cheap (~1.6-2.3k t/s prompt eval).
- PYTHONIOENCODING=utf-8 needed in Git Bash (console is cp1252; UnicodeEncodeError on ↵).
- Parallelism smoke (4 questions, 5 turns): par 2 ≈ 3m49s, par 3 ≈ 3m09s, par 4 ≈ 5m09s;
  GPU mem peaked 27.6/31.2 GB even at par 4 (weights shared, KV scales per sequence).
  par 4 was SLOWER than par 3 (contention). Recommendation: par 2 for full runs; par 3
  borderline — at 15 turns/64K context KV grows and par 3/4 risk OOM mid-run.


## 6b. G1-W log analysis — tool-call behavior (2026-12-16)

Aggregated over the final G1-W answers (27 questions, logs/g1w-v1 + logs/g1w-v1-rerun,
361 turns / 223 tool calls):

- **Turns are dominated by text-only responses**: 238/361 turns (66%) produced no tool
  call, each followed by a "no tool call" nudge. Avg 13.4 turns/question vs the 15
  cap — nearly every question hit MaxTurnsExceeded and needed the determine_answer
  fallback. The nemo-12b chat model strongly prefers writing prose over calling tools.
- **Tool mix**: parse_html_page 59, web_search 48, price_history 39, edgar_search 38,
  retrieve_information 36, submit_final_result 3 — **calculator was never called**.
- **36% of tool calls fail** (81/223). Breakdown: parse_html_page 46 fails (403/404 on
  hallucinated sec.gov/Archives URLs, unreachable hosts like sec.reportedge.com /
  last10k.com / financials.* , timeouts, utf-8 decode errors), retrieve_information 30
  fails ("key not found in data storage" / prompt without keys — the model invents keys
  instead of using ones from prior parse_html_page calls), edgar_search 4 (efts 500s),
  price_history 1.
- Implication for G3: training data should teach (a) call a tool every turn instead of
  narrating, (b) use only URLs/keys returned by earlier tool outputs (no hallucinated
  SEC archive paths), (c) retrieve_information only with keys actually stored, and
  (d) actually call submit_final_result before the turn cap. Also consider a harness
  guard: reject parse_html_page URLs not seen in edgar_search results.

## 6c. LM Studio server-log review (2026-12-16, fixed runs 13:41–16:20)

- **Zero** "must alternate", "Context size has been exceeded", and KV "failed to find a
  memory slot" errors after the fixes (all 19 alternation errors in the day log are from the
  pre-fix run at 13:02–13:04). The alternation enforcer + pinned 65536-ctx load fully
  solved the server-side failures.
- 5 early requests (13:43) arrived at 86,984 tokens > 65,536 and were rejected; the
  harness's CONTEXT_OVERFLOW_MARKERS truncation recovered them (retry overhead total
  across the run: 0 s reported). Client-side truncation at CUSTOM_CONTEXT_WINDOW=65536
  engages only after the first rejection — acceptable.
- Prompt-cache evictions ("making room for prompt cache entry"): only 7 in ~3 h — the LCP
  prefix cache works well; prompt eval median 1,596 t/s (min 28.5 t/s on first touch of a
  long prompt), generation median 27.8 t/s (21–35). Parallelism 1 is not leaving
  throughput on the table for this workload.
- Harness wall time for 27 questions: 87.6 min total, ~210 s/question avg; slowest q020
  658 s. Zero retry overhead.

## 6d. Harness optimizations from the G1-W log review (2026-12-16)

Implemented (commits after 0fad539):
1. **Disk cache extended to parse_html_page and price_history** (previously only
   web_search / edgar_search). The cache wrapper now also snapshots data-storage entries
   the tool wrote into `state`, so a parse_html_page cache hit still makes the page
   retrievable via retrieve_information. This is the "buffer API responses" lever: repeated
   identical fetches across questions/retries are served from disk.
2. **Tool-output cap in history** (MAX_TOOL_RESULT_CHARS = 40k): oversized tool results
   are truncated with a marker before entering the prompt, cutting context bloat (the
   pre-fix run sent an 86,984-token request) and prompt-eval time.
Not implemented: forcing `tool_choice` on the last turn (model_library has no
tool_choice support); the determine_answer fallback already recovers those answers.

## 6e. G3 fine-tuning setup (Windows-side, RTX Spark N1X, 2026-12-16/17)

Decision: train on the Windows side directly (WSL has no pip/ensurepip and sudo
needs a password); WSL is no longer used for G3.

- Training venv: `.venv-train` (CPython 3.12.16 via py launcher). torch 2.11.0+cu128
  has win-arm64 CUDA wheels — `torch.cuda.is_available()` True on the RTX Spark N1X
  (6144-core Blackwell). transformers 5.27.1, trl 1.20.0, peft 0.22.0, torchao 0.18.0.
- bitsandbytes has no win-arm64 build and torchao int4 needs `mslk` (dummy 0.0.0 wheel
  on PyPI), so the base is quantized **int8 weight-only groupwise (PerGroup(128)) via
  torchao** — 12B base ≈ 12 GB; smoke test with LoRA r=32 (114M trainable, 0.92%)
  + 2048-token forward peaked at 16.9 GB CUDA. Headroom for 8192-token training seqs.
- Base weights: `hf download mistralai/Mistral-Nemo-Instruct-2407` → `hf-cache/nemo-2407-instruct`
  (Apache-2.0). Tokenizer loaded with `fix_mistral_regex=True`.
- GGUF export: prebuilt llama.cpp binaries DO ship win-cuda-arm64 zips
  (`llama-b13399-bin-win-cuda-13.5-arm64.zip`, incl. llama-quantize.exe); convert script
  is now a package (`convert_hf_to_gguf.py` + `conversion/`) pulled from the b13399
  source tarball → `g3/convert_hf_to_gguf.py`, `g3/conversion/`, `g3/llama-bin/`.
- Training data (NEVER the private test set): synthetic EDGAR-grounded questions over
  49 tickers disjoint from the 27 public questions (g3/tickers.txt, g3/gen_questions.py,
  2 batches × 41 questions). Teacher = `mistral-large-latest` via the harness itself
  (CUSTOM_ENDPOINT=https://api.mistral.ai/v1, CUSTOM_API_KEY=$MISTRAL_API_KEY,
  CUSTOM_CONTEXT_WINDOW=131072, `--model openai/mistral-large-latest`; the provider
  prefix is required — get_raw_model splits on "/"). Trajectories logged under
  logs/g3-teacher{,-b2}; g3/logs_to_sft.py keeps only clean ones (tool call every
  turn, no nudge text, no error tool results, submit_final_result called).
- SFT format: HF chat template with tools (`tokenizer.apply_chat_template(messages,
  tools=...)` renders `[AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS]` + `[TOOL_RESULTS]...` —
  matches what LM Studio renders at serving time).
- g3/ scripts: gen_questions.py, logs_to_sft.py, train_lora.py, smoke_train.py,
  judge_frontier.py (frontier jury, same rule as G2).

## 6f. G3 results + learnings (2026-12-17, DONE — frontier-judged)

Full writeup in `results/g3-summary.md`. Headline: **G3 (LoRA) 0.000 vs G1-W 0.009 mean
partial credit under the frontier judge (mistral-large-latest), accuracy 0/27 both,
delta −0.009** — the fine-tune did not lift rubric credit off the floor.

Pipeline that worked (reuse tomorrow):
1. Synthetic questions: `g3/gen_questions.py` (49 tickers disjoint from public set,
   2×41 questions). Teacher = harness + `openai/mistral-large-latest` @ api.mistral.ai
   (CUSTOM_ENDPOINT=https://api.mistral.ai/v1, CUSTOM_API_KEY=$MISTRAL_API_KEY,
   CUSTOM_CONTEXT_WINDOW=131072; provider prefix mandatory). Logs in logs/g3-teacher*.
2. `g3/logs_to_sft.py` -> 44/82 clean trajectories (tool call every turn, no nudges, no
   error results, submit_final_result present) -> g3/sft_data.jsonl (44 recs, p50 15.9k tok).
3. Train: `g3/train_lora.py` in `.venv-train` (torch 2.11.0+cu128 win-arm64 works).
   bf16 base + LoRA r32/alpha64, 1 epoch, bs1 accum8, lr 1e-4, max_length 4096,
   flash-SDPA wrapper (drop all-ones masks + repeat_kv for GQA; cudnn has no Blackwell
   plan, flex needs triton which win-arm64 lacks), `USE_HUB_KERNELS=NO`,
   `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. 6 steps / 1727 s, loss 15.5->10.5.
   Memory: 45.9 GB CUDA window; bf16 base 24.5 GB + ~7 GB transient at 4k w/ checkpointing.
   OOM lessons: 16k math-attn OOMs; bf16@16k OOMs in backward; no-checkpoint @4k OOMs;
   int8 torchao base fits but ~50 tok/s (too slow); prepare_model_for_kbit_training
   fp32 upcast OOMs on bf16 base — use gradient_checkpointing_enable() directly.
4. Export: merge -> `g3/convert_hf_to_gguf.py` (b13399; install gguf from git
   `gguf-py` subdir — PyPI gguf 0.19.0 lacks `tensor_filter`) -> f16 GGUF ->
   `g3/llama-bin/llama-quantize.exe` Q4_K_M (7.1 GB, 4.88 BPW) -> `lms import` as
   `nemo-g3-q4km` (model key is bare `nemo-g3-q4km`, NOT costinggeek/...) ->
   `lms load nemo-g3-q4km --context-length 65536 --ttl 86400 --identifier mistralai/nemo-g3-q4km`
   (must run in background; TUI otherwise). Eval model id: `openai/mistralai/nemo-g3-q4km`.
5. Eval: logs/g3-eval (27/27 answers) -> results/g3-answers.json ->
   `g3/judge_frontier.py` (plain requests to /v1/chat/completions; mistralai SDK import
   is broken in .venv; strip to first '{' last '}' when parsing) -> results/g3-frontier-judged.json.

Behavior deltas G3 vs G1-W (371 vs 361 turns): tool-call turns 38% vs 34%; calculator 12x
vs 0x; submit_final_result 5x vs 3x. Failure modes unchanged in kind (text-only turns,
missing specific figures, hedging).

Learnings / next levers for tomorrow:
- 4096-token truncation cut off late-turn/submit signal — train at 8192 (fits with
  checkpointing+flash patch; 16384 OOMs backward in the 45.9 GB window).
- 44 clean trajectories is thin — regenerate teacher data with the fixed harness (disk
  cache + tool-output cap now active), target >=150 clean, 2-3 epochs.
- Behavior shift alone didn't convert to rubric credit under the frontier judge —
  consider DPO/RL on judged reward, or accept that local 12B may be capped and use the
  frontier model as the production agent (it generated the clean teacher data).
- Judge note: `success=true`/answers present != correct; only frontier jury counts.

## 6g. G3 improvement opportunities — research sweep (2026-12-17)

Sources: logs/g3-eval + logs/g1w-v1 analysis, LM Studio server log 2026-12-16.3.log
(g3-eval window), web research 2026-12-17. Ranked by expected impact / effort.

### Evidence from our logs
- G3-eval: 371 turns, 38% with tool call, 5/27 submits, 45 failed tool results (~19% of
  ~235 calls): parse_html_page 404 on hallucinated sec.gov URLs (9), 403 rate-limit blocks
  (16 across edgar_search/price_history/web_search/parse), retrieve_information
  "must include at least one key" errors: 51 (model invents keys instead of using stored ones).
- LM Studio: requests up to 133,575 tokens against a 65,536 ctx (client-side truncation only
  engages after the first server 400), 58 prompt-cache evictions, tg median 25.4 t/s,
  2 residual Jinja alternation 400s.

### Harness opportunities (cheap, high value)
1. **URL allowlist for parse_html_page**: reject URLs not seen in prior edgar_search /
   web_search outputs (esp. sec.gov/Archives paths). Kills the 404 class entirely.
2. **retrieve_information key guard**: when called without a stored key, return the list of
   available keys + "use one of these" instead of a bare error (turns 51 failures into
   recoveries). Optionally auto-append available keys.
3. **Proactive context trimming**: truncate oldest tool results client-side before the first
   server 400 (we send 133k-token requests; each rejected request wastes a full prefill).
4. **SEC rate-limit hygiene**: descriptive User-Agent with contact email, <=8 req/s,
   exponential backoff >=60 s on 403 (SEC blocks ~10 min on violation), rely on the disk
   cache; same for the pricing API (price_history 403/404s).
5. **Last-turn submit forcing**: on the final 2 turns append "You MUST call
   submit_final_result now with your best answer" — only 5/27 submits happened; the rest
   relied on the determine_answer fallback.
6. **KV-cache quantization** (q8_0 / f8_e4m3) in LM Studio: shrinks KV per token, freeing memory
   for a bigger context window or parallelism 2 at full fidelity.
7. **Speculative decoding** with a small same-family draft model: 20-50% faster TG at ~1-2 GB
   extra VRAM; our tg median is 25 t/s so this directly cuts the ~90 min eval wall time.
8. **Error-feedback prompts in trajectories**: train on failure->recovery pairs (tool error ->
   corrected call), not only clean paths.

### Model/training opportunities
9. **Scale + length of SFT data**: rejection-sampled teacher trajectories at 8192 tokens
   (fits with the flash patch + checkpointing), >=150-500 clean trajectories (literature:
   OpenHands released 67k; RFT beats small clean sets), 2-3 epochs. Our 44@4k/1-epoch was the
   binding constraint, not the model.
10. **LoRA hyperparameters**: r=64 with alpha=256 outperformed r=16-32 in 2026 tool-call
    studies; target all linear modules; keep loss masked to assistant tokens incl. tool-call
    tokens (audit TRL's "dropping fully masked examples" step to ensure tool calls are supervised).
11. **Constrained/grammar decoding at serving** for tool-call JSON (llama.cpp grammars /
    schema-guided): makes malformed tool calls impossible; schema alone doesn't stop
    schema-valid-but-wrong args (hallucinated URLs), which is why #1/#2 matter too.
12. **DPO/RL on judged reward** (frontier-judged scores as reward) instead of pure SFT —
    behavior shifted (calculator 12x, 38% tool turns) but rubric credit stayed 0.

## 7. Runbook
WSL/Ollama (legacy G1 runtime):
cd /mnt/d/src/finance-agent-v2 (WSL Ubuntu)
export CUSTOM_ENDPOINT=http://localhost:11434/v1 CUSTOM_API_KEY=ollama
nohup uv run --no-sync finance-agent --question-file data/public.txt \
  --model openai/qwen3-14b-ctx128k --max-turns 15 --parallelism 2 \
  --log-dir logs/<run-name> > /tmp/<run>.log 2>&1 &

Windows/LM Studio (G1-W runtime, primary from 2026-12-16):
cd D:\src\finance-agent-v2
lms server start                      # port 1234; lms load <model> --context-length 65536 first
$env:PYTHONIOENCODING="utf-8"; $env:CUSTOM_ENDPOINT="http://127.0.0.1:1234/v1"; $env:CUSTOM_API_KEY="lm-studio"; $env:CUSTOM_CONTEXT_WINDOW="65536"
.venv\Scripts\finance-agent --question-file data\public.txt --model openai/mistral-nemo-instruct-2407 --max-turns 15 --parallelism 2 --log-dir logs\g1w-v1

Gotchas: --output-dir requires --task-id (skip it); model needs provider/ prefix (openai/,
NOT mistralai/ — see section 6); no `:` in the model id (breaks Windows log paths);
use `uv run --no-sync` in WSL (nvidia-cusparselt-cu12 wheel metadata bug); PyTorch on ARM64
needs the explicit cu128 index; WSL is NAT mode (Ollama must run inside WSL);
keys live in repo .env (TAVILY/SEC_EDGAR/PRICING_DATA_API_KEY) — never commit .env.

## 8. Publication logistics
arXiv first submission needs an endorsement (post-Jan-2026 rules: institutional email
alone insufficient). Endorsement is per-domain; CS is one domain, so one CS-domain
endorser covers cs.*. Candidate pool: Mistral researchers with heavy arXiv CS records
(Lample, Lacroix, Mensch, Le Scao). Personal contacts checked: Gauthier Vasseur
(Berkeley Haas, Fisher Center — corporate-finance domain expert, good co-author
candidate, NOT an arXiv endorser), Massi Amrouche (cs.RO/eess.SY, possible CS
endorser), Gregory Renard (one 2020 arXiv paper — below endorser bar). Target venue:
cs.CE or cs.AI on arXiv + peer-reviewed workshop/applied track; q-fin would need a
separate q-fin endorser — avoid unless needed.

## 9. Working agreements
- Mechanical work (aggregation, judging, repo hygiene) delegated to Vibe CLI locally;
  human reviews outputs. CLI writes only to results/ or docs/, never logs/, never .env.
- Never train on private test questions. Report error bars (27 public samples is
  directional). Local judge for iteration; one frontier-jury confirmation run at the end.
- Never share API keys or credentials in chat; keys stay in .env.
## 6h. Mistral open-weight releases as of 2026-12-17 — relevance screen

- **Devstral-Small-2-24B-Instruct-2512** (mistralai, Apache 2.0, 256K ctx, 24B dense,
  vision, SWE-bench Verified 68.0%): Mistral's agentic tool-use model. Q4_K_M GGUF
  ~14 GB -> fits the 31 GB RTX Spark N1X; on LM Studio hub as
  `mistralai/devstral-small-2-2512`, unsloth GGUFs on HF. **Most relevant candidate**:
  zero-shot eval on the 27 public questions, and/or G5 fine-tune base (already
  tool-call-native, 2x our Nemo base).
- **Mistral Small 4 (119B MoE, 6.5B active, 256K ctx, Apache 2.0, 2026-03)**: too big
  for local 31 GB even at Q4 (~65 GB); usable as API teacher only.
- **Mistral 5 Nano / Flash "NemoChonk"** (open weights released 2026-12-17, 1M ctx):
  Nano ~6.7B active, single-GPU, fits easily — candidate for fast harness smoke tests
  or speculative-decoding draft; Flash 422B API-only locally.
- **Mistral Large 4** (1T params, open weights 2026-10-29): API-only; already our
  frontier judge/teacher tier.

## 6i. G5 attempt — fine-tune Devstral-Small-2-24B locally (2026-12-19, BLOCKED by hardware)

Goal: G5 = LoRA on Devstral-Small-2-24B-Instruct-2512 (best local zero-shot, G1-D 0.0101/27).
Box: 32 GB unified RAM, 45.96 GB CUDA window -> 24B bf16 (48 GB) cannot be materialized.

- mistralai HF checkpoint is vLLM-format keys (tok_embeddings/layers.N.attention.wk...);
  unsloth HF copy (`unsloth/Devstral-Small-2-24B-Instruct-2512`, 49 GB, mistral3 wrapper +
  ministral3 text_config) downloaded to hf-cache/devstral-small-2-hf.
- transformers 5.27.1: AutoModelForCausalLM rejects Mistral3Config; Mistral3ForConditionalGeneration
  loads but hangs on plain load (48 GB bf16 > RAM); quanto Int8 at load works ONLY via the
  top-level mistral3 wrapper class (25.4 GB CUDA, verified). Ministal3ForCausalLM + quanto
  quantizes 0 layers (47 GB).
- torchao int8 post-load: OOM during training (fragmentation; expandable_segments unsupported
  on win-arm64).
- quanto int8 (Mistral3ForConditionalGeneration) trained 27/27 steps but loss -> 0 with
  grad_norm nan (diverged), and adapter save fails: "model is quantized with quanto and is
  not serializable".
- Conclusion: 24B fine-tune is not viable on 32 GB. Production local agent = Devstral
  zero-shot (G1-D, 0.0101). Next lever: DPO on Nemo 12B with judge rationales.
- quanto + optimum-quanto installed in .venv-train; g3/test_load_devstral.py documents the
  working load path.

## 6j. LM Studio runtime: CPU vs GPU on RTX Spark N1X (2026-12-20, SOLVED)

Symptom: llama-server at 100%+ CPU, nvidia-smi 0-1% util during inference; server
loaded with --n-gpu-layers 0 and --ctx-size 8192 after a reboot.

Root cause: LM Studio was using the plain `llama.cpp-win-arm64` backend (CPU-only:
ggml-cpu.dll, no CUDA). The NVIDIA backend `llama.cpp-win-arm64-nvidia-cuda13` was
installed but NOT selected. Fix: `lms runtime select llama.cpp-win-arm64-nvidia-cuda13@2.89.0`,
then reload with `lms load <model> --gpu max -c 65536 -y`.

Measured (nemo-g4-q4km, 12B q4_k_m, 2000-token essay):
- CPU backend: ~12.8 t/s sustained, GPU 1% util. (Earlier "24.75 t/s" logs were CPU too —
  Grace 20-core CPU + unified memory bandwidth.)
- CUDA13 backend: 33.7 t/s, GPU 92-94% util, 18.1 GB resident. ~2.6x faster.

Also: server context must be set at load time (-c 65536); CUSTOM_CONTEXT_WINDOW only
reaches the client. With ctx 8192, long prompts fail ("request exceeds context size").

G5 DPO runbook: g3/build_dpo_pairs.py (pairs from teacher SFT + model rejects on
synthetic questions), g3/train_dpo.py (TRL DPOTrainer, ref via adapter-disable,
beta 0.1, lr 5e-6), reject generation via logs/g5-reject2 on nemo-g4-q4km.

## 6k. G6 trajectory-DPO + KV-thrashing fix (2026-12-21)

G6 (28 full-transcript DPO pairs, 2 ep, 8192tok): frontier judge 0.0000/27, all db_fail.
Root cause visible in answers: Nemo 12B answers the WRONG question (q001: AAPL price
instead of CRWD). All Nemo runs share this grounding failure (G1-W 0.009, G4/G5/G6 0.000);
Devstral-Small-2 zero-shot stays the best local agent (0.0101).

Serving: LM Studio f16 KV @ ctx 65536 x parallel 4 thrashes (prompt states 10 GB >
8 GB cache limit, evicted every request). Fixed by direct llama-server on CUDA13 backend
(g3/serve_tuned.sh): `--cache-type-k/v q8_0 --parallel 1 --ctx-size 65536` -> prefix
caching engages (12.5k-token prompt prefill 16.8s -> 10.7s on repeat), 28 t/s decode.

## 6l. Session state — end of December 2026 (regroup in January)

### Scoreboard (frontier judge, 27 public questions)
| Run | mean | notes |
|---|---|---|
| G1-D Devstral-Small-2 zero-shot | **0.0101** | best local; production agent |
| G1-W Nemo base zero-shot | 0.009 | |
| G4 Nemo+LoRA SFT (66 recs) | 0.000 | all db_fail |
| G5 answer-level DPO (22 pairs) | 0.000 | all db_fail |
| G6 trajectory-level DPO (28 pairs) | 0.000 | all db_fail; Nemo answers wrong question (q001 AAPL vs CRWD) |

### Working setup (verified)
- LM Studio runtime: `llama.cpp-win-arm64-nvidia-cuda13@2.89.0` (selected via
  `lms runtime select`), else CPU-only at 12.8 t/s. CUDA: 33.7 t/s.
- Tuned serving (KV thrash fix): direct llama-server `g3/serve_tuned.sh` on port 1235,
  `--cache-type-k/v q8_0 --parallel 1 --ctx-size 65536 --n-gpu-layers 999`.
  Eval with CUSTOM_ENDPOINT=http://127.0.0.1:1235/v1. Prefix caching verified.
- Training: `.venv-train/Scripts/python.exe` (torch 2.11 cu128, trl 1.20 DPOTrainer).
  USE_HUB_KERNELS=NO required (triton missing on win-arm64). datasets map forced
  in-process (Windows spawn crash). SDPA masked fallback in g3/train_lora.py.
  Merge in a fresh process (g3/merge_dpo.py) — in-trainer merge OOMs.
- Disk: keep an eye on D: (was 100% full; removed Devstral HF caches ~98 GB).

### Key files
- DPO: g3/build_dpo_pairs.py, g3/build_dpo_traj_pairs.py, g3/train_dpo.py, g3/merge_dpo.py
- Models: g3/lora-out-dpo(-dpo2), merged-bf16-dpo(-dpo2), nemo-dpo-q4km / nemo-dpo2-q4km in LM Studio
- Results: results/g{4,5,6}-*, results/g1d-*; summaries results/g5-summary.md, g6-summary.md

### Open items for January
- Tavily credits reset Jan 1; Mistral API has ~$50 credit left.
- Regenerate teacher trajectories (g3/synthetic_questions_b3_retry.txt + warm disk cache).
- Consider: bigger SFT/DPO data scale, or accept Devstral zero-shot as local ceiling and
  benchmark a frontier API model as upper bound.
- Mistral 5 Nano (NemoChonk 95B-A7B MoE) released 2026-12-17: too big to serve locally
  (53 GB q4 > 45.96 GB window); possible cheap API teacher/judge (6.7B active).

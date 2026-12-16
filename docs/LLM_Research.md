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
G1 baseline: 27 public questions, qwen3:14b zero-shot — DONE 2026-12-05: 26/27 submitted,
324,662 in / 102,243 out tokens (aggregated per question; ~1.12M only if summing per-turn
total_input_tokens, which double-counts context across turns), 0 rate-limit errors.
q008 failed on context overflow (see patch 6; that run predates the fix, not yet rerun).
Artifacts: logs/g1-baseline-v2/**/result.json in D:\src\finance-agent-v2.
G2: aggregate results + local-judge scoring vs rubrics — DONE 2026-12-06:
results/g1-summary.md. Headline: partial credit 0.035 over the 26 judged answers (0.034
over all 27), accuracy 0/26 — zero full-credit answers. Dominant failure modes: hedged /
refusal answers plus a dealbreaker failure in nearly every category; only General
Qualitative (avg 0.121) and Precedents (avg 0.185) earned partial credit. Local judge is
the same 14B model that produced the answers, so treat these numbers as directional until
the frontier-jury confirmation run. NOTE: "success=true" in result.json means an answer
was submitted, NOT that it's correct — scoring against rubrics is required.
G3: LoRA fine-tune (7–14B) on clean data (licensed validation split or synthetic
EDGAR-derived tasks; NEVER the private test set), re-eval zero-shot, report delta.
G4: draft, arXiv preprint + workshop/applied submission, months 8–12.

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


## 7. Runbook
cd /mnt/d/src/finance-agent-v2 (WSL Ubuntu)
export CUSTOM_ENDPOINT=http://localhost:11434/v1 CUSTOM_API_KEY=ollama
nohup uv run --no-sync finance-agent --question-file data/public.txt \
  --model openai/qwen3-14b-ctx128k --max-turns 15 --parallelism 2 \
  --log-dir logs/<run-name> > /tmp/<run>.log 2>&1 &

Gotchas: --output-dir requires --task-id (skip it); model needs provider/ prefix;
use `uv run --no-sync` (nvidia-cusparselt-cu12 wheel metadata bug); PyTorch on ARM64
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
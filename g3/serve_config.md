# H7 — LM Studio serving config for the G3 model (next run)

Goal: raise token-generation speed (tg t/s, median 25.4 in the g3-eval window) and
reduce KV-cache evictions ("making room for prompt cache entry" warnings) by changing
only the serving configuration — no model or harness changes. Expected effect:
**20–50% tg gain and fewer KV evictions** (H7 in docs/G3_Harness_Plan.md).

Baseline evidence: `C:/Users/jdelv/.lmstudio/server-logs/2026-12/2026-12-16.3.log`
(see `g3/bench_serve.py` for how these lines are parsed). Measure with
`g3/bench_serve.py` before and after applying this config.

## 1. KV-cache quantization (q8_0)

Quantizing the KV cache to q8_0 roughly halves KV memory per token, so fewer
"making room for prompt cache entry, removing oldest entry" evictions at 65k context,
and slightly faster attention over long contexts.

Preferred via `lms` (LM Studio CLI), if the installed version supports the flag
(check `lms load --help`):

```
lms load costinggeek/nemo-g3-q4km \
  --context-length 65536 --ttl 86400 --identifier mistralai/nemo-g3-q4km \
  --cache-type-k q8_0 --cache-type-v q8_0
```

If `lms load` does not accept the cache-type flags, either set "KV cache quantization:
q8_0" in the LM Studio app's model-load dialog for this model, or serve directly with
the bundled llama-server binary (same flags LM Studio passes under the hood):

```
g3/llama-bin/llama-server.exe \
  -m g3/nemo-g3-q4_k_m.gguf \
  -c 65536 --ttl 86400 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --host 127.0.0.1 --port 1234
```

(Keep the port/host aligned with `CUSTOM_ENDPOINT=http://127.0.0.1:1234/v1`.)

## 2. Speculative decoding with a small same-family draft model

A small same-family draft model proposes tokens that the 12B target verifies in one
pass, typically lifting tg 20–50% at these sequence lengths.

```
lms load costinggeek/nemo-g3-q4km \
  --context-length 65536 --ttl 86400 --identifier mistralai/nemo-g3-q4km \
  --speculative-draft-model <small-mistral-family-gguf-already-in-lm-studio>
```

Pick the smallest Mistral/Nemotron-family instruct GGUF already present in LM Studio
(e.g. a Q4_K_M of mistral-7b-instruct or smaller); it must be the same tokenizer
family as the target or verification will reject most drafts. llama-server equivalent:
`-md <draft.gguf> --draft-max 16` (tune `--draft-max` 8–16; higher draft counts help
only if acceptance stays high).

If speculative decoding destabilizes the tool-call format (the harness depends on
exact tool-call JSON), fall back to KV quantization alone — it has no effect on output
format.

## 3. Full load command to try next run

```
lms unload mistralai/nemo-g3-q4km 2>nul || rem   # drop any stale instance
lms load costinggeek/nemo-g3-q4km \
  --context-length 65536 --ttl 86400 --identifier mistralai/nemo-g3-q4km \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --speculative-draft-model <small-same-family-draft>
lms ps        # CONTEXT must read 65536; confirm the draft model is attached
```

## 4. How to verify the effect

```
# before changing anything:
PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe g3/bench_serve.py --tag before
# apply the config above, then:
PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe g3/bench_serve.py --tag after
```

`bench_serve.py` asks q001/q004/q020 (data/public.txt lines 1/4/20) via
`CUSTOM_ENDPOINT` and reports wall time plus tg / prompt-eval stats and KV-eviction
counts parsed from the LM Studio server log. Compare the `before`/`after` JSON
reports (`g3/bench_serve_<tag>.json`): success = median tg up 20–50% and eviction
count down.

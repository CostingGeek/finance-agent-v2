"""H7 benchmark: run 3 public questions against LM Studio (CUSTOM_ENDPOINT) and
report wall time plus tg / prompt-eval stats parsed from the LM Studio server log.

Questions: q001, q004, q020 = data/public.txt lines 1, 4, 20 (override with --lines).

Usage (Git Bash, from D:\\src\\finance-agent-v2):
  PYTHONIOENCODING=utf-8 CUSTOM_ENDPOINT=http://127.0.0.1:1234/v1 CUSTOM_API_KEY=lm-studio \\
    .venv/Scripts/python.exe g3/bench_serve.py --tag before
  # ... change serving config (g3/serve_config.md), then:
  PYTHONIOENCODING=utf-8 CUSTOM_ENDPOINT=http://127.0.0.1:1234/v1 CUSTOM_API_KEY=lm-studio \\
    .venv/Scripts/python.exe g3/bench_serve.py --tag after

Env:
  CUSTOM_ENDPOINT            OpenAI-compatible base URL (default http://127.0.0.1:1234/v1)
  CUSTOM_API_KEY             key for the endpoint (default "lm-studio"; never printed)
  BENCH_MODEL                model id to request (default mistralai/nemo-g3-q4km)
  LMSTUDIO_SERVER_LOG_DIR    LM Studio server-log root (default C:/Users/jdelv/.lmstudio/server-logs)

Output: g3/bench_serve_<tag>.json + a human-readable summary on stdout.
Only stdlib is used. The API key is never written to the report.
"""

import argparse
import json
import os
import pathlib
import re
import statistics
import time
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
PUBLIC_TXT = ROOT / "data" / "public.txt"

DEFAULT_ENDPOINT = "http://127.0.0.1:1234/v1"
DEFAULT_LOG_DIR = r"C:/Users/jdelv/.lmstudio/server-logs"

# llama-server timing lines in the LM Studio server log, e.g.:
#   slot print_timing: ... | prompt eval time =   2038.00 ms /  3314 tokens ( 0.61 ms per token, 1626.11 tokens per second)
#   slot print_timing: ... |      eval time =   3305.23 ms /    81 tokens (41.32 ms per token,   24.20 tokens per second)
#   slot print_timing: ... | n_gen = 100, tg = 23.11 t/s, tg_3s = 23.34 t/s
RE_PROMPT_EVAL = re.compile(
    r"prompt eval time =\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens"
    r"\s*\(\s*[\d.]+\s*ms per token,\s*([\d.]+)\s*tokens per second\)"
)
RE_EVAL = re.compile(
    r"(?<!prompt )eval time =\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens"
    r"\s*\(\s*[\d.]+\s*ms per token,\s*([\d.]+)\s*tokens per second\)"
)
RE_TG_SAMPLE = re.compile(r"n_gen =\s*\d+,\s*tg =\s*([\d.]+) t/s")
RE_KV_EVICT = re.compile(r"making room for prompt cache entry", re.IGNORECASE)


def latest_server_log(log_dir: pathlib.Path) -> pathlib.Path:
    """Newest *.log under <log_dir>/YYYY-MM/ (LM Studio layout)."""
    candidates = sorted(log_dir.glob("*/*.log"))
    if not candidates:
        raise FileNotFoundError(
            "no server logs found under %s — is LM Studio running?" % log_dir
        )
    return candidates[-1]


def read_new_log_text(log_path: pathlib.Path, offset: int) -> tuple[str, int]:
    """Return (text appended since offset, new offset). Handles log rollover."""
    size = log_path.stat().st_size
    if offset > size:  # log was truncated/rolled over; read from the start
        offset = 0
    with open(log_path, "rb") as f:
        f.seek(offset)
        data = f.read()
    return data.decode("utf-8", errors="replace"), size


def parse_log_slice(text: str) -> dict:
    prompt_eval_tps = []   # prompt-eval tokens per second
    prompt_tokens = []
    gen_tps = []           # tg tokens per second from "eval time" lines
    gen_tokens = []
    tg_samples = []        # tg t/s from "n_gen" progress lines
    kv_evictions = 0
    for line in text.splitlines():
        m = RE_PROMPT_EVAL.search(line)
        if m:
            prompt_tokens.append(int(m.group(2)))
            prompt_eval_tps.append(float(m.group(3)))
            continue
        m = RE_EVAL.search(line)
        if m:
            gen_tokens.append(int(m.group(2)))
            gen_tps.append(float(m.group(3)))
            continue
        m = RE_TG_SAMPLE.search(line)
        if m:
            tg_samples.append(float(m.group(1)))
            continue
        if RE_KV_EVICT.search(line):
            kv_evictions += 1
    return {
        "prompt_tokens": sum(prompt_tokens),
        "prompt_eval_tokens_per_sec_mean": (
            round(statistics.mean(prompt_eval_tps), 2) if prompt_eval_tps else None
        ),
        "gen_tokens": sum(gen_tokens),
        "tg_tokens_per_sec_median": (
            round(statistics.median(gen_tps), 2) if gen_tps else None
        ),
        "tg_samples_median": (
            round(statistics.median(tg_samples), 2) if tg_samples else None
        ),
        "kv_evictions": kv_evictions,
    }


def ask(endpoint: str, api_key: str, model: str, question: str, max_tokens: int) -> dict:
    """Single non-streaming chat completion; returns wall time + usage."""
    url = endpoint.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": question}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": False,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + api_key,
        },
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    wall = time.perf_counter() - t0
    usage = body.get("usage", {})
    choice = (body.get("choices") or [{}])[0]
    finish = choice.get("finish_reason")
    content = choice.get("message", {}).get("content", "")
    return {
        "wall_seconds": round(wall, 2),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "finish_reason": finish,
        "answer_chars": len(content or ""),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", default="last", help="report file suffix: g3/bench_serve_<tag>.json")
    ap.add_argument("--lines", default="1,4,20", help="1-based data/public.txt line numbers")
    ap.add_argument("--max-tokens", type=int, default=1024)
    args = ap.parse_args()

    endpoint = os.environ.get("CUSTOM_ENDPOINT", DEFAULT_ENDPOINT)
    api_key = os.environ.get("CUSTOM_API_KEY", "lm-studio")
    model = os.environ.get("BENCH_MODEL", "mistralai/nemo-g3-q4km")
    log_dir = pathlib.Path(os.environ.get("LMSTUDIO_SERVER_LOG_DIR", DEFAULT_LOG_DIR))

    all_lines = PUBLIC_TXT.read_text(encoding="utf-8").splitlines()
    selected = []
    for n in (int(x) for x in args.lines.split(",")):
        qid = "q%03d" % n
        selected.append((qid, n, all_lines[n - 1].strip()))

    print("endpoint=%s model=%s log_dir=%s" % (endpoint, model, log_dir))
    print("questions: %s" % ", ".join("%s=line %d" % (q, n) for q, n, _ in selected))

    results = []
    for qid, line_no, question in selected:
        log_path = latest_server_log(log_dir)
        offset = log_path.stat().st_size
        r = ask(endpoint, api_key, model, question, args.max_tokens)
        # give the server a beat to flush timing lines, then parse what it logged
        time.sleep(1.0)
        new_text, _ = read_new_log_text(log_path, offset)
        r["qid"] = qid
        r["public_txt_line"] = line_no
        r["server_log"] = parse_log_slice(new_text)
        results.append(r)
        s = r["server_log"]
        print(
            "%s wall=%.1fs prompt_tok=%s gen_tok=%s | server: tg_med=%s t/s, "
            "prompt_eval=%.1f tok/s, kv_evictions=%d"
            % (
                qid, r["wall_seconds"], r["prompt_tokens"], r["completion_tokens"],
                s["tg_tokens_per_sec_median"],
                s["prompt_eval_tokens_per_sec_mean"] or 0.0,
                s["kv_evictions"],
            ),
            flush=True,
        )

    tg_medians = [r["server_log"]["tg_tokens_per_sec_median"] for r in results
                  if r["server_log"]["tg_tokens_per_sec_median"]]
    pe_means = [r["server_log"]["prompt_eval_tokens_per_sec_mean"] for r in results
                if r["server_log"]["prompt_eval_tokens_per_sec_mean"]]
    summary = {
        "tag": args.tag,
        "endpoint": endpoint,
        "model": model,
        "total_wall_seconds": round(sum(r["wall_seconds"] for r in results), 2),
        "tg_tokens_per_sec_median_overall": (
            round(statistics.median(tg_medians), 2) if tg_medians else None
        ),
        "prompt_eval_tokens_per_sec_mean_overall": (
            round(statistics.mean(pe_means), 2) if pe_means else None
        ),
        "kv_evictions_total": sum(r["server_log"]["kv_evictions"] for r in results),
        "per_question": results,
    }
    out = HERE / ("bench_serve_%s.json" % args.tag)
    out.write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print("summary: total_wall=%.1fs tg_med=%s t/s prompt_eval=%.1f tok/s kv_evictions=%d"
          % (summary["total_wall_seconds"], summary["tg_tokens_per_sec_median_overall"],
             summary["prompt_eval_tokens_per_sec_mean_overall"] or 0.0,
             summary["kv_evictions_total"]))
    print("wrote %s" % out)


if __name__ == "__main__":
    main()

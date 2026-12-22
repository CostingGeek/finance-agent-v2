"""Build trajectory-level DPO pairs for G6.

For each synthetic question in a harness run dir we pair:
  prompt   = [system, user question]
  chosen   = full clean teacher trajectory (from sft.jsonl), messages[2:]
  rejected = full model trajectory from the run logs (all turns, incl. messy ones)

Usage:
  build_dpo_traj_pairs.py <log_dir> <sft.jsonl> <questions.txt> <out.jsonl>
"""

import json
import pathlib
import re
import sys

from logs_to_sft import load_json, assistant_message, NUDGE_MARKERS, ERROR_MARKERS


def convert_question_relaxed(qdir):
    """Like logs_to_sft.convert_question but keeps messy trajectories."""
    qdir = pathlib.Path(qdir)
    turns_dir = qdir / "turns"
    turn_dirs = sorted(p for p in turns_dir.iterdir() if p.is_dir())
    histories = {t.name: load_json(t / "history.json") for t in turn_dirs if (t / "history.json").exists()}
    results = {}
    for t in turn_dirs:
        rp = t / "result.json"
        if rp.exists():
            results[t.name] = load_json(rp)
    if not histories or not results:
        return None
    history = histories[sorted(histories)[-1]]
    turn_names = sorted(results)
    earlier = [assistant_message(results[n]) for n in turn_names]

    messages = []
    ei = 0
    for item in history:
        kind = item.get("kind")
        if kind == "system":
            messages.append({"role": "system", "content": item.get("text", "")})
        elif kind == "text":
            messages.append({"role": "user", "content": item.get("text", "")})
        elif kind == "raw_response":
            if ei >= len(earlier):
                return None
            msg, _ = earlier[ei]
            ei += 1
            messages.append(msg)
        elif kind == "tool_result":
            tc = item.get("tool_call", {})
            res = item.get("result")
            res_s = res if isinstance(res, str) else json.dumps(res)
            messages.append({
                "role": "tool",
                "tool_call_id": tc.get("call_id") or tc.get("id"),
                "name": tc.get("name"),
                "content": res_s[:6000],
            })
        else:
            return None
    if ei == len(earlier) - 1:
        messages.append(earlier[-1][0])
    elif ei != len(earlier):
        return None
    if len(messages) < 3 or messages[0].get("role") != "system" or messages[1].get("role") != "user":
        return None
    return {"messages": messages}


def norm(s):
    return re.sub(r"\s+", " ", (s or "").strip()).lower()


def sanitize_ids(messages):
    """Chat template requires tool_call ids of exactly 9 alphanumeric chars."""
    import itertools
    counter = itertools.count(1)
    mapping = {}

    def new_id(old):
        if old not in mapping:
            n = next(counter)
            mapping[old] = format(n, "09x")[:9]
        return mapping[old]

    out = []
    for m in messages:
        m = dict(m)
        if m.get("role") == "assistant" and m.get("tool_calls"):
            m["tool_calls"] = [dict(tc, id=new_id(tc.get("id"))) for tc in m["tool_calls"]]
        if m.get("role") == "tool" and m.get("tool_call_id"):
            m["tool_call_id"] = new_id(m["tool_call_id"])
        out.append(m)
    return out


def main():
    log_dir, sft_p, questions_p, out_p = sys.argv[1:5]
    questions = [l.strip() for l in open(questions_p, encoding="utf-8") if l.strip()]
    qid_by_norm = {norm(q): f"q{i + 1:03d}" for i, q in enumerate(questions)}

    # teacher trajectories keyed by normalized question text
    teacher = {}
    for line in open(sft_p, encoding="utf-8"):
        rec = json.loads(line)
        msgs = rec["messages"]
        if len(msgs) >= 3 and msgs[1].get("role") == "user":
            qtext = msgs[1]["content"].split("\n", 1)[1] if "\n" in msgs[1]["content"] else msgs[1]["content"]
            teacher.setdefault(norm(qtext), []).append(msgs)

    run_root = pathlib.Path(log_dir)
    qdirs = sorted(run_root.glob("finance/*/*/q*"))
    # keep only the latest run dir per question
    latest = {}
    for qd in qdirs:
        latest[qd.name] = qd
    pairs = 0
    with open(out_p, "w", encoding="utf-8") as f:
        for qid, qd in sorted(latest.items()):
            rec = convert_question_relaxed(qd)
            if rec is None:
                continue
            msgs = rec["messages"]
            qtext = msgs[1]["content"].split("\n", 1)[1] if "\n" in msgs[1]["content"] else msgs[1]["content"]
            tlist = teacher.get(norm(qtext))
            if not tlist:
                continue
            chosen_msgs = tlist[0]
            # cap teacher tool results too, so chosen fits max_length
            chosen_msgs = [dict(m, content=(m["content"][:6000] if m.get("role") == "tool" and isinstance(m.get("content"), str) else m.get("content"))) for m in chosen_msgs]
            chosen_msgs = sanitize_ids(chosen_msgs)
            rejected = sanitize_ids(msgs[2:])
            if not rejected or norm(json.dumps(rejected)) == norm(json.dumps(chosen_msgs[2:])):
                continue
            f.write(json.dumps({
                "prompt": msgs[:2],
                "chosen": chosen_msgs[2:],
                "rejected": rejected,
            }, ensure_ascii=False) + "\n")
            pairs += 1
    print(f"{pairs} trajectory pairs -> {out_p}")


if __name__ == "__main__":
    main()

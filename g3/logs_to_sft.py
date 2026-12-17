"""Convert finance-agent harness logs into clean SFT trajectories (jsonl).

Reads <log-dir>/finance/<model>/<run>/qNNN/{turns,trajectory_atif.json} and emits
one record per question to g3/sft_data.jsonl:
    {"messages": [...], "tools": [...]}

A trajectory is kept only if it is "clean":
  - every assistant turn except the last makes >= 1 tool call
  - the last assistant turn calls submit_final_result
  - no harness nudge user-messages (text-only turn / turn-cap warnings)
  - no tool result containing obvious error markers
"""
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).parent

NUDGE_MARKERS = ("produced no tool call", "turn(s) left before the run ends", "Only ")
ERROR_MARKERS = ("Traceback", "key not found", "Unprocessable Entity", "403", "404",
                 "Connection error", "timed out", "Error:")


def load_json(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def assistant_message(result):
    qr = result.get("query_result", {})
    text = qr.get("output_text")
    calls = []
    for c in qr.get("tool_calls") or []:
        calls.append({
            "id": c.get("call_id") or c.get("id"),
            "type": "function",
            "function": {"name": c.get("name"), "arguments": c.get("args") or "{}"},
        })
    msg = {"role": "assistant", "content": text if text else None}
    if calls:
        msg["tool_calls"] = calls
    return msg, calls


def convert_question(qdir):
    qdir = pathlib.Path(qdir)
    turns_dir = qdir / "turns"
    turn_dirs = sorted(p for p in turns_dir.iterdir() if p.is_dir())
    histories = {t.name: load_json(t / "history.json") for t in turn_dirs if (t / "history.json").exists()}
    results = {}
    for t in turn_dirs:
        rp = t / "result.json"
        if rp.exists():
            results[t.name] = load_json(rp)
    if not histories:
        return None, "no history"
    last_name = sorted(histories)[-1]
    history = histories[last_name]
    # assistant messages for all turns except the last, in order
    turn_names = sorted(results)
    earlier = [assistant_message(results[n]) for n in turn_names]

    messages = []
    ei = 0
    for item in history:
        kind = item.get("kind")
        if kind == "system":
            messages.append({"role": "system", "content": item.get("text", "")})
        elif kind == "text":
            t = item.get("text", "")
            if any(m in t for m in NUDGE_MARKERS):
                return None, "nudge present"
            messages.append({"role": "user", "content": t})
        elif kind == "raw_response":
            if ei >= len(earlier):
                return None, "history/result mismatch"
            msg, _ = earlier[ei]
            ei += 1
            messages.append(msg)
        elif kind == "tool_result":
            tc = item.get("tool_call", {})
            res = item.get("result")
            res_s = res if isinstance(res, str) else json.dumps(res)
            if any(m in res_s for m in ERROR_MARKERS):
                return None, "tool error present"
            messages.append({
                "role": "tool",
                "tool_call_id": tc.get("call_id") or tc.get("id"),
                "name": tc.get("name"),
                "content": res_s[:40000],
            })
        else:
            return None, f"unknown kind {kind}"
    if ei == len(earlier) - 1:
        # history excludes the final turn's own response; append it
        final_msg, _ = earlier[-1]
        messages.append(final_msg)
    elif ei != len(earlier):
        return None, "history/result mismatch"
    final_msg = next((m for m in reversed(messages) if m["role"] == "assistant"), None)
    if final_msg is None:
        return None, "no final assistant message"

    # clean checks
    for m in messages:
        if m["role"] == "assistant" and m is not final_msg:
            if not m.get("tool_calls"):
                return None, "text-only assistant turn"
    if not any(c["function"]["name"] == "submit_final_result" for c in final_msg.get("tool_calls", [])):
        return None, "no submit_final_result"
    if len([m for m in messages if m["role"] == "assistant"]) < 2:
        return None, "too few turns"
    tools = load_json(qdir / "trajectory_atif.json")["agent"]["tool_definitions"]
    return {"messages": messages, "tools": tools}, None


def main(log_dir, out_path):
    log_dir = pathlib.Path(log_dir)
    out_path = pathlib.Path(out_path)
    qdirs = sorted(p for p in log_dir.glob("finance/*/*/q*") if p.is_dir())
    kept, rejected = 0, {}
    with open(out_path, "w", encoding="utf-8") as f:
        for q in qdirs:
            rec, why = convert_question(q)
            if rec is None:
                rejected[why] = rejected.get(why, 0) + 1
                continue
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1
    print(f"kept {kept}/{len(qdirs)} -> {out_path}")
    print("rejection reasons:", json.dumps(rejected, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "logs/g3-teacher",
         sys.argv[2] if len(sys.argv) > 2 else str(HERE / "sft_data.jsonl"))

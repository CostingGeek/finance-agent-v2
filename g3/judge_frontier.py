"""Frontier-judge FAB v2.1 answers with mistral-large-latest (api.mistral.ai).

FAB v2.1 rule (per docs/LLM_Research.md):
  - evaluate every rubric criterion: pass/fail + one-line reason
  - must_pass criteria (if any) are dealbreakers: any fail -> score 0
  - hedged answer -> score 0
  - otherwise score = severity-weighted partial credit
  - accuracy = 1 iff every criterion passes and not hedged

Usage: judge_frontier.py <answers.json> <out.json>
  answers.json: {"q001": {"answer": ...}, ...} (see results/g1w-answers.json)
"""
import csv
import json
import os
import pathlib
import sys

from dotenv import load_dotenv
from mistralai import Mistral

HERE = pathlib.Path(__file__).parent
ROOT = HERE.parent

SYSTEM = """You are a strict expert grader for the Vals AI Finance Agent Benchmark v2.1.
You are given a question, its rubric (a JSON list of criteria with severity weights),
and a candidate answer. Evaluate EACH criterion independently as pass or fail.
Rules:
- A criterion passes only if the answer explicitly and correctly satisfies it.
- If the answer is hedged (e.g. 'it depends', 'possibly', refuses to commit) mark hedged=true.
- must_pass criteria are dealbreakers: if any fails, score must be 0.
- Otherwise score = sum(severity of passed criteria) / sum(severity of all criteria).
- accuracy = 1.0 if every criterion passes and the answer is not hedged, else 0.0.
Respond ONLY with JSON matching the schema."""

USER_TMPL = """Question:
{question}

Rubric (JSON list of criteria):
{rubric}

Candidate answer:
{answer}

Return JSON:
{{
  "per_criterion": [{{"criteria": <criteria text>, "pass": true/false, "reason": "one line"}}],
  "hedged": true/false,
  "db_fail": true/false,
  "passed": "<n>/<total>",
  "score": <0..1>,
  "accuracy": <0.0 or 1.0>,
  "reasons": ["one line per FAILED criterion"]
}}"""


def main(answers_path, out_path):
    load_dotenv(ROOT / ".env", override=True)
    key = os.environ["MISTRAL_API_KEY"]
    client = Mistral(api_key=key)
    answers = json.load(open(answers_path, encoding="utf-8"))
    rows = list(csv.DictReader(open(ROOT / "data" / "public.csv", encoding="utf-8")))
    questions = {}
    for i, row in enumerate(rows, 1):
        questions[f"q{i:03d}"] = row

    out = {}
    for qid in sorted(answers):
        if qid not in questions:
            continue
        ans = answers[qid]
        answer_text = ans.get("answer") or ans.get("final_result") or str(ans)
        row = questions[qid]
        prompt = USER_TMPL.format(question=row["Question"], rubric=row["Rubric"], answer=answer_text)
        resp = client.chat.complete(
            model="mistral-large-latest",
            messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
            temperature=0,
            response_format={"type": "json_object"},
        )
        try:
            j = json.loads(resp.choices[0].message.content)
        except Exception:
            j = {"per_criterion": [], "hedged": False, "db_fail": False,
                 "passed": "0/0", "score": 0.0, "accuracy": 0.0,
                 "reasons": ["judge parse error: " + resp.choices[0].message.content[:200]]}
        out[qid] = {
            "type": row["Question Type"],
            "score": j.get("score", 0.0),
            "accuracy": j.get("accuracy", 0.0),
            "hedged": j.get("hedged", False),
            "db_fail": j.get("db_fail", False),
            "passed": j.get("passed", "?"),
            "reasons": j.get("reasons", []),
        }
        print(qid, out[qid]["score"], out[qid]["passed"], flush=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    n = len(out)
    mean = sum(v["score"] for v in out.values()) / n
    acc = sum(1 for v in out.values() if v["accuracy"] >= 1.0)
    print(f"wrote {out_path}: mean score {mean:.4f}, accuracy {acc}/{n}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

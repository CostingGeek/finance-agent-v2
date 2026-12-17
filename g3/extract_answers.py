"""Extract {qNNN: final_answer} from a harness log dir's results.json files.

Usage: extract_answers.py <log_dir> <out.json>
"""
import json, sys, glob, os

log_dir, out = sys.argv[1], sys.argv[2]
answers = {}
for rj in glob.glob(os.path.join(log_dir, '*', '*', '*', 'results.json')):
    try:
        r = json.load(open(rj, encoding='utf-8', errors='replace'))
    except Exception:
        continue
    for q, rec in (r.items() if isinstance(r, dict) else []):
        if isinstance(rec, dict) and q.startswith('q'):
            answers[q] = rec.get('final_answer') or ''
if not answers:
    # per-question result.json layout
    for rj in glob.glob(os.path.join(log_dir, '*', '*', '*', 'q*', 'result.json')):
        q = os.path.basename(os.path.dirname(rj))
        try:
            rec = json.load(open(rj, encoding='utf-8', errors='replace'))
            answers[q] = rec.get('final_answer') or ''
        except Exception:
            answers[q] = ''
json.dump(answers, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(f'{len(answers)} answers -> {out}')

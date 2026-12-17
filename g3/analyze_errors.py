import json, sys, glob, os, re
from collections import Counter

root = sys.argv[1]
errs = Counter()
examples = {}
total_calls = Counter()
for qdir in sorted(glob.glob(os.path.join(root, '*', '*', '*', 'q*'))):
    q = os.path.basename(qdir)
    for tf in sorted(glob.glob(os.path.join(qdir, 'turns', 'turn_*'))):
        try:
            h = json.load(open(os.path.join(tf, 'history.json'), encoding='utf-8'))
        except Exception:
            continue
        msgs = h if isinstance(h, list) else h.get('messages', [])
        for m in msgs:
            if m.get('kind') == 'tool_result':
                name = m.get('tool_call', {}).get('name', '?')
                total_calls[name] += 1
                res = str(m.get('result', ''))
                if m.get('is_error') or 'Error' in res[:200] or 'error' in res[:120].lower():
                    # categorize
                    key = None
                    if 'must include at least one key' in res: key = 'retrieve_info: no key'
                    elif 'Invalid date format' in res: key = 'web_search: bad date'
                    elif 'Unprocessable Entity' in res or '422' in res[:60]: key = 'parse_html: 422'
                    elif '403' in res[:60] or 'Forbidden' in res[:80]: key = 'http 403'
                    elif '429' in res[:60] or 'rate limit' in res.lower()[:120]: key = 'http 429 rate limit'
                    elif 'Failed to connect' in res: key = 'connect fail'
                    elif 'timed out' in res.lower()[:150] or 'Timeout' in res[:150]: key = 'timeout'
                    elif 'exceeds the available context' in res: key = 'context overflow'
                    elif res.strip().startswith(('[', '{')) is False and len(res) < 300: key = 'other short: ' + res[:80]
                    else: key = 'other'
                    if key:
                        errs[(name, key)] += 1
                        examples.setdefault((name, key), (q, tf, res[:300]))

print('=== total tool calls ===')
for k, v in total_calls.most_common(): print(f'{v:4d}  {k}')
print('=== error categories ===')
for (name, key), v in errs.most_common(30):
    print(f'{v:4d}  {name:22s} {key}')
print('=== examples ===')
for (name, key), (q, tf, ex) in list(examples.items())[:15]:
    print(f'--- {name} / {key} ({q})\n{ex[:280]}\n')

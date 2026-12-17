import json, sys, glob, os, re
from collections import Counter

root = sys.argv[1]
for qdir in sorted(glob.glob(os.path.join(root, '*', '*', '*', 'q*'))):
    q = os.path.basename(qdir)
    calls = Counter()
    errs = Counter()
    submits = 0
    for tf in sorted(glob.glob(os.path.join(qdir, 'turns', 'turn_*', 'history.json'))):
        h = json.load(open(tf, encoding='utf-8', errors='replace'))
        for m in h:
            if not isinstance(m, dict):
                continue
            if m.get('kind') == 'tool_result':
                name = m.get('tool_call', {}).get('name', '?')
                calls[name] += 1
                if name == 'submit_final_result':
                    submits += 1
                res = str(m.get('result', ''))
                if m.get('is_error') or 'ERROR' in res[:200] or res[:3] in ('500', '422', '403', '429'):
                    if 'must include at least one key' in res: errs['retrieve: no key'] += 1
                    elif 'was not found in the data storage' in res or 'not found in the data storage' in res: errs['retrieve: bad key'] += 1
                    elif 'not found in prior tool outputs' in res: errs['parse_html: blocked URL'] += 1
                    elif 'invalid expression' in res: errs['calculator: invalid'] += 1
                    elif 'Invalid' in res and 'date' in res.lower(): errs['date format'] += 1
                    elif res.startswith(('500', '422', '403', '429')): errs['http ' + res[:3]] += 1
                    elif 'Rate limited' in res or 'rate limit' in res.lower()[:100]: errs['rate limited'] += 1
                    elif 'exceeds the available context' in res: errs['context overflow'] += 1
                    else: errs['other: ' + res[:60].replace('\n', ' ')] += 1
    print(f'{q}: submits={submits} calls={dict(calls)}')
    for k, v in errs.most_common(10):
        print(f'    {v:3d}  {k}')

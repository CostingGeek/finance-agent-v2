import json, sys, glob, os, re
from collections import Counter

root = sys.argv[1]
for qdir in sorted(glob.glob(os.path.join(root, '*', '*', '*', 'q*'))):
    q = os.path.basename(qdir)
    try:
        r = json.load(open(os.path.join(qdir, 'result.json'), encoding='utf-8'))
        err = (r.get('final_error') or {}).get('type')
        ans = str(r.get('final_answer'))[:110].replace('\n', ' ')
    except Exception as e:
        err, ans = f'no result ({e})', ''
    calls = Counter()
    for tf in glob.glob(os.path.join(qdir, 'turns', 'turn_*', 'history.json')):
        txt = open(tf, encoding='utf-8').read()
        calls.update(re.findall(r'"name": "([a-z_]+)"', txt))
    submits = sum(1 for tf in glob.glob(os.path.join(qdir, 'turns', 'turn_*', 'history.json'))
                  if '"name": "submit_final_result"' in open(tf, encoding='utf-8').read())
    print(f'{q}: err={err} submits={submits} calls={dict(calls)}')
    print(f'   ans: {ans}')

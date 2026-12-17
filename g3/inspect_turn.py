import json, sys, glob, os
p = sys.argv[1]
turns = sorted(glob.glob(os.path.join(p, 'turns', 'turn_*')))
print('turn files:', len(turns))
t = turns[-1]
h = json.load(open(os.path.join(t, 'history.json')))
msgs = h if isinstance(h, list) else h.get('messages', h)
for m in msgs[-8:]:
    c = m.get('content', '')
    if isinstance(c, list):
        c = ' '.join(x.get('text', '')[:200] for x in c if isinstance(x, dict))
    print(m.get('role'), '|', str(c)[:260].replace('\n', ' '))
# key errors
n = 0
for tf in turns:
    try:
        txt = open(os.path.join(tf, 'history.json'), encoding='utf-8').read()
        n += txt.count('must include at least one key')
    except Exception:
        pass
print('key-error occurrences:', n)
# tool call names in order
calls = []
for tf in turns:
    try:
        txt = open(os.path.join(tf, 'history.json'), encoding='utf-8').read()
        import re
        calls += re.findall(r'"name": "([a-z_]+)"', txt)
    except Exception:
        pass
from collections import Counter
print(Counter(calls))

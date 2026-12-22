import time, urllib.request, json, sys

PORT = sys.argv[1] if len(sys.argv) > 1 else '1235'

def call(msgs, max_tokens=300):
    req = urllib.request.Request(
        f'http://127.0.0.1:{PORT}/v1/chat/completions',
        data=json.dumps({'model': 'nemo-dpo2-q4km', 'messages': msgs, 'max_tokens': max_tokens}).encode(),
        headers={'Content-Type': 'application/json'})
    t = time.time()
    r = json.loads(urllib.request.urlopen(req, timeout=900).read())
    dt = time.time() - t
    u = r.get('usage', {})
    return dt, u.get('prompt_tokens'), u.get('completion_tokens'), u.get('completion_tokens', 0) / dt

# long system prompt (~18k tokens) to trigger prompt-state caching behavior
big = 'You are a financial agent. ' + ('Tool definitions and instructions. ' * 2500)
msgs = [{'role': 'system', 'content': big}, {'role': 'user', 'content': 'Count from 1 to 100, comma separated.'}]

for i in range(2):
    dt, pt, ct, tps = call(msgs)
    print(f'call {i+1}: {dt:.1f}s prompt={pt} completion={ct} -> {tps:.1f} t/s')

import urllib.request
import json

data = json.dumps({
    "user_id": "all",
    "mode": "force",
    "llm_report": False,
    "min_new_attempts": 20
}).encode('utf-8')

req = urllib.request.Request("http://127.0.0.1:8000/api/train", data=data, method="POST", headers={'Content-Type': 'application/json'})
try:
    with urllib.request.urlopen(req) as f:
        print(f.status, f.read().decode('utf-8'))
except Exception as e:
    print(e)

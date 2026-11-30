"""Minimal HTTP client example; requires the API server to be running."""

import json
from urllib.request import Request, urlopen

request = Request(
    "http://127.0.0.1:8000/generate",
    data=json.dumps({"prompt": "Explain KV caching in one sentence.", "max_tokens": 64}).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urlopen(request) as response:
    print(response.read().decode())

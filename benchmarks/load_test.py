"""Send concurrent generation requests to a running MiniVLLM API."""

import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from urllib.request import Request, urlopen


def send_request(url: str, prompt: str, max_tokens: int = 64) -> float:
    payload = json.dumps({"prompt": prompt, "max_tokens": max_tokens}).encode("utf-8")
    request = Request(url, data=payload, headers={"Content-Type": "application/json"})
    started = perf_counter()
    with urlopen(request, timeout=300):
        pass
    return perf_counter() - started


def load_test(url: str, prompts: list[str], concurrency: int = 4) -> list[float]:
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        return list(executor.map(lambda prompt: send_request(url, prompt), prompts))

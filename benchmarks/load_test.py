"""Replay planned generation requests against a running MiniVLLM API."""

import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from http.client import HTTPException
from math import isfinite
from threading import Barrier
from time import monotonic, perf_counter, sleep
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from api.schemas import GenerateResponse
from benchmarks.results import RequestResult, Trial

MAX_REPLAY_CLIENTS = 64


@dataclass(frozen=True, slots=True)
class WorkloadRequest:
    request_id: str
    prompt: str
    offset_seconds: float
    max_tokens: int
    temperature: float = 0.0

    def __post_init__(self):
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise ValueError("request_id must be a nonempty string")
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("prompt must be a nonempty string")
        if (
            type(self.offset_seconds) not in (int, float)
            or not isfinite(self.offset_seconds)
            or self.offset_seconds < 0
        ):
            raise ValueError("offset_seconds must be finite and nonnegative")
        if type(self.max_tokens) is not int or not 1 <= self.max_tokens <= 2048:
            raise ValueError("max_tokens must be an integer from 1 to 2048")
        if type(self.temperature) not in (int, float) or self.temperature != 0:
            raise ValueError("the shared workload requires greedy decoding (temperature=0)")


def post_json(url, payload, *, timeout=60):
    request = Request(
        url, json.dumps(payload).encode("utf-8"), {"Content-Type": "application/json"}
    )
    return urlopen(request, timeout=timeout)


def run_schedule(clients, jobs, request, *, initial_clients: int = 0):
    """Run offset/item pairs and return trial timing and rows in workload order."""
    barrier = Barrier(initial_clients + 1, timeout=10) if initial_clients else None

    def invoke(index, item):
        if barrier is not None and index < initial_clients:
            barrier.wait()
        return request(item, started)

    started = monotonic()
    futures = []
    for index, (offset, item) in enumerate(jobs):
        if barrier is None:
            sleep(max(0.0, started + offset - monotonic()))
        futures.append(clients.submit(invoke, index, item))
    if barrier is not None:
        barrier.wait()
    samples = [future.result() for future in futures]
    return started, monotonic() - started, samples


def _generate(url: str, item: WorkloadRequest, origin: float) -> RequestResult:
    started = monotonic()
    row = RequestResult(item.request_id, item.offset_seconds, started - origin, 0.0)
    try:
        with post_json(
            url,
            {
                "prompt": item.prompt,
                "max_tokens": item.max_tokens,
                "temperature": item.temperature,
            },
            timeout=300,
        ) as response:
            row.http_status = response.status
            body = GenerateResponse(**json.load(response))
        row.server_request_id = body.request_id
        row.server_latency_seconds = body.latency_ms / 1000
        row.input_tokens = body.input_tokens
        row.output_tokens = body.output_tokens
        row.finish_reason = body.finish_reason
        row.text = body.text
        if body.finish_reason == "cancelled":
            row.error = "generation cancelled"
        elif (
            body.input_tokens < 1
            or not 1 <= body.output_tokens <= item.max_tokens
            or (body.finish_reason == "length" and body.output_tokens != item.max_tokens)
        ):
            row.error = "response token usage disagrees with the request"
    except HTTPError as exc:
        detail = ""
        with exc, suppress(OSError, HTTPException):
            detail = exc.read(4096).decode(errors="replace").strip()
        row.http_status = exc.code
        row.error = f"HTTP {exc.code}: {detail or exc.reason}"
    except (OSError, HTTPException, TypeError, ValueError) as exc:
        row.error = f"{type(exc).__name__}: {exc}"
    row.latency_seconds = monotonic() - started
    return row


def replay_http(
    url: str, workload: list[WorkloadRequest], *, client_concurrency: int = MAX_REPLAY_CLIENTS
) -> Trial:
    if not workload:
        raise ValueError("the workload must contain at least one request")
    if client_concurrency < 1:
        raise ValueError("client concurrency must be positive")
    workers = min(len(workload), client_concurrency)
    initial_clients = workers if all(item.offset_seconds == 0 for item in workload) else 0
    with ThreadPoolExecutor(max_workers=workers) as clients:
        _, elapsed, rows = run_schedule(
            clients,
            [(item.offset_seconds, item) for item in workload],
            lambda item, started: _generate(url, item, started),
            initial_clients=initial_clients,
        )
    return Trial(elapsed, rows)


def send_request(url: str, prompt: str, max_tokens: int = 64) -> float:
    started = perf_counter()
    with post_json(url, {"prompt": prompt, "max_tokens": max_tokens}, timeout=300):
        pass
    return perf_counter() - started


def load_test(url: str, prompts: list[str], concurrency: int = 4) -> list[float]:
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        return list(executor.map(lambda prompt: send_request(url, prompt), prompts))

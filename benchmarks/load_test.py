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

    def invoke(index, item, queued):
        if barrier is not None and index < initial_clients:
            barrier.wait()
        return request(item, started, queued)

    started = monotonic()
    futures = []
    for index, (offset, item) in enumerate(jobs):
        if barrier is None:
            sleep(max(0.0, started + offset - monotonic()))
        futures.append(clients.submit(invoke, index, item, monotonic()))
    if barrier is not None:
        barrier.wait()
    samples = [future.result() for future in futures]
    return started, monotonic() - started, samples


def _read_stream(response, row: RequestResult, started: float) -> None:
    event = None
    fragments = []
    for line in response:
        line = line.decode().rstrip("\r\n")
        if not line:
            event = None
        elif line.startswith("event: "):
            event = line.removeprefix("event: ")
        elif line.startswith("data: "):
            data = line.removeprefix("data: ")
            if event == "done" and data == "[DONE]":
                if not row.server_request_id or row.output_tokens is None:
                    break
                row.text = "".join(fragments)
                return
            if event == "request":
                row.server_request_id = json.loads(data)["request_id"]
            elif event == "token":
                received = monotonic()
                fragment = json.loads(data)["text"]
                if fragment and row.time_to_first_text_seconds is None:
                    row.time_to_first_text_seconds = received - started
                fragments.append(fragment)
            elif event == "usage":
                usage = json.loads(data)
                row.input_tokens = usage["input_tokens"]
                row.output_tokens = usage["output_tokens"]
                row.finish_reason = usage["finish_reason"]
            elif event == "error":
                raise ValueError(json.loads(data)["detail"])
    raise ValueError("incomplete SSE response")


def _generate(
    url: str, item: WorkloadRequest, origin: float, *, stream: bool = False
) -> RequestResult:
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
            if stream:
                _read_stream(response, row, started)
            else:
                body = GenerateResponse(**json.load(response))
                row.server_request_id = body.request_id
                row.server_latency_seconds = body.latency_ms / 1000
                row.input_tokens = body.input_tokens
                row.output_tokens = body.output_tokens
                row.finish_reason = body.finish_reason
                row.text = body.text
        if row.finish_reason == "cancelled":
            row.error = "generation cancelled"
        elif (
            row.finish_reason not in ("length", "eos")
            or type(row.input_tokens) is not int
            or row.input_tokens < 1
            or type(row.output_tokens) is not int
            or not 1 <= row.output_tokens <= item.max_tokens
            or (row.finish_reason == "length" and row.output_tokens != item.max_tokens)
        ):
            row.error = "response token usage disagrees with the request"
    except HTTPError as exc:
        detail = ""
        with exc, suppress(OSError, HTTPException):
            detail = exc.read(4096).decode(errors="replace").strip()
        row.http_status = exc.code
        row.error = f"HTTP {exc.code}: {detail or exc.reason}"
    except (OSError, HTTPException, KeyError, TypeError, ValueError) as exc:
        row.error = f"{type(exc).__name__}: {exc}"
    row.latency_seconds = monotonic() - started
    return row


def replay_http(
    url: str,
    workload: list[WorkloadRequest],
    *,
    client_concurrency: int = MAX_REPLAY_CLIENTS,
    stream: bool = False,
    annotate=None,
) -> Trial:
    if not workload:
        raise ValueError("the workload must contain at least one request")
    if client_concurrency < 1:
        raise ValueError("client concurrency must be positive")
    workers = min(len(workload), client_concurrency)
    initial_clients = workers if all(item.offset_seconds == 0 for item in workload) else 0

    def request(item, started, queued):
        row = (
            _generate(url + "/stream", item, started, stream=True)
            if stream
            else _generate(url, item, started)
        )
        row.client_enqueued_offset_seconds = queued - started
        return row

    with ThreadPoolExecutor(max_workers=workers) as clients:
        origin, elapsed, rows = run_schedule(
            clients,
            [(item.offset_seconds, item) for item in workload],
            request,
            initial_clients=initial_clients,
        )
    if annotate is not None:
        annotate(rows, origin)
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

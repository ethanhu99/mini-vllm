import json
from dataclasses import asdict
from io import BytesIO
from urllib.error import HTTPError

import pytest

from benchmarks.benchmark import load_workload
from benchmarks.capture_continuous_baseline import stream
from benchmarks.load_test import WorkloadRequest, replay_http
from benchmarks.results import summarize_latencies, summarize_trials, write_report


@pytest.mark.parametrize("text", ["", "visible"])
def test_benchmark_stream_accepts_success_with_or_without_visible_text(monkeypatch, text):
    start = 'event: request\ndata: {"request_id":"test"}\n\n'
    tokens = f'event: token\ndata: {{"text":"{text}"}}\n\n' if text else ""
    usage = 'event: usage\ndata: {"output_tokens":1,"finish_reason":"eos"}\n\n'
    body = (start + tokens + usage + "event: done\ndata: [DONE]\n\n").encode()
    monkeypatch.setattr("benchmarks.capture_continuous_baseline.post", lambda *_: BytesIO(body))
    _, first_text, observed, usage_values = stream("unused", "prompt", 1)
    assert observed == text
    assert (first_text is None) == (not text)
    assert usage_values == {"output_tokens": 1, "finish_reason": "eos"}


@pytest.mark.parametrize("tail", ["event: error\ndata: {}\n\n", "event: done\ndata: wrong\n\n", ""])
def test_benchmark_stream_rejects_errors_and_truncation(monkeypatch, tail):
    body = ("event: request\ndata: {}\n\nevent: usage\ndata: {}\n\n" + tail).encode()
    monkeypatch.setattr("benchmarks.capture_continuous_baseline.post", lambda *_: BytesIO(body))
    with pytest.raises(RuntimeError, match="incomplete SSE response"):
        stream("unused", "prompt", 1)


@pytest.mark.parametrize(("samples", "p95"), [([], 0.0), ([3], 3.0), ([10, 1], 9.55)])
def test_latency_summary_uses_inclusive_p95(samples, p95):
    assert summarize_latencies(samples)["p95_seconds"] == pytest.approx(p95)


def test_http_replay_saves_order_arrivals_and_failures(monkeypatch, tmp_path):
    class Response(BytesIO):
        status = 200

    payloads = []

    def post(url, payload, *, timeout):
        payloads.append(payload)
        if payload["prompt"] == "fail":
            raise HTTPError(url, 429, "Too Many Requests", {}, BytesIO(b'{"detail":"queue full"}'))
        return Response(
            json.dumps(
                {
                    "request_id": "server-ok",
                    "input_tokens": 4,
                    "output_tokens": 1,
                    "finish_reason": "eos",
                    "text": "",
                    "latency_ms": 12,
                    "tokens_per_second": 5,
                }
            ).encode()
        )

    monkeypatch.setattr("benchmarks.load_test.post_json", post)
    workload = [
        WorkloadRequest("one", "ok", 0, 8),
        WorkloadRequest("two", "fail", 0.02, 8),
    ]
    trial = replay_http("http://localhost/generate", workload)
    ok, error = trial.requests
    assert [row.request_id for row in trial.requests] == ["one", "two"]
    assert {payload["prompt"] for payload in payloads} == {"ok", "fail"}
    assert all(payload["max_tokens"] == 8 and payload["temperature"] == 0 for payload in payloads)
    assert ok.server_request_id == "server-ok"
    assert ok.output_tokens == 1 and ok.error is None
    assert ok.server_latency_seconds == pytest.approx(0.012)
    assert error.scheduled_offset_seconds == 0.02
    assert error.started_offset_seconds >= error.scheduled_offset_seconds
    assert error.http_status == 429 and error.error == 'HTTP 429: {"detail":"queue full"}'

    summary = summarize_trials([trial])
    assert summary["completed"] == 1 and summary["failures"] == 1
    assert summary["median_output_tokens_per_second"] == pytest.approx(1 / trial.wall_seconds)
    assert summary["p95_latency_seconds"] == ok.latency_seconds

    path = tmp_path / "report.json"
    write_report(
        path, {"workload": {"requests": [asdict(item) for item in workload]}, "trial": trial}
    )
    assert load_workload(path, {}) == workload
    assert json.loads(path.read_text())["trial"]["requests"][1]["error"] == error.error


@pytest.mark.parametrize(
    ("ids", "offsets", "message"),
    [
        (("a", "a"), (0, 1), "IDs must be unique"),
        (("a", "b"), (1, 0), "must be ordered"),
    ],
)
def test_workload_rejects_ambiguous_replays(tmp_path, ids, offsets, message):
    path = tmp_path / "workload.json"
    requests = [
        asdict(WorkloadRequest(request_id, "prompt", offset, 1))
        for request_id, offset in zip(ids, offsets, strict=True)
    ]
    path.write_text(json.dumps({"requests": requests}))
    with pytest.raises(ValueError, match=message):
        load_workload(path, {})

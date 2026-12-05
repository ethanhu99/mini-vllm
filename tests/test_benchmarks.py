import json
import sys
from dataclasses import asdict
from io import BytesIO
from threading import Barrier, Lock
from time import monotonic
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest
import torch

from benchmarks import benchmark as benchmark_cli
from benchmarks.benchmark import load_workload
from benchmarks.capture_continuous_baseline import stream
from benchmarks.load_test import WorkloadRequest, replay_http
from benchmarks.report import tables
from benchmarks.results import (
    RequestResult,
    Trial,
    summarize_arrivals,
    summarize_latencies,
    summarize_trials,
    write_report,
)
from benchmarks.timing import RequestTiming, trace_transformers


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
    assert (
        ok.scheduled_offset_seconds
        <= ok.client_enqueued_offset_seconds
        <= ok.started_offset_seconds
    )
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


@pytest.mark.parametrize("visible", [False, True])
def test_shared_sse_replay_times_visible_text_and_accepts_eos_only(monkeypatch, visible):
    class Response(BytesIO):
        status = 200

    fragment = b'event: token\ndata: {"text":"visible"}\n\n' if visible else b""
    response = Response(
        b'event: request\ndata: {"request_id":"server-id"}\n\n'
        + fragment
        + b'event: usage\ndata: {"input_tokens":4,"output_tokens":1,"finish_reason":"eos"}\n\n'
        + b"event: done\ndata: [DONE]\n\n"
    )

    def post(url, payload, *, timeout):
        assert url.endswith("/generate/stream")
        return response

    monkeypatch.setattr("benchmarks.load_test.post_json", post)
    workload = [WorkloadRequest("one", "prompt", 0, 1)]
    row = replay_http("http://localhost/generate", workload, stream=True).requests[0]
    assert row.error is None and row.output_tokens == 1
    assert row.server_request_id == "server-id"
    assert row.text == ("visible" if visible else "")
    assert (row.time_to_first_text_seconds is not None) == visible


def test_transformers_timing_preserves_stopping_criteria_and_excludes_padding(monkeypatch):
    times = iter([1.1, 1.2, 1.3, 1.4])
    monkeypatch.setattr("benchmarks.timing.monotonic", lambda: next(times))

    def existing(*_):
        return False

    def generate(*, stopping_criteria):
        original, record = stopping_criteria
        assert original is existing
        for _ in range(3):
            assert record(None, None) is False

    runner = SimpleNamespace(model=SimpleNamespace(generate=generate), device=torch.device("cpu"))
    traces = [RequestTiming(1.0), RequestTiming(1.04)]
    with trace_transformers(runner, traces):
        runner.model.generate(stopping_criteria=[existing])
    eos = RequestResult("a", 0, 0, 0.5, output_tokens=1, finish_reason="eos")
    full = RequestResult("b", 0, 0, 0.5, output_tokens=3, finish_reason="length")
    for trace, row in zip(traces, [eos, full], strict=True):
        trace.annotate(row, 1.0)
    assert eos.sampled_token_offsets_seconds == pytest.approx([0.2])
    assert full.sampled_token_offsets_seconds == pytest.approx([0.2, 0.3, 0.4])
    summary = summarize_trials([Trial(0.5, [eos, full])])
    assert summary["p50_engine_ttft_seconds"] == pytest.approx(0.18)
    assert summary["p50_engine_queue_seconds"] == pytest.approx(0.08)
    assert summary["p95_inter_token_seconds"] == pytest.approx(0.1)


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


def test_fixed_concurrency_reuses_clients_for_the_rest_of_the_workload(monkeypatch):
    first_wave = Barrier(2, timeout=5)
    lock = Lock()
    active = peak = 0

    def generate(url, item, origin):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        if item.request_id in ("0", "1"):
            first_wave.wait()
        with lock:
            active -= 1
        return RequestResult(item.request_id, 0, monotonic() - origin, 0)

    monkeypatch.setattr("benchmarks.load_test._generate", generate)
    workload = [WorkloadRequest(str(index), "prompt", 0, 1) for index in range(5)]
    trial = replay_http("unused", workload, client_concurrency=2)
    assert peak == 2
    assert [row.request_id for row in trial.requests] == [item.request_id for item in workload]


def test_arrival_summary_uses_launches_even_when_requests_fail():
    trial = Trial(
        wall_seconds=4,
        requests=[
            RequestResult("a", 0, 0.1, 1),
            RequestResult("b", 0.25, 0.35, 1, error="HTTP 429"),
            RequestResult("c", 0.5, 0.6, 1),
        ],
    )
    summary = summarize_arrivals([trial])
    assert summary["median_client_launch_rate_requests_per_second"] == pytest.approx(4)
    assert summary["p95_client_launch_delay_seconds"] == pytest.approx(0.1)


def test_git_metadata_is_optional(monkeypatch, tmp_path):
    def missing_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(benchmark_cli.subprocess, "run", missing_git)
    assert benchmark_cli.git_metadata(tmp_path) == {"commit": None, "worktree_dirty": None}


def test_cli_replays_suite_with_saved_run_settings(monkeypatch, tmp_path):
    path = tmp_path / "load.json"
    replay = tmp_path / "replay.json"
    captured = []
    monkeypatch.setattr(benchmark_cli, "snapshot_download", lambda *args, **kwargs: "/model")

    def run_mode(mode, snapshot, scenarios, args, reference):
        captured.append(
            (mode, scenarios, args.device, args.rounds, args.warmups, args.engine_configs)
        )
        return {"status": "complete", "engine_config": {"max_num_seqs": 5}}

    monkeypatch.setattr(benchmark_cli, "run_mode", run_mode)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark",
            str(path),
            "--suite",
            "load",
            "--device",
            "cpu",
            "--modes",
            "continuous",
            "--rounds",
            "2",
            "--warmups",
            "0",
        ],
    )
    assert benchmark_cli.main() == 0

    monkeypatch.setattr(sys, "argv", ["benchmark", str(replay), "--workload", str(path)])
    assert benchmark_cli.main() == 0
    first, second = captured
    assert first[:5] == second[:5]
    assert second[5] == {"continuous": {"max_num_seqs": 5}}
    scenarios = second[1]
    assert [scenario.client_concurrency for scenario in scenarios[:4]] == [1, 2, 4, 8]
    assert all(scenario.requests == scenarios[0].requests for scenario in scenarios[:4])
    assert [scenario.offered_requests_per_second for scenario in scenarios[4:]] == [4, 12]
    for scenario in scenarios[4:]:
        assert len(scenario.requests) == 48
        assert [item.offset_seconds for item in scenario.requests] == [
            index / scenario.offered_requests_per_second for index in range(48)
        ]


def test_report_keeps_measured_errors_failed_warmups_and_unavailable_backends():
    report = {
        "run_config": {"http_protocol": "json"},
        "workload": {
            "scenarios": [
                {
                    "name": "concurrency-1",
                    "client_concurrency": 1,
                    "requests": [{"request_id": "one", "max_tokens": 8}],
                }
            ]
        },
        "serving": {
            "continuous": {
                "status": "failed",
                "scenarios": {
                    "concurrency-1": {
                        "status": "failed",
                        "summary": {"failures": 1},
                        "trials": [{"requests": [{"request_id": "one", "error": "HTTP 429"}]}],
                        "warmup_failures": [
                            {"warmup": 1, "request_id": "one", "error": "HTTP 504"}
                        ],
                    }
                },
            },
            "paged-int4": {"status": "skipped", "reason": "TorchAO unavailable"},
        },
    }
    summary, requests = tables({"sweep": report})
    assert [(row["status"], row["error"]) for row in summary] == [
        ("failed", None),
        ("skipped", "TorchAO unavailable"),
    ]
    assert [(row["phase"], row["error"], row["max_tokens"]) for row in requests] == [
        ("measured", "HTTP 429", 8),
        ("warmup", "HTTP 504", 8),
    ]

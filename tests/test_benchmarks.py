from io import BytesIO

import pytest

from benchmarks.capture_continuous_baseline import stream
from benchmarks.results import summarize_latencies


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

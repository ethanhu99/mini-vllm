import asyncio
import json
from threading import Event, Thread
from time import monotonic
from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient
from starlette.datastructures import State

from api.server import app
from cache.kv_cache import KVCache
from engine import continuous_engine
from engine.config import EngineConfig
from engine.continuous_engine import (
    ContinuousInferenceEngine,
    GenerationQueueFull,
    SlowStreamConsumer,
)
from engine.inference_engine import InferenceEngine
from engine.model_runner import GenerationResult, GenerationUsage
from engine.request import InferenceRequest, RequestStatus
from engine.sampling import Sampler


class FakeRunner:
    eos_token_ids = frozenset({0})

    def __init__(self):
        self.tokenizer = self
        self.prefills = []
        self.before_prefill = lambda name: None
        self.before_decode = lambda names: None

    def __call__(self, prompt):
        return SimpleNamespace(input_ids=[ord(prompt)])

    def decode(self, ids, *, skip_special_tokens):
        return "".join(f"{chr(token)} " for token in ids if token or not skip_special_tokens)

    def prefill(self, prompt_ids, *, request_id=None):
        name = chr(prompt_ids[0])
        self.prefills.append(name)
        self.before_prefill(name)
        return torch.tensor(name_to_token(name)), SimpleNamespace(name=name)

    def decode_batch(self, requests):
        names = [state.name for state, _ in requests]
        self.before_decode(names)
        return torch.tensor([0 if name == "B" else name_to_token(name) for name in names])

    def sample_next_token(self, logits, history, temperature, **sampling_options):
        return int(logits.item())


def name_to_token(name):
    return ord(name.lower())


def new_request(name, *, max_tokens=5, deadline=None):
    return InferenceRequest(request_id=name, prompt=name, max_tokens=max_tokens, deadline=deadline)


@pytest.fixture
def worker(monkeypatch):
    fake = FakeRunner()
    monkeypatch.setattr(continuous_engine, "ModelRunner", lambda config: fake)
    engine = ContinuousInferenceEngine(
        EngineConfig(device="cpu", max_num_seqs=2, max_pending_requests=2, stream_buffer_tokens=1)
    )
    yield engine, fake
    engine.close()


class AsgiPost:
    def __init__(self, path, prompt, **options):
        self.incoming = asyncio.Queue()
        self.incoming.put_nowait(
            {
                "type": "http.request",
                "body": json.dumps({"prompt": prompt, **options}).encode(),
            }
        )
        self.messages = []
        self.token = asyncio.Event()
        self.task = asyncio.create_task(
            app(
                {
                    "type": "http",
                    "asgi": {"version": "3.0", "spec_version": "2.4"},
                    "http_version": "1.1",
                    "scheme": "http",
                    "method": "POST",
                    "path": path,
                    "query_string": b"",
                    "headers": [(b"content-type", b"application/json")],
                },
                self.incoming.get,
                self.send,
            )
        )

    async def send(self, message):
        self.messages.append(message)
        if message.get("body", b"").startswith(b"event: token\n"):
            self.token.set()

    @property
    def body(self):
        return b"".join(message.get("body", b"") for message in self.messages)


@pytest.mark.parametrize("path", ["/generate", "/generate/stream"])
def test_unset_backend_starts_paged_worker_on_first_seeded_request(path, monkeypatch):
    monkeypatch.delenv("MINI_VLLM_BACKEND", raising=False)
    monkeypatch.setattr(app, "state", State({"engine": None}))
    runner = FakeRunner()
    pool = runner.kv_cache = KVCache(
        num_layers=1,
        num_kv_heads=1,
        head_dim=1,
        num_blocks=1,
        dtype=torch.float32,
        device="cpu",
    )
    monkeypatch.setattr(continuous_engine, "ModelRunner", lambda config: runner)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        idle = client.get("/metrics").json()
        assert idle["model_loaded"] == idle["queue_depth"] == idle["active_requests"] == 0
        assert app.state.engine is None
        response = client.post(
            path, json={"prompt": "A", "max_tokens": 1, "temperature": 0.7, "seed": 0, "top_k": 1}
        )
        assert response.status_code == 200
        engine = app.state.engine
        assert isinstance(engine, ContinuousInferenceEngine)
        assert engine.config.use_paged_kv_cache and engine.kv_cache is pool
        if path.endswith("/stream"):
            assert 'event: usage\ndata: {"input_tokens": 1, "output_tokens": 1, ' in response.text
            assert response.text.endswith("event: done\ndata: [DONE]\n\n")
        else:
            assert response.json()["text"] == "a "
            assert response.json()["finish_reason"] == "length"
        assert pool.free_blocks == 1
        metrics = client.get("/metrics").json()
        assert metrics["requests"] == 1
        assert metrics["failures"] == metrics["cancellations"] == 0
        assert metrics["kv_cache_total_blocks"] == metrics["kv_cache_free_blocks"] == 1
        assert metrics["kv_cache_reserved_blocks"] == metrics["kv_cache_live_tokens"] == 0
    assert app.state.engine is None
    assert not engine._worker.is_alive()


def test_chat_request_uses_tokenizer_template_only_when_selected(monkeypatch):
    class ChatRunner(FakeRunner):
        chat_template = "fixture"

        def __call__(self, prompt, *, add_special_tokens=True):
            assert (prompt, add_special_tokens) in [("A", True), ("B", False)]
            return super().__call__(prompt)

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            assert messages == [{"role": "user", "content": "A"}]
            assert not tokenize and add_generation_prompt
            return "B"

    runner = ChatRunner()
    monkeypatch.setenv("MINI_VLLM_BACKEND", "continuous")
    monkeypatch.setattr(app, "state", State({"engine": None}))
    monkeypatch.setattr(continuous_engine, "ModelRunner", lambda config: runner)
    with TestClient(app) as client:
        raw = client.post("/generate", json={"prompt": "A", "max_tokens": 1})
        assert raw.json()["text"] == "a "
        chat = client.post("/generate/stream", json={"prompt": "A", "chat": True, "max_tokens": 1})
        assert 'event: token\ndata: {"text": "b "}' in chat.text
        runner.chat_template = None
        unavailable = client.post("/generate", json={"prompt": "A", "chat": True})
        assert unavailable.status_code == 400
        assert "no chat template" in unavailable.json()["detail"]
    assert runner.prefills == ["A", "B"]


def test_late_streaming_request_gets_a_freed_slot_during_json_decode(worker, monkeypatch):
    engine, fake = worker
    monkeypatch.setattr(app, "state", State({"engine": engine}))
    start_a, release_a = Event(), Event()
    joint_decode, release_joint = Event(), Event()
    release_final = Event()

    def before_prefill(name):
        if name == "A":
            start_a.set()
            assert release_a.wait(5)

    def before_decode(names):
        if "B" in names:
            assert names == ["A", "B"]
            joint_decode.set()
            assert release_joint.wait(5)
        elif "C" in fake.prefills:
            assert release_final.wait(5)

    fake.before_prefill = before_prefill
    fake.before_decode = before_decode

    async def scenario():
        submitted = {name: asyncio.Event() for name in "ABC"}
        handles = {}
        submit = engine.submit

        def observe_submit(request, *args, **kwargs):
            handle = submit(request, *args, **kwargs)
            handles[request.prompt] = handle
            submitted[request.prompt].set()
            return handle

        monkeypatch.setattr(engine, "submit", observe_submit)
        calls = []
        try:
            a = AsgiPost("/generate", "A", max_tokens=5)
            calls.append(a)
            assert await asyncio.to_thread(start_a.wait, 5)
            b = AsgiPost(
                "/generate", "B", max_tokens=7, temperature=0.5, top_k=9, top_p=0.9, seed=42
            )
            calls.append(b)
            await asyncio.wait_for(submitted["B"].wait(), 5)
            release_a.set()
            assert await asyncio.to_thread(joint_decode.wait, 5)
            c = AsgiPost("/generate/stream", "C", max_tokens=1, top_k=0, top_p=1.0, seed=0)
            calls.append(c)
            await asyncio.wait_for(submitted["C"].wait(), 5)
            live = engine.metrics_snapshot()
            assert (live["queue_depth"], live["active_requests"]) == (1, 2)
            release_joint.set()

            await asyncio.wait_for(c.token.wait(), 5)
            assert handles["B"].request.finish_reason == "eos"
            assert not handles["A"].result.done()
            assert b'"text": "c "' in c.body
            assert f'"request_id": "{handles["C"].request.request_id}"'.encode() in c.body
        finally:
            release_a.set()
            release_joint.set()
            release_final.set()
            await asyncio.wait_for(asyncio.gather(*(call.task for call in calls)), 5)

        a_result, b_result = json.loads(a.body), json.loads(b.body)
        assert a_result["request_id"] == handles["A"].request.request_id
        assert a_result["text"] == "a a a a a "
        assert b_result["request_id"] == handles["B"].request.request_id
        assert b_result["text"] == "b "
        assert b_result["output_tokens"] == 2
        assert b_result["finish_reason"] == "eos"
        assert a_result["finish_reason"] == "length"
        assert b"event: done" in c.body
        assert (
            b'event: usage\ndata: {"input_tokens": 1, "output_tokens": 1, "finish_reason": "length"}'
            in c.body
        )
        assert [
            handles["B"].request.top_k,
            handles["B"].request.top_p,
            handles["B"].request.seed,
        ] == [
            9,
            0.9,
            42,
        ]
        assert [
            handles["C"].request.top_k,
            handles["C"].request.top_p,
            handles["C"].request.seed,
        ] == [
            0,
            1.0,
            0,
        ]
        assert all(handle.request.decode_state is None for handle in handles.values())
        assert engine.metrics_snapshot()["active_requests"] == 0

    asyncio.run(scenario())


def test_seeded_requests_sample_independently_of_batch_position(worker, monkeypatch):
    engine, fake = worker
    sampler = Sampler()
    batches = []
    fake.before_decode = batches.append

    def sample(logits, history, temperature, **options):
        return (
            97 + sampler.sample(torch.tensor([1.0, 0.9, 0.8, 0.7]), temperature, **options).item()
        )

    monkeypatch.setattr(fake, "sample_next_token", sample)

    def submit(name, *, max_tokens, top_k, top_p, seed):
        request = InferenceRequest(
            request_id=name,
            prompt=name,
            max_tokens=max_tokens,
            temperature=0.9,
            top_k=top_k,
            top_p=top_p,
            seed=seed,
        )
        return engine.submit(request, Event())

    alone = submit("A", max_tokens=8, top_k=3, top_p=0.9, seed=0)
    alone.result.result(timeout=5)
    with engine._condition:
        peer = submit("C", max_tokens=10, top_k=2, top_p=1.0, seed=7)
        mixed = submit("A", max_tokens=8, top_k=3, top_p=0.9, seed=0)

    mixed.result.result(timeout=5)
    peer.result.result(timeout=5)
    assert ["C", "A"] in batches
    assert mixed.request.output_token_ids == alone.request.output_token_ids
    assert set(mixed.request.output_token_ids) <= {97, 98, 99}
    assert set(peer.request.output_token_ids) <= {97, 98}


def test_eos_on_first_token_reports_usage_without_a_text_event(worker, monkeypatch):
    engine, fake = worker
    monkeypatch.setattr(app, "state", State({"engine": engine}))
    fake.eos_token_ids = frozenset({ord("e"), 0})

    async def scenario():
        for path in ("/generate", "/generate/stream"):
            post = AsgiPost(path, "E", max_tokens=1)
            await asyncio.wait_for(post.task, 5)
            assert post.messages[0]["status"] == 200
            if path.endswith("/stream"):
                assert b"event: token" not in post.body
                assert post.body.endswith(
                    b'event: usage\ndata: {"input_tokens": 1, "output_tokens": 1, '
                    b'"finish_reason": "eos"}\n\nevent: done\ndata: [DONE]\n\n'
                )
            else:
                result = json.loads(post.body)
                assert (result["text"], result["output_tokens"], result["finish_reason"]) == (
                    "",
                    1,
                    "eos",
                )

    asyncio.run(scenario())


def test_eos_does_not_overflow_a_full_text_buffer(worker):
    engine, fake = worker

    async def scenario():
        handle = engine.submit(new_request("B", max_tokens=2), Event(), stream=True)
        result = await asyncio.wait_for(asyncio.wrap_future(handle.result), 5)
        assert result.generated_tokens == 2
        assert result.finish_reason == "eos"
        assert [text async for text in handle.text_fragments(fake.tokenizer)] == ["b "]

    asyncio.run(scenario())


def test_queue_limit_cancellation_and_timeout_release_requests(worker):
    engine, fake = worker
    entered, release = Event(), Event()

    def before_decode(names):
        entered.set()
        assert release.wait(5)

    fake.before_decode = before_decode
    active_cancel, queued_cancel = Event(), Event()
    active = engine.submit(new_request("A"), active_cancel)
    try:
        assert entered.wait(5)
        queued = engine.submit(new_request("C"), queued_cancel)
        expired = engine.submit(new_request("D", deadline=monotonic() - 1), Event())
        with pytest.raises(GenerationQueueFull):
            engine.submit(new_request("E"), Event())
        active_cancel.set()
        queued_cancel.set()
    finally:
        release.set()

    for handle in (active, queued):
        with pytest.raises(RuntimeError, match="cancelled"):
            handle.result.result(timeout=5)
        assert handle.request.finish_reason == "cancelled"
        assert handle.request.decode_state is None
    with pytest.raises(TimeoutError):
        expired.result.result(timeout=5)
    assert fake.prefills == ["A"]
    assert (
        engine.submit(new_request("E", max_tokens=1), Event()).result.result(timeout=5).text == "e "
    )


def test_worker_releases_cache_and_recovers_after_decode_failure(worker):
    engine, fake = worker

    def fail_decode(names):
        raise RuntimeError("simulated forward error")

    fake.before_decode = fail_decode
    failed = engine.submit(new_request("A"), Event())
    with pytest.raises(RuntimeError, match="decode failed"):
        failed.result.result(timeout=5)
    assert failed.request.decode_state is None
    assert failed.request.finish_reason == "error"
    fake.before_decode = lambda names: None
    recovered = engine.submit(new_request("E", max_tokens=2), Event())
    assert recovered.result.result(timeout=5).text == "e e "


def test_paged_admission_stalls_and_releases_reservations(monkeypatch):
    fake = FakeRunner()
    pool = fake.kv_cache = KVCache(
        num_layers=2,
        num_kv_heads=1,
        head_dim=1,
        num_blocks=2,
        block_size=4,
        dtype=torch.float32,
        device="cpu",
    )
    monkeypatch.setattr(continuous_engine, "ModelRunner", lambda config: fake)
    engine = ContinuousInferenceEngine(
        EngineConfig(
            device="cpu",
            max_num_seqs=2,
            max_model_len=16,
            use_paged_kv_cache=True,
        )
    )
    prefilling, finish_prefill, decoding, finish_decode = (Event() for _ in range(4))
    cancel = Event()

    def before_prefill(name):
        keys = torch.ones((1, 1, 1))
        pool.append_layer(name, 0, keys, keys)
        if name == "F":
            raise RuntimeError("partial prefill")
        pool.append_layer(name, 1, keys, keys)
        pool.commit(name)
        if name == "A":
            prefilling.set()
            assert finish_prefill.wait(5)

    def before_decode(names):
        if "A" in names:
            decoding.set()
            assert finish_decode.wait(5)
        if "D" in names:
            raise RuntimeError("decode failed")

    fake.before_prefill = before_prefill
    fake.before_decode = before_decode
    try:
        active = engine.submit(new_request("A", max_tokens=7), cancel)
        assert prefilling.wait(5)
        queued = engine.submit(new_request("B", max_tokens=2), Event())
        finish_prefill.set()
        assert decoding.wait(5)
        assert queued.request.status is RequestStatus.WAITING
        assert engine.cache_capacity_stalls == 1
        assert pool.free_blocks == 0
        cancel.set()
        finish_decode.set()
        with pytest.raises(RuntimeError, match="cancelled"):
            active.result.result(timeout=5)
        assert queued.result.result(timeout=5).text == "b "
        assert pool.free_blocks == 2

        oversized = engine.submit(new_request("X", max_tokens=8), Event())
        with pytest.raises(ValueError, match="exceeds KV pool capacity"):
            oversized.result.result(timeout=5)
        assert "X" not in fake.prefills

        for _ in range(3):
            failed = engine.submit(new_request("F", max_tokens=7), Event())
            with pytest.raises(RuntimeError, match="prefill failed"):
                failed.result.result(timeout=5)
            failed = engine.submit(new_request("D", max_tokens=7), Event())
            with pytest.raises(RuntimeError, match="decode failed"):
                failed.result.result(timeout=5)
            recovered = engine.submit(new_request("E", max_tokens=1), Event())
            assert recovered.result.result(timeout=5).text == "e "
            assert pool.free_blocks == 2
            assert pool.live_tokens == pool.reserved_blocks == 0
    finally:
        finish_prefill.set()
        finish_decode.set()
        engine.close()


def test_slow_stream_fails_without_stalling_other_requests(worker):
    engine, _ = worker

    async def scenario():
        stalled = engine.submit(new_request("A"), Event(), stream=True)
        peer = engine.submit(new_request("E", max_tokens=2), Event())
        with pytest.raises(SlowStreamConsumer):
            await asyncio.wait_for(asyncio.wrap_future(stalled.result), 5)
        result = await asyncio.wait_for(asyncio.wrap_future(peer.result), 5)
        assert result.text == "e e "
        assert stalled.request.decode_state is None

    asyncio.run(scenario())


def test_shutdown_settles_pending_and_active_requests(worker):
    engine, fake = worker
    entered, release = Event(), Event()

    def before_decode(names):
        entered.set()
        assert release.wait(5)

    fake.before_decode = before_decode
    active = engine.submit(new_request("A"), Event())
    closer = Thread(target=engine.close)
    try:
        assert entered.wait(5)
        pending = engine.submit(new_request("E"), Event())
        closer.start()
        assert engine._closing.wait(5)
    finally:
        release.set()
        if closer.ident is not None:
            closer.join(5)
    assert not closer.is_alive()
    for handle in (active, pending):
        with pytest.raises(RuntimeError, match="worker closed"):
            handle.result.result(timeout=5)
        assert handle.request.finish_reason == "shutdown"
        assert handle.request.decode_state is None


@pytest.mark.parametrize("path", ["/generate", "/generate/stream"])
def test_http_disconnect_releases_active_request(worker, monkeypatch, path):
    engine, fake = worker
    monkeypatch.setattr(app, "state", State({"engine": engine}))
    entered, release = Event(), Event()

    def before_decode(names):
        entered.set()
        assert release.wait(5)

    fake.before_decode = before_decode
    submit = engine.submit
    handles = []

    def capture(*args, **kwargs):
        handle = submit(*args, **kwargs)
        handles.append(handle)
        return handle

    monkeypatch.setattr(engine, "submit", capture)

    async def scenario():
        post = AsgiPost(path, "A")
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            post.incoming.put_nowait({"type": "http.disconnect"})
            if path == "/generate":
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(post.task, 5)
            else:
                await asyncio.wait_for(post.task, 5)
            assert handles[0].cancellation.is_set()
        finally:
            release.set()
        with pytest.raises(RuntimeError, match="cancelled"):
            await asyncio.wait_for(asyncio.wrap_future(handles[0].result), 5)
        assert handles[0].request.decode_state is None
        metrics = app.state.metrics.snapshot()
        assert metrics["requests"] == metrics["failures"] == metrics["cancellations"] == 1
        assert engine.metrics_snapshot()["active_requests"] == 0

    asyncio.run(scenario())


@pytest.mark.parametrize("path", ["/generate", "/generate/stream"])
def test_microbatch_disconnect_signals_generation(monkeypatch, path):
    entered, stopped = Event(), Event()

    class Runner:
        def generate(self, prompt, *, cancellation_event, **kwargs):
            entered.set()
            assert cancellation_event.wait(5)
            stopped.set()
            return GenerationResult("", 0, 0, 0.0, "cancelled")

        def stream(self, prompt, *, cancellation_event, **kwargs):
            yield "partial "
            self.generate(prompt, cancellation_event=cancellation_event)
            return GenerationUsage(1, 1, "cancelled")

    monkeypatch.setattr("engine.inference_engine.ModelRunner", lambda config: Runner())
    engine = InferenceEngine(EngineConfig(device="cpu"))
    monkeypatch.setattr(app, "state", State({"engine": engine}))

    async def scenario():
        post = AsgiPost(path, "A")
        assert await asyncio.to_thread(entered.wait, 5)
        post.incoming.put_nowait({"type": "http.disconnect"})
        if path == "/generate":
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(post.task, 5)
        else:
            await asyncio.wait_for(post.task, 5)
        assert await asyncio.to_thread(stopped.wait, 1)
        assert not post.body.endswith(b"data: [DONE]\n\n")

    try:
        asyncio.run(scenario())
    finally:
        engine.close()


def test_decode_failure_is_reported_after_sse_headers(worker, monkeypatch):
    engine, fake = worker
    monkeypatch.setattr(app, "state", State({"engine": engine}))

    def fail_decode(names):
        raise RuntimeError("simulated forward error")

    fake.before_decode = fail_decode

    async def scenario():
        post = AsgiPost("/generate/stream", "A")
        await asyncio.wait_for(post.task, 5)
        assert post.messages[0]["status"] == 200
        assert b"event: request" in post.body
        assert b'event: error\ndata: {"detail": "inference failed"}' in post.body
        assert b"event: done" not in post.body

    asyncio.run(scenario())

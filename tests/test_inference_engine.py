from concurrent.futures import ThreadPoolExecutor
from copy import copy
from threading import Barrier, Event
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from fastapi.testclient import TestClient
from starlette.datastructures import State
from transformers import Qwen2Config, Qwen2ForCausalLM

import engine.model_runner as model_runner_module
from api.server import app
from engine import continuous_engine
from engine.config import EngineConfig
from engine.inference_engine import InferenceEngine
from engine.request import InferenceRequest


class FakeBatch(dict):
    def to(self, device):
        return FakeBatch({key: value.to(device) for key, value in self.items()})


class FakeTokenizer:
    eos_token_id = 0
    pad_token_id = 0
    padding_side = "right"

    def __call__(self, prompt, return_tensors, padding=False):
        prompts = prompt if padding else [prompt]
        assert all(text == "test prompt" for text in prompts)
        assert return_tensors == "pt"
        return FakeBatch(
            input_ids=torch.tensor([[1, 2, 3]] * len(prompts)),
            attention_mask=torch.tensor([[1, 1, 1]] * len(prompts)),
        )

    def decode(self, token_ids, skip_special_tokens):
        assert all(token not in (0, 5) for token in token_ids)
        assert skip_special_tokens is True
        return "synthetic completion" if len(token_ids) else ""


class FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.generation_args = None
        self.generation_config = SimpleNamespace(eos_token_id=[0, 5], repetition_penalty=1.1)

    def generate(self, input_ids, **kwargs):
        self.generation_args = kwargs
        new_tokens = torch.tensor([[4, 5]], device=input_ids.device)
        if streamer := kwargs.get("streamer"):
            streamer.put(input_ids.cpu())
            for token in new_tokens[0].cpu():
                streamer.put(token.unsqueeze(0))
            streamer.end()
        return torch.cat((input_ids, new_tokens), dim=-1)

    def forward(
        self,
        input_ids,
        attention_mask,
        use_cache,
        return_dict,
        past_key_values=None,
        position_ids=None,
    ):
        assert use_cache and return_dict
        if past_key_values is None:
            history = input_ids
        else:
            cached_ids = past_key_values[0][0]
            assert position_ids.tolist() == [[cached_ids.shape[1]]]
            history = torch.cat((cached_ids, input_ids), dim=-1)
        assert attention_mask.tolist() == [[1] * history.shape[1]]

        last_token = input_ids[0, -1].item()
        logits = torch.zeros((1, input_ids.shape[1], 8))
        logits[0, -1, last_token] = 10
        logits[0, -1, last_token + 1] = 9.5
        return SimpleNamespace(logits=logits, past_key_values=((history,),))


@pytest.fixture
def fake_backend(monkeypatch):
    tokenizer = FakeTokenizer()
    model = FakeModel()
    loaded = {}

    def load_tokenizer(model_name):
        loaded["model_name"] = model_name
        return tokenizer

    def load_model(model_name, *, torch_dtype):
        loaded["dtype"] = torch_dtype
        return model

    monkeypatch.setattr(
        model_runner_module.AutoTokenizer,
        "from_pretrained",
        staticmethod(load_tokenizer),
    )
    monkeypatch.setattr(
        model_runner_module.AutoModelForCausalLM,
        "from_pretrained",
        staticmethod(load_model),
    )
    return model, loaded


def build_engine():
    return InferenceEngine(EngineConfig(model_name="tiny-local-test", device="cpu"))


def test_fixed_batch_counts_alternate_eos_but_ignores_padding(fake_backend, monkeypatch):
    model, _ = fake_backend
    runner = build_engine().model_runner

    def generate(input_ids, **kwargs):
        generated = torch.tensor([[4, 5, 0, 0], [4, 6, 7, 8]])
        return torch.cat((input_ids, generated), dim=-1)

    monkeypatch.setattr(model, "generate", generate)
    results = runner.generate_batch(["test prompt"] * 2, max_new_tokens=4, temperature=0.0)
    assert [(result.generated_tokens, result.finish_reason) for result in results] == [
        (2, "eos"),
        (4, "length"),
    ]
    assert all(result.text == "synthetic completion" for result in results)


@pytest.mark.parametrize("cancel_both", [False, True])
def test_fixed_batch_cancellation_stops_rows_and_excludes_padding(
    fake_backend, monkeypatch, cancel_both
):
    model, _ = fake_backend
    runner = build_engine().model_runner
    events = (Event(), Event())

    def generate(input_ids, **kwargs):
        criterion = kwargs["stopping_criteria"][0]
        assert criterion(input_ids, None) is False
        ids = torch.cat((input_ids, torch.tensor([[4], [4]])), dim=-1)
        events[0].set()
        if cancel_both:
            events[1].set()
        stopped = criterion(ids, None)
        assert stopped.tolist() == [True, cancel_both]
        if stopped.all():
            return ids
        ids = torch.cat((ids, torch.tensor([[0], [5]])), dim=-1)
        assert criterion(ids, None) is stopped
        return ids

    monkeypatch.setattr(model, "generate", generate)
    results = runner.generate_batch(
        ["test prompt"] * 2, max_new_tokens=4, temperature=0.0, cancellation_events=events
    )
    assert [(item.generated_tokens, item.finish_reason) for item in results] == [
        (1, "cancelled"),
        (1, "cancelled") if cancel_both else (2, "eos"),
    ]


@pytest.mark.parametrize("cancel_both", [False, True])
def test_transformers_stops_cancelled_fixed_batch_peers(tiny_qwen, cancel_both):
    runner = model_runner_module.ModelRunner(EngineConfig(device="cpu"))
    tiny_qwen.generation_config.eos_token_id = 0
    cancelled, peer = Event(), Event()
    calls = []

    def hold_eos(_model, _args, output):
        calls.append(None)
        output.logits.fill_(-10)
        output.logits[..., 4] = 10
        if len(calls) == 1:
            cancelled.set()
            if cancel_both:
                peer.set()

    hook = tiny_qwen.register_forward_hook(hold_eos)
    try:
        results = runner.generate_batch(
            ["test prompt"] * 2,
            max_new_tokens=4,
            temperature=0.0,
            cancellation_events=(cancelled, peer),
        )
    finally:
        hook.remove()
    assert len(calls) == (1 if cancel_both else 4)
    assert [(item.generated_tokens, item.finish_reason) for item in results] == [
        (1, "cancelled"),
        (1, "cancelled") if cancel_both else (4, "length"),
    ]
    cancelled.set()
    with patch.object(tiny_qwen, "generate", wraps=tiny_qwen.generate) as generate:
        results = runner.generate_batch(
            ["test prompt"] * 2,
            max_new_tokens=4,
            temperature=0.0,
            cancellation_events=(cancelled, cancelled),
        )
        generate.assert_not_called()
    assert all(item.finish_reason == "cancelled" and item.generated_tokens == 0 for item in results)


def test_all_http_timeouts_stop_fixed_batch_and_unblock_next_request(fake_backend, monkeypatch):
    model, _ = fake_backend
    engine = InferenceEngine(EngineConfig(device="cpu", max_num_seqs=2, batch_wait_seconds=0.2))
    monkeypatch.setattr(app, "state", State({"engine": engine}))
    generate = model.generate
    stopped = Event()
    barrier = Barrier(2, timeout=5)

    def block_batch(input_ids, **kwargs):
        if input_ids.size(0) == 1:
            return generate(input_ids, **kwargs)
        criterion = kwargs["stopping_criteria"][0]
        assert all(event.wait(5) for event in criterion.events)
        ids = torch.cat((input_ids, input_ids.new_full((2, 1), 4)), dim=-1)
        assert criterion(ids, None).tolist() == [True, True]
        stopped.set()
        return ids

    def request(client):
        barrier.wait()
        return client.post(
            "/generate", json={"prompt": "test prompt", "max_tokens": 2, "timeout_seconds": 0.5}
        )

    monkeypatch.setattr(model, "generate", block_batch)
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=2) as clients:
        pending = [clients.submit(request, client) for _ in range(2)]
        assert [job.result(timeout=5).status_code for job in pending] == [504, 504]
        assert stopped.wait(5)
        response = client.post("/generate", json={"prompt": "test prompt", "max_tokens": 2})
        assert response.status_code == 200
        assert response.json()["finish_reason"] == "eos"


def test_microbatch_uses_stable_temperature_on_both_routes(tiny_qwen, monkeypatch):
    # Match the fake tokenizer's EOS IDs so random tiny-model weights can select either ID.
    tiny_qwen.generation_config.eos_token_id = [0, 5]
    engine = build_engine()
    monkeypatch.setattr(app, "state", State({"engine": engine}))
    with TestClient(app) as client:
        payload = {"prompt": "test prompt", "max_tokens": 2, "temperature": 1e-50}
        reply = client.post("/generate", json=payload)
        assert reply.status_code == 200
        stream = client.post("/generate/stream", json=payload)
        assert stream.status_code == 200
        assert "event: done\ndata: [DONE]" in stream.text


def test_microbatch_json_and_sse_report_same_eos_usage(fake_backend, monkeypatch):
    monkeypatch.setattr(app, "state", State({"engine": build_engine()}))
    client = TestClient(app)
    payload = {"prompt": "test prompt", "max_tokens": 2}
    json_result = client.post("/generate", json=payload).json()
    assert (json_result["output_tokens"], json_result["finish_reason"]) == (2, "eos")
    sse = client.post("/generate/stream", json=payload)
    assert sse.status_code == 200
    assert 'event: token\ndata: {"text": "synthetic completion"}' in sse.text
    assert sse.text.endswith(
        'event: usage\ndata: {"input_tokens": 3, "output_tokens": 2, "finish_reason": "eos"}\n\n'
        "event: done\ndata: [DONE]\n\n"
    )


def test_microbatch_sse_timeout_leaves_model_available(fake_backend, monkeypatch):
    model, _ = fake_backend
    engine = build_engine()
    monkeypatch.setattr(app, "state", State({"engine": engine}))
    generate = model.generate
    started, stopped = Event(), Event()

    def block_stream(input_ids, **kwargs):
        if kwargs.get("streamer") is not None:
            started.set()
            assert kwargs["stopping_criteria"][0].cancellation_event.wait(5)
            stopped.set()
        return generate(input_ids, **kwargs)

    monkeypatch.setattr(model, "generate", block_stream)
    with TestClient(app) as client:
        payload = {"prompt": "test prompt", "max_tokens": 2, "timeout_seconds": 0.25}
        response = client.post("/generate/stream", json=payload)
        assert started.is_set() and stopped.is_set()
        assert 'event: error\ndata: {"detail":"generation timed out"}' in response.text
        assert "event: usage" not in response.text
        assert client.post("/generate", json=payload).status_code == 200
        metrics = client.get("/metrics").json()
        assert (metrics["requests"], metrics["failures"], metrics["cancellations"]) == (2, 1, 0)
        assert metrics["queue_depth"] == metrics["active_requests"] == 0
    assert app.state.engine is None
    assert not engine._batch_thread.is_alive()


def test_microbatch_sse_tokenizer_error_wakes_the_consumer(fake_backend, monkeypatch):
    engine = build_engine()
    monkeypatch.setattr(app, "state", State({"engine": engine}))

    def fail_decode(*args, **kwargs):
        raise ValueError("simulated decode failure")

    monkeypatch.setattr(engine.model_runner.tokenizer, "decode", fail_decode)
    with TestClient(app) as client:
        response = client.post(
            "/generate/stream",
            json={"prompt": "test prompt", "max_tokens": 2, "timeout_seconds": 1},
        )
    assert 'event: error\ndata: {"detail":"inference failed"}' in response.text
    assert "event: done" not in response.text


def test_microbatch_sse_times_out_while_waiting_for_model(fake_backend, monkeypatch):
    model, _ = fake_backend
    engine = build_engine()
    monkeypatch.setattr(app, "state", State({"engine": engine}))
    generate = model.generate
    entered, release = Event(), Event()

    def block_generate(input_ids, **kwargs):
        assert kwargs.get("streamer") is None
        entered.set()
        assert release.wait(5)
        return generate(input_ids, **kwargs)

    monkeypatch.setattr(model, "generate", block_generate)
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=1) as threads:
        running = threads.submit(engine.generate, "test prompt")
        try:
            assert entered.wait(5)
            response = client.post(
                "/generate/stream",
                json={"prompt": "test prompt", "timeout_seconds": 0.1},
            )
            assert 'event: error\ndata: {"detail":"generation timed out"}' in response.text
            assert not running.done()
        finally:
            release.set()
        assert running.result(timeout=5).text == "synthetic completion"


def test_microbatch_close_settles_queued_requests(fake_backend, monkeypatch):
    model, _ = fake_backend
    engine = build_engine()
    generate = model.generate
    entered, release = Event(), Event()

    def block_generate(input_ids, **kwargs):
        entered.set()
        assert release.wait(5)
        return generate(input_ids, **kwargs)

    monkeypatch.setattr(model, "generate", block_generate)
    with ThreadPoolExecutor(max_workers=3) as threads:
        try:
            running = threads.submit(engine.generate, "test prompt")
            assert entered.wait(5)
            queued = threads.submit(engine.generate, "test prompt")
            with engine._queue_condition:
                assert engine._queue_condition.wait_for(lambda: engine._pending, timeout=5)
            closed = threads.submit(engine.close)
            with pytest.raises(RuntimeError, match="microbatch worker closed"):
                queued.result(timeout=5)
            assert not closed.done()
        finally:
            release.set()
        assert running.result(timeout=5).text == "synthetic completion"
        closed.result(timeout=5)
    assert not engine._batch_thread.is_alive()
    with pytest.raises(RuntimeError, match="microbatch worker closed"):
        engine.generate("test prompt")


def test_engine_loads_backend_and_generates_completion(fake_backend):
    model, loaded = fake_backend
    engine = build_engine()

    result = engine.generate("test prompt", max_new_tokens=8)

    assert loaded["model_name"] == "tiny-local-test"
    assert loaded["dtype"] == torch.float32
    assert engine.model_load_time_seconds >= 0
    assert result.text == "synthetic completion"
    assert result.prompt_tokens == 3
    assert result.generated_tokens == 2
    assert result.generation_time_seconds >= 0
    assert result.tokens_per_second >= 0
    assert model.generation_args["do_sample"] is False
    assert model.generation_args["max_new_tokens"] == 8


def test_engine_passes_sampling_parameters(fake_backend):
    model, _ = fake_backend
    engine = build_engine()

    engine.generate("test prompt", max_new_tokens=5, temperature=0.7)

    assert model.generation_args["do_sample"] is True
    assert model.generation_args["temperature"] == 0.7


def test_greedy_reference_rejects_invalid_logits(fake_backend, monkeypatch):
    runner = build_engine().model_runner
    monkeypatch.setattr(
        runner, "prefill", lambda *args, **kwargs: (torch.tensor([0.0, torch.nan]), None)
    )
    with pytest.raises(RuntimeError, match="finite maximum"):
        runner.generate_greedy_token_ids([0], max_new_tokens=1)


def test_engine_rejects_empty_prompt(fake_backend):
    engine = build_engine()

    with pytest.raises(ValueError, match="prompt"):
        engine.generate("   ")


def test_decode_step_keeps_each_request_cache_independent(fake_backend):
    runner = build_engine().model_runner
    first_logits, first = runner.prefill([1, 2, 3])
    second_logits, second = runner.prefill([1, 2])

    assert first_logits.shape == second_logits.shape == (8,)
    assert first_logits.argmax().item() == 3
    assert second_logits.argmax().item() == 2
    assert runner.decode_step(first, 4).argmax().item() == 4
    assert first.num_cached_tokens == 4
    assert first.cache[0][0].tolist() == [[1, 2, 3, 4]]
    assert second.num_cached_tokens == 2
    assert second.cache[0][0].tolist() == [[1, 2]]
    assert runner.decode_step(second, 3).argmax().item() == 3
    assert second.cache[0][0].tolist() == [[1, 2, 3]]


def test_generate_greedy_applies_repetition_penalty_and_configured_eos(fake_backend):
    runner = build_engine().model_runner

    assert runner.generate_greedy_token_ids([1, 2, 3], max_new_tokens=1) == [4]
    assert runner.generate_greedy_token_ids([1, 2, 3], max_new_tokens=4) == [4, 5]


def test_step_runner_checks_context_limit(fake_backend):
    runner = build_engine().model_runner
    runner.config.max_model_len = 2

    for prompt in ([], [1, 2, 3]):
        with pytest.raises(ValueError, match="prompt token count"):
            runner.prefill(prompt)
    with pytest.raises(ValueError, match="exceeds max_model_len"):
        runner.generate_greedy_token_ids([1, 2], max_new_tokens=1)

    _, state = runner.prefill([1])
    runner.decode_step(state, 2)
    with pytest.raises(ValueError, match="exceed max_model_len"):
        runner.decode_step(state, 3)


@pytest.fixture
def tiny_qwen(fake_backend, monkeypatch):
    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=32,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
    )
    monkeypatch.setattr(
        model_runner_module.AutoModelForCausalLM,
        "from_pretrained",
        lambda *args, **kwargs: model,
    )
    return model


@pytest.mark.parametrize("paged", [False, True])
def test_batched_decode_matches_independent_requests_when_membership_changes(tiny_qwen, paged):
    model = tiny_qwen
    reference = build_engine().model_runner
    runner = model_runner_module.ModelRunner(
        EngineConfig(
            model_name="tiny-local-test",
            device="cpu",
            use_paged_kv_cache=paged,
            kv_cache_budget_bytes=16 * 1024,
        )
    )
    prompts = [[1, 2], list(range(1, 18)), [8, 9, 10]]
    states, references = [], []
    for row, prompt in enumerate(prompts):
        options = {}
        if runner.kv_cache is not None:
            options["request_id"] = str(row)
            runner.kv_cache.reserve(str(row), len(prompt) + 4)
        expected, reference_state = reference.prefill(prompt)
        logits, state = runner.prefill(prompt, **options)
        torch.testing.assert_close(logits, expected)
        states.append(state)
        references.append(reference_state)

    for requests in [[(1, 11), (0, 12)], [(2, 13), (1, 14)], [(1, 15)]]:
        with patch.object(model, "forward", wraps=model.forward) as forward:
            actual = runner.decode_batch([(states[index], token) for index, token in requests])
            forward.assert_called_once()

        expected = torch.stack(
            [reference.decode_step(references[index], token) for index, token in requests]
        )
        torch.testing.assert_close(actual, expected)
        assert [state.num_cached_tokens for state in states] == [
            state.num_cached_tokens for state in references
        ]

    with pytest.raises(ValueError, match="request twice"):
        runner.decode_batch([(states[0], 16), (states[0], 17)])
    if runner.kv_cache is not None:
        for row, state in enumerate(references):
            for layer, (keys, values) in enumerate(
                reference._dense_cache_layers(state.cache, rows=1, width=state.num_cached_tokens)
            ):
                paged_kv = runner.kv_cache.gather_layer(str(row), layer)
                for actual, expected in zip(paged_kv, (keys, values), strict=True):
                    torch.testing.assert_close(actual, expected[0].transpose(0, 1))
            runner.kv_cache.release(str(row))
        assert runner.kv_cache.live_tokens == runner.kv_cache.reserved_blocks == 0


def test_paged_decode_rejects_released_and_reused_states_before_any_writes(tiny_qwen):
    runner = model_runner_module.ModelRunner(
        EngineConfig(device="cpu", use_paged_kv_cache=True, kv_cache_budget_bytes=16 * 1024)
    )
    pool = runner.kv_cache

    pool.reserve("reused", 8)
    _, stale = runner.prefill([1, 2], request_id="reused")
    pool.release("reused")
    with pytest.raises(ValueError, match="stale KV cache reservation"):
        runner.decode_step(stale, 3)

    pool.reserve("reused", 8)
    _, replacement = runner.prefill([3, 4], request_id="reused")
    pool.reserve("peer", 8)
    _, peer = runner.prefill([5, 6, 7], request_id="peer")
    history = {
        (name, layer): pool.gather_layer(name, layer)
        for name in ("reused", "peer")
        for layer in range(2)
    }
    with patch.object(tiny_qwen, "forward", wraps=tiny_qwen.forward) as forward:
        with pytest.raises(ValueError, match="cached length"):
            runner.prefill([3, 4], request_id="reused")
        with pytest.raises(ValueError, match="stale KV cache reservation"):
            runner.decode_step(stale, 8)
        with pytest.raises(ValueError, match="stale KV cache reservation"):
            runner.decode_batch([(peer, 9), (stale, 8)])
        forward.assert_not_called()
    assert pool.live_tokens == 5
    for (name, layer), expected in history.items():
        for actual, original in zip(pool.gather_layer(name, layer), expected, strict=True):
            torch.testing.assert_close(actual, original)

    old_position = copy(replacement)
    runner.decode_batch([(peer, 9), (replacement, 8)])
    with pytest.raises(ValueError, match="cached length"):
        runner.decode_step(old_position, 10)
    assert pool.live_tokens == 7
    assert (peer.num_cached_tokens, replacement.num_cached_tokens) == (4, 3)


def test_runner_uses_model_filter_defaults_when_omitted(fake_backend):
    model, _ = fake_backend
    model.generation_config.top_k = 1
    model.generation_config.top_p = 0.8
    runner = build_engine().model_runner

    with patch.object(runner._sampler, "sample", wraps=runner._sampler.sample) as sample:
        assert runner.sample_next_token(torch.tensor([0.0, 1.0, 2.0]), [0], 0.7) == 2
        assert sample.call_args.kwargs["top_k"] == 1
        assert sample.call_args.kwargs["top_p"] == 0.8

    with pytest.raises(ValueError, match="top_p"):
        runner.sample_next_token(torch.tensor([0.0, 1.0, 2.0]), [0], 0.0, top_p=0.0)


def test_paged_mixed_sampling_reuses_slot_and_block_after_early_eos(tiny_qwen, monkeypatch):
    tiny_qwen.generation_config.eos_token_id = 0
    # Two 16-token blocks for the tiny two-layer model with two 8-wide KV heads.
    config = EngineConfig(
        device="cpu",
        use_paged_kv_cache=True,
        kv_cache_budget_bytes=8192,
        max_num_seqs=2,
        max_model_len=16,
    )
    runner = model_runner_module.ModelRunner(config)
    pool = runner.kv_cache
    assert pool is not None and pool.free_blocks == 2

    prompts = {"greedy": [1, 2], "early": [2, 3, 4], "late": [3, 4]}

    class Tokenizer:
        def __call__(self, prompt):
            return SimpleNamespace(input_ids=prompts[prompt])

        def decode(self, ids, *, skip_special_tokens):
            return " ".join(map(str, ids))

    monkeypatch.setattr(runner, "tokenizer", Tokenizer())
    sample = runner.sample_next_token

    def sample_fixed_logits(logits, history, temperature, **options):
        # Keep Qwen forwards and KV writes real. Fixed logits make EOS and the allowed
        # token set deterministic while the worker uses the actual request-local sampler.
        scores = torch.full_like(logits, -torch.inf)
        if history[0] == 1:
            scores[8:10] = torch.tensor([2.0, 1.0])
        elif history[0] == 2 and len(history) > 3:
            scores[0] = 1.0
        elif history[0] == 2:
            scores[10:13] = torch.tensor([2.0, 1.8, 1.6])
        else:
            scores[12:14] = torch.tensor([2.0, 1.0])
        return sample(scores, history, temperature, **options)

    monkeypatch.setattr(runner, "sample_next_token", sample_fixed_logits)
    decode = runner.decode_batch
    first_joint, allow_first, next_joint, allow_next = (Event() for _ in range(4))

    def observe_decode(batch):
        request_ids = tuple(state.request_id for state, _ in batch)
        if request_ids == ("greedy", "early"):
            first_joint.set()
            assert allow_first.wait(5)
        if request_ids == ("greedy", "late"):
            next_joint.set()
            assert allow_next.wait(5)
        return decode(batch)

    monkeypatch.setattr(runner, "decode_batch", observe_decode)
    monkeypatch.setattr(continuous_engine, "ModelRunner", lambda config: runner)
    engine = continuous_engine.ContinuousInferenceEngine(config)

    def submit(name, **options):
        return engine.submit(InferenceRequest(request_id=name, prompt=name, **options), Event())

    try:
        with engine._condition:
            greedy = submit("greedy", max_tokens=7)
            early = submit("early", max_tokens=4, temperature=0.8, top_k=2, top_p=0.9, seed=11)
        assert first_joint.wait(5)
        assert pool.reserved_blocks == 2
        late = submit("late", max_tokens=3, temperature=0.6, top_k=1, top_p=1.0, seed=22)
        assert not late.result.done() and late.request.decode_state is None
        allow_first.set()

        assert next_joint.wait(5)
        ended = early.result.result(timeout=5)
        assert ended.finish_reason == "eos" and ended.generated_tokens == 2
        assert early.request.output_token_ids[0] in (10, 11)
        assert early.request.output_token_ids[1] == 0
        assert ended.text == str(early.request.output_token_ids[0])
        assert early.request.decode_state is None
        assert not greedy.result.done()
        assert late.request.output_token_ids == [12]
        assert pool.free_blocks == 0
        allow_next.set()

        for handle, expected in ((greedy, [8] * 7), (late, [12] * 3)):
            result = handle.result.result(timeout=5)
            assert result.finish_reason == "length" and result.generated_tokens == len(expected)
            assert handle.request.output_token_ids == expected
        assert pool.free_blocks == 2
        assert pool.live_tokens == pool.reserved_blocks == 0
    finally:
        allow_first.set()
        allow_next.set()
        engine.close()

"""Loads a Hugging Face causal LM and runs single-prompt generation."""

from __future__ import annotations

import logging
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass
from inspect import signature
from math import isfinite
from threading import Event, Thread
from time import perf_counter
from uuid import uuid4

import torch
from torch.nn.functional import pad
from torch.profiler import record_function
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LogitsProcessor,
    LogitsProcessorList,
    RepetitionPenaltyLogitsProcessor,
    StoppingCriteria,
    StoppingCriteriaList,
    TextIteratorStreamer,
)
from transformers.cache_utils import Cache, DynamicCache

from cache.kv_cache import KVCache
from engine.config import EngineConfig
from engine.qwen_cache import QwenPagedCache
from engine.request import FinishReason
from engine.sampling import Sampler, scale_logits, validate_model_scores

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """Generated completion and basic measurements for one request."""

    text: str
    prompt_tokens: int
    generated_tokens: int
    generation_time_seconds: float
    finish_reason: FinishReason = "length"

    @property
    def tokens_per_second(self) -> float:
        if self.generation_time_seconds <= 0:
            return 0.0
        return self.generated_tokens / self.generation_time_seconds


@dataclass(frozen=True, slots=True)
class GenerationUsage:
    prompt_tokens: int
    generated_tokens: int
    finish_reason: FinishReason


def _text_token_count(token_ids: list[int], eos_token_ids: frozenset[int]) -> int:
    return next(
        (index for index, token in enumerate(token_ids) if token in eos_token_ids), len(token_ids)
    )


@dataclass(slots=True)
class DecodeState:
    """Transformers cache and next input position for one unpadded request."""

    cache: Cache | tuple[tuple[torch.Tensor, ...], ...]
    num_cached_tokens: int


@dataclass(slots=True)
class PagedDecodeState:
    """Request reservation and next input position in the engine KV pool."""

    request_id: str
    num_cached_tokens: int
    reservation_id: object


# Baseline only: the shared worker will check cancellation between decode steps.
class _CancellationStoppingCriteria(StoppingCriteria):
    def __init__(self, cancellation_event: Event) -> None:
        self.cancellation_event = cancellation_event

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        return self.cancellation_event.is_set()


class _BatchCancellation(StoppingCriteria):
    def __init__(self, events: Sequence[Event | None], prompt_width: int) -> None:
        self.events = events
        self.prompt_width = prompt_width
        self.lengths: list[int | None] = [
            0 if event is not None and event.is_set() else None for event in events
        ]
        self.mask: torch.Tensor | None = None

    def __call__(self, input_ids, scores, **kwargs) -> bool | torch.Tensor:
        changed = False
        for row, event in enumerate(self.events):
            if event is not None and self.lengths[row] is None and event.is_set():
                self.lengths[row] = input_ids.shape[1] - self.prompt_width
                changed = True
        if changed or (self.mask is None and any(length is not None for length in self.lengths)):
            self.mask = torch.tensor(
                [length is not None for length in self.lengths],
                dtype=torch.bool,
                device=input_ids.device,
            )
        return self.mask if self.mask is not None else False


class _StableTemperature(LogitsProcessor):
    def __init__(self, temperature: float) -> None:
        self.temperature = temperature

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        return scale_logits(scores, self.temperature).float()


def _transformers_sampling(temperature: float) -> dict[str, object]:
    if not isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")
    if temperature == 0:
        return {"do_sample": False}
    if temperature < 1e-20:
        # Transformers applies a custom processor before its sampling filters.
        return {
            "do_sample": True,
            "temperature": 1.0,
            "logits_processor": LogitsProcessorList([_StableTemperature(temperature)]),
        }
    return {"do_sample": True, "temperature": temperature}


# Baseline only: streaming will consume the shared worker's per-request token events.
class _CountingTextIteratorStreamer(TextIteratorStreamer):
    def __init__(
        self, tokenizer, token_callback: Callable[[int], None] | None, eos_token_ids: frozenset[int]
    ) -> None:
        super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=True)
        self._first_put = True
        self._token_callback = token_callback
        self._eos_token_ids = eos_token_ids
        self.generated_tokens = 0
        self.saw_eos = False

    def put(self, value: torch.Tensor) -> None:
        if self._first_put:
            self._first_put = False
            super().put(value)
            return
        if self.saw_eos:
            return
        text_count = _text_token_count(value.reshape(-1).tolist(), self._eos_token_ids)
        self.saw_eos = text_count < value.numel()
        token_count = text_count + int(self.saw_eos)
        self.generated_tokens += token_count
        if self._token_callback is not None:
            self._token_callback(token_count)
        if text_count:
            super().put(value[..., :text_count])


class ModelRunner:
    """Run Transformers generation and explicit prefill and decode steps."""

    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        self.device = torch.device(config.device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is unavailable. Install a CUDA-enabled PyTorch build "
                "and verify GPU access from WSL with `nvidia-smi`."
            )

        dtype = self._resolve_dtype(config.dtype)
        load_start = perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            config.model_name,
            torch_dtype=dtype,
        ).to(self.device)
        forward_parameters = signature(self.model.forward).parameters
        # Temporary: support both Transformers cache argument names in the dense cache adapter.
        self._cache_argument = "cache" if "cache" in forward_parameters else "past_key_values"
        self._prefill_options = (
            {"logits_to_keep": 1} if "logits_to_keep" in forward_parameters else {}
        )
        self._sampler = Sampler()
        self.model.eval()
        self.kv_cache = None
        if config.use_paged_kv_cache:
            model_config = self.model.config
            layer_types = getattr(model_config, "layer_types", None) or ()
            if (
                model_config.model_type != "qwen2"
                or getattr(model_config, "use_sliding_window", False)
                or any(layer_type != "full_attention" for layer_type in layer_types)
            ):
                raise ValueError("paged KV cache requires Qwen2 with full attention")
            self.kv_cache = KVCache.from_model_config(
                model_config,
                budget_bytes=config.kv_cache_budget_bytes,
                dtype=dtype,
                device=self.device,
            )
        self._synchronize()
        self.model_load_time_seconds = perf_counter() - load_start

    @torch.inference_mode()
    def prefill(
        self, prompt_token_ids: Sequence[int], *, request_id: str | None = None
    ) -> tuple[torch.Tensor, DecodeState | PagedDecodeState]:
        """Cache the prompt and return its next-token logits and fresh request state."""
        num_tokens = len(prompt_token_ids)
        if not 1 <= num_tokens <= self.config.max_model_len:
            raise ValueError("prompt token count must be between 1 and max_model_len")

        cache_options = {}
        state: DecodeState | PagedDecodeState
        pool = self.kv_cache
        if pool is not None:
            if request_id is None:
                raise ValueError("paged prefill requires a request reservation")
            reservation_id = pool.validate_reservation(request_id, 0)
            state = PagedDecodeState(request_id, num_tokens, reservation_id)
            cache_options[self._cache_argument] = QwenPagedCache(pool, (request_id,), (0,))
        input_ids = torch.tensor([list(prompt_token_ids)], dtype=torch.long, device=self.device)
        output = self.model(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            use_cache=True,
            return_dict=True,
            **self._prefill_options,
            **cache_options,
        )
        if pool is not None:
            assert request_id is not None
            pool.commit(request_id)
        else:
            state = DecodeState(self._read_cache(output), num_tokens)
        # Some models return every prompt logit. Keep only the final row alive.
        return output.logits[0, -1].clone(), state

    @torch.inference_mode()
    def decode_step(self, state: DecodeState | PagedDecodeState, token_id: int) -> torch.Tensor:
        """Append a sampled token to the request's cache and predict the next token."""
        if isinstance(state, PagedDecodeState):
            return self._decode_paged((state,), (token_id,))[0]
        position = state.num_cached_tokens
        if position >= self.config.max_model_len:
            raise ValueError("decode step would exceed max_model_len")

        output = self.model(
            input_ids=torch.tensor([[token_id]], dtype=torch.long, device=self.device),
            attention_mask=torch.ones((1, position + 1), dtype=torch.long, device=self.device),
            position_ids=torch.tensor([[position]], dtype=torch.long, device=self.device),
            use_cache=True,
            return_dict=True,
            **{self._cache_argument: state.cache},
        )
        state.cache = self._read_cache(output)
        state.num_cached_tokens += 1
        return output.logits[0, -1]

    @torch.inference_mode()
    def decode_batch(
        self, requests: Sequence[tuple[DecodeState | PagedDecodeState, int]]
    ) -> torch.Tensor:
        """Advance active requests once and return one logits row per input pair."""
        if not requests:
            raise ValueError("decode batch must contain at least one request")
        if len(requests) == 1:
            state, token_id = requests[0]
            return self.decode_step(state, token_id).unsqueeze(0)

        states, token_ids = zip(*requests, strict=True)
        if len({id(state) for state in states}) != len(states):
            raise ValueError("decode batch cannot include a request twice")
        if self.kv_cache is not None:
            if not all(isinstance(state, PagedDecodeState) for state in states):
                raise ValueError("paged decode requires paged request states")
            return self._decode_paged(states, token_ids)
        if not all(isinstance(state, DecodeState) for state in states):
            raise ValueError("dense decode requires dense request states")
        lengths = [state.num_cached_tokens for state in states]
        width = max(lengths)
        if width >= self.config.max_model_len:
            raise ValueError("decode step would exceed max_model_len")

        # Baseline: assemble padded Transformers caches for a mixed-length forward.
        with record_function("decode_batch.pack_kv"):
            histories = [
                self._dense_cache_layers(state.cache, rows=1, width=length)
                for state, length in zip(states, lengths, strict=True)
            ]
            left_padding = [width - length for length in lengths]
            packed_layers = []
            for layer in zip(*histories, strict=True):
                keys, values = zip(*layer, strict=True)
                packed_keys = self._pack_cache_rows(keys, left_padding)
                packed_values = self._pack_cache_rows(values, left_padding)
                packed_layers.append((packed_keys, packed_values))
            packed_cache = self._make_cache(packed_layers, states[0].cache)

        output = self._decode_forward(token_ids, lengths, packed_cache)

        # Baseline: rebuild each request's Transformers cache after the forward.
        with record_function("decode_batch.unpack_kv"):
            layers = self._dense_cache_layers(
                self._read_cache(output), rows=len(states), width=width + 1
            )
            caches = []
            for row, state in enumerate(states):
                start = left_padding[row]
                # Clone each row so its lifetime is independent of the batch and its padding.
                row_layers = [
                    tuple(tensor[row : row + 1, :, start:, :].clone() for tensor in layer)
                    for layer in layers
                ]
                caches.append(self._make_cache(row_layers, state.cache))

        for state, cache in zip(states, caches, strict=True):
            state.cache = cache
            state.num_cached_tokens += 1
        return output.logits[:, -1]

    def _decode_paged(
        self, states: Sequence[PagedDecodeState], token_ids: Sequence[int]
    ) -> torch.Tensor:
        pool = self.kv_cache
        if pool is None:
            raise ValueError("paged decode requires a KV cache pool")
        request_ids = tuple(state.request_id for state in states)
        if len(set(request_ids)) != len(request_ids):
            raise ValueError("decode batch cannot include a request twice")
        for state in states:
            pool.validate_reservation(
                state.request_id, state.num_cached_tokens, identity=state.reservation_id
            )
        lengths = [state.num_cached_tokens for state in states]
        if max(lengths) >= self.config.max_model_len:
            raise ValueError("decode step would exceed max_model_len")
        output = self._decode_forward(
            token_ids, lengths, QwenPagedCache(pool, request_ids, lengths)
        )
        for state in states:
            pool.commit(state.request_id)
            state.num_cached_tokens += 1
        return output.logits[:, -1]

    def _decode_forward(
        self,
        token_ids: Sequence[int],
        lengths: Sequence[int],
        cache: Cache | tuple[tuple[torch.Tensor, ...], ...],
    ):
        positions = torch.tensor(lengths, dtype=torch.long, device=self.device).unsqueeze(1)
        width = max(lengths)
        # Cached tokens are right-aligned, but rotary positions count only real tokens.
        attention_mask = torch.arange(width + 1, device=self.device) >= width - positions
        return self.model(
            input_ids=torch.tensor(token_ids, dtype=torch.long, device=self.device).unsqueeze(1),
            attention_mask=attention_mask,
            position_ids=positions,
            use_cache=True,
            return_dict=True,
            **{self._cache_argument: cache},
        )

    @staticmethod
    def _pack_cache_rows(rows: Sequence[torch.Tensor], left_padding: Sequence[int]) -> torch.Tensor:
        padded_rows = [
            pad(row, (0, 0, padding, 0)) if padding else row
            for row, padding in zip(rows, left_padding, strict=True)
        ]
        return torch.cat(padded_rows)

    @staticmethod
    def _dense_cache_layers(
        cache: Cache | tuple[tuple[torch.Tensor, ...], ...], *, rows: int, width: int
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        if isinstance(cache, DynamicCache):
            if any(getattr(cache, "is_sliding", ())) or getattr(cache, "offloading", False):
                raise ValueError("batched decode requires a full, on-device KV cache")
        elif not isinstance(cache, tuple):
            raise TypeError("batched decode requires a dynamic or legacy KV cache")

        layers = []
        for keys, values, *_ in cache:
            if keys is None or values is None:
                raise ValueError("batched decode requires populated keys and values")
            if any(
                t.ndim != 4 or t.shape[0] != rows or t.shape[-2] != width for t in (keys, values)
            ):
                raise ValueError("KV cache shape does not match the decode batch")
            layers.append((keys, values))
        if not layers:
            raise ValueError("batched decode requires a populated KV cache")
        return layers

    @staticmethod
    def _make_cache(
        layers: Sequence[tuple[torch.Tensor, ...]],
        template: Cache | tuple[tuple[torch.Tensor, ...], ...],
    ) -> Cache | tuple[tuple[torch.Tensor, ...], ...]:
        if isinstance(template, tuple):
            return tuple(layers)
        cache = DynamicCache()
        for index, (keys, values) in enumerate(layers):
            cache.update(keys, values, index)
        return cache

    @property
    def eos_token_ids(self) -> frozenset[int]:
        ids = self.model.generation_config.eos_token_id
        return frozenset([ids] if isinstance(ids, int) else ids or ())

    @torch.inference_mode()
    def sample_next_token(
        self,
        logits: torch.Tensor,
        history_ids: list[int],
        temperature: float,
        *,
        top_k: int | None = None,
        top_p: float | None = None,
        generator: torch.Generator | None = None,
    ) -> int:
        """Apply repetition penalty and sample with request overrides or model defaults."""
        config = self.model.generation_config
        scores = logits.float().unsqueeze(0)
        penalty = config.repetition_penalty
        if penalty not in (None, 1.0):
            history = torch.tensor([history_ids], dtype=torch.long, device=self.device)
            scores = RepetitionPenaltyLogitsProcessor(penalty)(history, scores)

        if temperature > 0:
            top_k = config.top_k if top_k is None else top_k
            top_p = config.top_p if top_p is None else top_p
        return int(
            self._sampler.sample(
                scores,
                temperature,
                top_k=top_k,
                top_p=top_p,
                generator=generator,
            ).item()
        )

    # Parity reference: run the step primitives outside the serving worker.
    @torch.inference_mode()
    def generate_greedy_token_ids(
        self, prompt_token_ids: Sequence[int], *, max_new_tokens: int
    ) -> list[int]:
        """Drive single-request Qwen decoding with the configured repetition and EOS rules."""
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least 1")
        if len(prompt_token_ids) + max_new_tokens > self.config.max_model_len:
            raise ValueError("prompt plus max_tokens exceeds max_model_len")

        request_id = None
        if self.kv_cache is not None:
            request_id = uuid4().hex
            self.kv_cache.reserve(request_id, len(prompt_token_ids) + max_new_tokens)
        try:
            logits, state = self.prefill(prompt_token_ids, request_id=request_id)
            eos_ids = self.eos_token_ids
            prompt_ids = list(prompt_token_ids)
            output_ids: list[int] = []
            for step in range(max_new_tokens):
                validate_model_scores(logits)
                token_id = self.sample_next_token(logits, prompt_ids + output_ids, temperature=0.0)
                output_ids.append(token_id)
                if token_id in eos_ids or step + 1 == max_new_tokens:
                    break
                logits = self.decode_step(state, token_id)
            return output_ids
        finally:
            if request_id is not None:
                assert self.kv_cache is not None
                self.kv_cache.release(request_id)

    # Baseline: recover Transformers-owned cache state for the dense step runner.
    def _read_cache(self, output) -> Cache | tuple[tuple[torch.Tensor, ...], ...]:
        cache = getattr(output, "cache", None)
        if cache is None:
            cache = getattr(output, "past_key_values", None)
        if cache is None:
            raise RuntimeError("model did not return a KV cache with use_cache=True")
        return cache

    # Benchmark reference: the shared worker will drive serving with prefill and decode steps.
    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        cancellation_event: Event | None = None,
    ) -> GenerationResult:
        """Generate a completion for one prompt and measure model execution time."""
        if not prompt.strip():
            raise ValueError("prompt must contain at least one non-whitespace character")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least 1")
        sampling = _transformers_sampling(temperature)

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        prompt_tokens = inputs["input_ids"].shape[-1]
        if prompt_tokens + max_new_tokens > self.config.max_model_len:
            raise ValueError("prompt plus max_tokens exceeds max_model_len")
        if cancellation_event is not None and cancellation_event.is_set():
            return GenerationResult("", prompt_tokens, 0, 0.0, "cancelled")
        generation_kwargs: dict[str, object] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.eos_token_id,
            **sampling,
        }
        if cancellation_event is not None:
            generation_kwargs["stopping_criteria"] = StoppingCriteriaList(
                [_CancellationStoppingCriteria(cancellation_event)]
            )

        self._synchronize()
        generation_start = perf_counter()
        with torch.inference_mode():
            output_ids = self.model.generate(**inputs, **generation_kwargs)
        self._synchronize()
        generation_time = perf_counter() - generation_start

        generated_ids = output_ids[0, prompt_tokens:].tolist()
        cancelled = (
            len(generated_ids) < max_new_tokens
            and cancellation_event is not None
            and cancellation_event.is_set()
        )
        return self._generation_result(generated_ids, prompt_tokens, generation_time, cancelled)

    # Benchmark reference: this fixed batch runs to completion inside one model.generate() call.
    def generate_batch(
        self,
        prompts: list[str],
        *,
        max_new_tokens: int,
        temperature: float,
        cancellation_events: Sequence[Event | None] | None = None,
    ) -> list[GenerationResult]:
        """Generate one compatible batch of prompts in a single model call."""
        if not prompts:
            return []
        if any(not prompt.strip() for prompt in prompts):
            raise ValueError("prompt must contain at least one non-whitespace character")
        if max_new_tokens < 1:
            raise ValueError("invalid generation parameters")
        sampling = _transformers_sampling(temperature)
        if cancellation_events is not None and len(cancellation_events) != len(prompts):
            raise ValueError("batch cancellation events must match the prompts")

        padding_side = self.tokenizer.padding_side
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        try:
            inputs = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.device)
        finally:
            self.tokenizer.padding_side = padding_side
        prompt_lengths = inputs["attention_mask"].sum(dim=-1).tolist()
        if any(length + max_new_tokens > self.config.max_model_len for length in prompt_lengths):
            raise ValueError("prompt plus max_tokens exceeds max_model_len")
        padded_length = inputs["input_ids"].shape[-1]
        cancellation = None
        if cancellation_events and any(event is not None for event in cancellation_events):
            cancellation = _BatchCancellation(cancellation_events, padded_length)
            if all(length == 0 for length in cancellation.lengths):
                return [self._generation_result([], length, 0.0, True) for length in prompt_lengths]
            sampling["stopping_criteria"] = StoppingCriteriaList([cancellation])

        self._synchronize()
        started = perf_counter()
        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.tokenizer.eos_token_id
        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                pad_token_id=pad_token_id,
                **sampling,
            )
        self._synchronize()
        elapsed = perf_counter() - started
        cancelled_lengths = (
            cancellation.lengths if cancellation is not None else [None] * len(prompts)
        )
        return [
            self._generation_result(
                generated_ids[:length],
                prompt_length,
                elapsed,
                length is not None and length < max_new_tokens,
            )
            for generated_ids, prompt_length, length in zip(
                outputs[:, padded_length:].tolist(), prompt_lengths, cancelled_lengths, strict=True
            )
        ]

    def _generation_result(
        self, token_ids: list[int], prompt_tokens: int, elapsed: float, cancelled: bool = False
    ) -> GenerationResult:
        text_count = _text_token_count(token_ids, self.eos_token_ids)
        saw_eos = text_count < len(token_ids)
        return GenerationResult(
            text=self.tokenizer.decode(token_ids[:text_count], skip_special_tokens=True),
            prompt_tokens=prompt_tokens,
            generated_tokens=text_count + int(saw_eos),
            generation_time_seconds=elapsed,
            finish_reason="eos" if saw_eos else "cancelled" if cancelled else "length",
        )

    # Baseline only: a dedicated Transformers generation thread drives this stream.
    # The shared worker will publish tokens for both JSON and streaming requests.
    def stream(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        cancellation_event: Event | None = None,
        token_callback: Callable[[int], None] | None = None,
        input_token_callback: Callable[[int], None] | None = None,
    ) -> Generator[str, None, GenerationUsage]:
        """Stream decoded text fragments from one Transformers generation call."""
        if not prompt.strip():
            raise ValueError("prompt must contain at least one non-whitespace character")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least 1")
        sampling = _transformers_sampling(temperature)

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        prompt_tokens = inputs["input_ids"].shape[-1]
        if input_token_callback is not None:
            input_token_callback(int(prompt_tokens))
        if prompt_tokens + max_new_tokens > self.config.max_model_len:
            raise ValueError("prompt plus max_tokens exceeds max_model_len")
        if cancellation_event is not None and cancellation_event.is_set():
            return GenerationUsage(prompt_tokens, 0, "cancelled")
        streamer = _CountingTextIteratorStreamer(self.tokenizer, token_callback, self.eos_token_ids)
        generation_kwargs: dict[str, object] = {
            **inputs,
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.eos_token_id,
            "streamer": streamer,
            **sampling,
        }
        if cancellation_event is not None:
            generation_kwargs["stopping_criteria"] = StoppingCriteriaList(
                [_CancellationStoppingCriteria(cancellation_event)]
            )

        errors: list[BaseException] = []

        def generate_in_thread() -> None:
            try:
                with torch.inference_mode():
                    self.model.generate(**generation_kwargs)
            except BaseException as exc:
                logger.exception("Transformers streaming generation failed")
                errors.append(exc)
                # A tokenizer failure can also make end() fail. Signal the waiting consumer directly.
                streamer.on_finalized_text("", stream_end=True)

        worker = Thread(target=generate_in_thread, daemon=True)
        worker.start()
        completed = False
        try:
            yield from streamer
            completed = True
        finally:
            if not completed and cancellation_event is not None:
                cancellation_event.set()
            worker.join()
        if errors:
            raise RuntimeError("streaming generation failed") from errors[0]
        cancelled = (
            streamer.generated_tokens < max_new_tokens
            and cancellation_event is not None
            and cancellation_event.is_set()
        )
        return GenerationUsage(
            prompt_tokens,
            streamer.generated_tokens,
            "eos" if streamer.saw_eos else "cancelled" if cancelled else "length",
        )

    def _synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _resolve_dtype(self, name: str) -> torch.dtype:
        dtypes = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        try:
            dtype = dtypes[name]
        except KeyError as exc:
            supported = ", ".join(dtypes)
            raise ValueError(f"Unsupported dtype {name!r}; choose one of: {supported}") from exc
        if self.device.type == "cpu" and dtype == torch.float16:
            return torch.float32
        return dtype

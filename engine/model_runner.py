"""Loads a Hugging Face causal LM and runs single-prompt generation."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from threading import Event, Thread
from time import perf_counter

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
    TextIteratorStreamer,
)

from engine.config import EngineConfig


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """Generated completion and basic measurements for one request."""

    text: str
    prompt_tokens: int
    generated_tokens: int
    generation_time_seconds: float

    @property
    def tokens_per_second(self) -> float:
        if self.generation_time_seconds <= 0:
            return 0.0
        return self.generated_tokens / self.generation_time_seconds


class _CancellationStoppingCriteria(StoppingCriteria):
    def __init__(self, cancellation_event: Event) -> None:
        self.cancellation_event = cancellation_event

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        return self.cancellation_event.is_set()


class _CountingTextIteratorStreamer(TextIteratorStreamer):
    def __init__(self, tokenizer, token_callback: Callable[[int], None] | None) -> None:
        super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=True)
        self._first_put = True
        self._token_callback = token_callback

    def put(self, value) -> None:
        if self._first_put:
            self._first_put = False
        elif self._token_callback is not None:
            self._token_callback(int(value.numel()))
        super().put(value)


class ModelRunner:
    """Model backend for a single request at a time, using Transformers."""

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
        self.model.eval()
        self._synchronize()
        self.model_load_time_seconds = perf_counter() - load_start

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
        if temperature < 0:
            raise ValueError("temperature cannot be negative")

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        prompt_tokens = inputs["input_ids"].shape[-1]
        if prompt_tokens + max_new_tokens > self.config.max_model_len:
            raise ValueError("prompt plus max_tokens exceeds max_model_len")
        if cancellation_event is not None and cancellation_event.is_set():
            return GenerationResult("", prompt_tokens, 0, 0.0)
        generation_kwargs: dict[str, object] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if temperature > 0:
            generation_kwargs["temperature"] = temperature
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

        generated_ids = output_ids[0, prompt_tokens:]
        generated_tokens = generated_ids.shape[-1]
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        return GenerationResult(
            text=text,
            prompt_tokens=prompt_tokens,
            generated_tokens=generated_tokens,
            generation_time_seconds=generation_time,
        )

    def generate_batch(
        self,
        prompts: list[str],
        *,
        max_new_tokens: int,
        temperature: float,
    ) -> list[GenerationResult]:
        """Generate one compatible batch of prompts in a single model call."""
        if not prompts:
            return []
        if any(not prompt.strip() for prompt in prompts):
            raise ValueError("prompt must contain at least one non-whitespace character")
        if max_new_tokens < 1 or temperature < 0:
            raise ValueError("invalid generation parameters")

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

        self._synchronize()
        started = perf_counter()
        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.tokenizer.eos_token_id
        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                **({"temperature": temperature} if temperature > 0 else {}),
                pad_token_id=pad_token_id,
            )
        self._synchronize()
        elapsed = perf_counter() - started
        padded_length = inputs["input_ids"].shape[-1]
        results = []
        for index, prompt_length in enumerate(prompt_lengths):
            generated_ids = outputs[index, padded_length:]
            count = int(generated_ids.numel())
            if self.tokenizer.eos_token_id is not None:
                eos_positions = (generated_ids == self.tokenizer.eos_token_id).nonzero()
                if eos_positions.numel():
                    count = int(eos_positions[0, 0]) + 1
                    generated_ids = generated_ids[:count]
            results.append(GenerationResult(
                text=self.tokenizer.decode(generated_ids, skip_special_tokens=True),
                prompt_tokens=int(prompt_length),
                generated_tokens=count,
                generation_time_seconds=elapsed,
            ))
        return results

    def stream(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        cancellation_event: Event | None = None,
        token_callback: Callable[[int], None] | None = None,
        input_token_callback: Callable[[int], None] | None = None,
    ) -> Iterator[str]:
        """Stream decoded text fragments from one Transformers generation call."""
        if not prompt.strip():
            raise ValueError("prompt must contain at least one non-whitespace character")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least 1")
        if temperature < 0:
            raise ValueError("temperature cannot be negative")

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        prompt_tokens = inputs["input_ids"].shape[-1]
        if input_token_callback is not None:
            input_token_callback(int(prompt_tokens))
        if prompt_tokens + max_new_tokens > self.config.max_model_len:
            raise ValueError("prompt plus max_tokens exceeds max_model_len")
        if cancellation_event is not None and cancellation_event.is_set():
            return
        streamer = _CountingTextIteratorStreamer(self.tokenizer, token_callback)
        generation_kwargs: dict[str, object] = {
            **inputs,
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0,
            "pad_token_id": self.tokenizer.eos_token_id,
            "streamer": streamer,
        }
        if temperature > 0:
            generation_kwargs["temperature"] = temperature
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
                errors.append(exc)
                streamer.end()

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

"""Loads a Hugging Face causal LM and runs single-prompt generation."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from mini_vllm.config import EngineConfig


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
        generation_kwargs: dict[str, object] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if temperature > 0:
            generation_kwargs["temperature"] = temperature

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

"""Greedy and filtered temperature sampling."""

from math import isfinite

import torch
from transformers import TopKLogitsWarper, TopPLogitsWarper

MAX_SEED = 2**64 - 1
_FLOAT32 = torch.finfo(torch.float32)
_FLOAT64 = torch.finfo(torch.float64)
# Float32's smallest positive gap divided by this temperature is at least 256.
# A nonmaximum token then has zero probability at float32 precision.
_FLOAT32_ZERO_TAIL_TEMPERATURE = 2.0**-157


def validate_sampling_filters(top_k: int | None, top_p: float | None) -> None:
    if top_k is not None and (type(top_k) is not int or top_k < 0):
        raise ValueError("top_k must be a nonnegative integer")
    if top_p is not None and (
        not isinstance(top_p, (int, float)) or isinstance(top_p, bool) or not 0 < top_p <= 1
    ):
        raise ValueError("top_p must be greater than 0 and at most 1")


def scale_logits(scores: torch.Tensor, temperature: float) -> torch.Tensor:
    if scores.dtype not in (torch.float32, torch.float64):
        scores = scores.float()
    if scores.dtype == torch.float32 and temperature <= _FLOAT32_ZERO_TAIL_TEMPERATURE:
        # Keep exact ties and avoid sorting or sampling float64 tensors on the GPU.
        centered = scores - scores.amax(dim=-1, keepdim=True)
        return torch.where(centered == 0, 0.0, -torch.inf)
    if not _FLOAT32.tiny <= temperature <= _FLOAT32.max:
        scores = scores.double()
    if temperature < 1:
        scores = scores - scores.amax(dim=-1, keepdim=True)
        if temperature < _FLOAT64.tiny:
            scores = scores * 2**52
            temperature *= 2**52
    return scores / temperature


def validate_model_scores(logits: torch.Tensor) -> None:
    """Check score rows during untimed verification, allowing masked tokens."""
    if not logits.amax(dim=-1).isfinite().all().item():
        raise RuntimeError("model scores must contain a finite maximum")


class Sampler:
    """Choose one token ID from the final dimension of a logits tensor."""

    def sample(
        self,
        logits: torch.Tensor,
        temperature: float = 0.0,
        *,
        top_k: int | None = None,
        top_p: float | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        if not isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        validate_sampling_filters(top_k, top_p)
        if temperature == 0:
            return logits.argmax(dim=-1)

        scores = scale_logits(logits.reshape(-1, logits.shape[-1]), temperature)
        if top_k:
            scores = TopKLogitsWarper(top_k)(None, scores)
        if top_p is not None and top_p < 1.0:
            scores = TopPLogitsWarper(top_p)(None, scores)
        probabilities = torch.softmax(scores, dim=-1)
        return torch.multinomial(probabilities, num_samples=1, generator=generator).reshape(
            logits.shape[:-1]
        )

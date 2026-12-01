"""Greedy and filtered temperature sampling."""

from math import isfinite

import torch
from transformers import TopKLogitsWarper, TopPLogitsWarper

MAX_SEED = 2**64 - 1
_FLOAT32 = torch.finfo(torch.float32)
_FLOAT64 = torch.finfo(torch.float64)


def validate_sampling_filters(top_k: int | None, top_p: float | None) -> None:
    if top_k is not None and (type(top_k) is not int or top_k < 0):
        raise ValueError("top_k must be a nonnegative integer")
    if top_p is not None and (
        not isinstance(top_p, (int, float)) or isinstance(top_p, bool) or not 0 < top_p <= 1
    ):
        raise ValueError("top_p must be greater than 0 and at most 1")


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

        scores = logits.reshape(-1, logits.shape[-1])
        if scores.dtype not in (torch.float32, torch.float64):
            scores = scores.float()
        if not _FLOAT32.tiny <= temperature <= _FLOAT32.max:
            scores = scores.double()
        if temperature < 1:
            # Center before increasing the magnitude of logits to keep the maximum finite.
            scores = scores - scores.amax(dim=-1, keepdim=True)
            if temperature < _FLOAT64.tiny:
                # Scale numerator and denominator together to avoid an infinite reciprocal.
                scores = scores * 2**52
                temperature *= 2**52
        # Temperatures >= 1 can divide first, avoiding overflow when the logits span the dtype.
        scores = scores / temperature
        if top_k:
            scores = TopKLogitsWarper(top_k)(None, scores)
        if top_p is not None and top_p < 1.0:
            scores = TopPLogitsWarper(top_p)(None, scores)
        probabilities = torch.softmax(scores, dim=-1)
        return torch.multinomial(probabilities, num_samples=1, generator=generator).reshape(
            logits.shape[:-1]
        )

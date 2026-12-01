"""Greedy and filtered temperature sampling."""

from math import isfinite

import torch
from transformers import TopKLogitsWarper, TopPLogitsWarper

MAX_SEED = 2**64 - 1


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
        if temperature == 0:
            return logits.argmax(dim=-1)

        scores = logits.reshape(-1, logits.shape[-1])
        if not scores.is_floating_point():
            scores = scores.float()
        # Center before scaling so a very small positive temperature keeps a finite maximum.
        scores = (scores - scores.amax(dim=-1, keepdim=True)) / max(
            temperature, torch.finfo(scores.dtype).tiny
        )
        if top_k:
            scores = TopKLogitsWarper(top_k)(None, scores)
        if top_p is not None and top_p < 1.0:
            scores = TopPLogitsWarper(top_p)(None, scores)
        probabilities = torch.softmax(scores, dim=-1)
        return torch.multinomial(probabilities, num_samples=1, generator=generator).reshape(
            logits.shape[:-1]
        )

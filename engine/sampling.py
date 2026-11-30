"""Greedy and temperature-based token sampling."""

import torch


class Sampler:
    """Choose one token ID from the final dimension of a logits tensor."""

    def sample(self, logits: torch.Tensor, temperature: float = 0.0) -> torch.Tensor:
        if temperature < 0:
            raise ValueError("temperature cannot be negative")
        if temperature == 0:
            return logits.argmax(dim=-1)
        probabilities = torch.softmax(logits / temperature, dim=-1)
        return torch.multinomial(probabilities, num_samples=1).squeeze(-1)

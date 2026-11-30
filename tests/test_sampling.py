import torch

from engine.sampling import Sampler


def test_sampler_uses_argmax_when_temperature_is_zero():
    logits = torch.tensor([[0.0, 1.0, 0.5]])
    assert Sampler().sample(logits).tolist() == [1]

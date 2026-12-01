import torch

from engine.sampling import Sampler


def test_sampler_uses_argmax_when_temperature_is_zero():
    logits = torch.tensor([[0.0, 1.0, 0.5]])
    generator = torch.Generator().manual_seed(42)
    state = generator.get_state()
    assert Sampler().sample(logits, top_k=1, top_p=0.01, generator=generator).tolist() == [1]
    assert torch.equal(generator.get_state(), state)


def test_top_p_is_applied_after_top_k():
    logits = torch.tensor([[2.0, 1.0, 0.0]]).repeat(32, 1)
    generator = torch.Generator().manual_seed(42)
    sampler = Sampler()
    filtered = sampler.sample(logits, 1.0, top_k=2, top_p=0.7, generator=generator)
    assert set(filtered.tolist()) == {0}
    unfiltered = sampler.sample(logits, 1.0, top_k=0, top_p=1.0, generator=generator)
    assert set(unfiltered.tolist()) == {0, 1, 2}


def test_small_positive_temperature_keeps_maximum_logits_valid():
    logits = torch.tensor([0.0, 1.0, 0.5])
    assert Sampler().sample(logits, temperature=1e-300).item() == 1

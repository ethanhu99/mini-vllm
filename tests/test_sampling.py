from unittest.mock import patch

import pytest
import torch

from engine.sampling import Sampler, validate_model_scores


@pytest.fixture(
    params=[
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable"),
        ),
    ]
)
def device(request):
    return request.param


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


def test_top_k_and_top_p_at_filter_boundaries():
    logits = torch.tensor([[2.0, 1.0, 0.0]]).repeat(16, 1)
    sampler = Sampler()

    def sample(**filters):
        generator = torch.Generator().manual_seed(42)
        return sampler.sample(logits, 1.0, generator=generator, **filters)

    assert torch.equal(sample(top_k=0, top_p=1.0), sample(top_k=100))
    assert sample(top_k=1).tolist() == [0] * 16
    assert sample(top_p=1e-12).tolist() == [0] * 16


def test_small_positive_temperature_keeps_maximum_logits_valid(device):
    logits = torch.tensor([0.0, 1.0, 0.5], device=device)
    assert Sampler().sample(logits, temperature=1e-300).item() == 1
    assert Sampler().sample(logits, temperature=5e-324).item() == 1


def test_extremely_small_temperature_preserves_exact_ties_without_float64(device):
    logits = torch.tensor([[3.0, 3.0, 2.0, -torch.inf]], device=device).repeat(64, 1)
    with patch.object(torch, "multinomial", wraps=torch.multinomial) as draw:
        result = Sampler().sample(
            logits,
            temperature=1e-50,
            top_k=1,
            generator=torch.Generator(device=device).manual_seed(42),
        )
    assert set(result.tolist()) == {0, 1}
    assert draw.call_args.args[0].dtype == torch.float32


@pytest.mark.parametrize("values", [[0.0, torch.nan], [0.0, torch.inf], [-torch.inf] * 2])
def test_benchmark_score_validation_rejects_invalid_logits(device, values):
    with pytest.raises(RuntimeError, match="finite maximum"):
        validate_model_scores(torch.tensor(values, device=device))


def test_benchmark_score_validation_accepts_partially_masked_rows(device):
    validate_model_scores(torch.tensor([[0.0, -torch.inf], [-torch.inf, -1.0]], device=device))


@pytest.mark.parametrize(
    ("values", "dtype", "temperature"),
    [
        ([-60000.0, 60000.0], torch.float16, 60000.0),
        ([-3e38, 3e38], torch.bfloat16, 3e38),
        ([-3e38, 3e38], torch.float32, 3e38),
        ([-3e38, 3e38], torch.float32, 6e38),
        ([0.0, 1e-39], torch.float32, 1e-40),
    ],
)
def test_temperature_scaling_preserves_finite_distribution(values, dtype, temperature, device):
    logits = torch.tensor(values, dtype=dtype)
    expected = torch.softmax(logits.double() / temperature, dim=-1)
    with patch.object(torch, "multinomial", wraps=torch.multinomial) as draw:
        Sampler().sample(logits.to(device), temperature)
    probabilities = draw.call_args.args[0][0].cpu()
    torch.testing.assert_close(probabilities.double(), expected, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("temperature", [0.0, 0.7])
@pytest.mark.parametrize(
    "options",
    [
        {"top_p": 0.0},
        {"top_p": 1.1},
        {"top_p": float("nan")},
        {"top_p": True},
        {"top_k": -1},
        {"top_k": True},
    ],
)
def test_sampler_rejects_invalid_explicit_filters(temperature, options):
    with pytest.raises(ValueError, match=next(iter(options))):
        Sampler().sample(torch.tensor([0.0, 1.0]), temperature, **options)

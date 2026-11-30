import pytest
import torch

from mini_vllm.config import EngineConfig
from mini_vllm.engine.llm_engine import LLMEngine
from mini_vllm.model_runner import model_runner as model_runner_module


class FakeBatch(dict):
    def to(self, device):
        return FakeBatch({key: value.to(device) for key, value in self.items()})


class FakeTokenizer:
    eos_token_id = 0

    def __call__(self, prompt, return_tensors):
        assert prompt == "test prompt"
        assert return_tensors == "pt"
        return FakeBatch(
            input_ids=torch.tensor([[1, 2, 3]]),
            attention_mask=torch.tensor([[1, 1, 1]]),
        )

    def decode(self, token_ids, skip_special_tokens):
        assert token_ids.tolist() == [4, 5]
        assert skip_special_tokens is True
        return "synthetic completion"


class FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.generation_args = None

    def generate(self, input_ids, **kwargs):
        self.generation_args = kwargs
        new_tokens = torch.tensor([[4, 5]], device=input_ids.device)
        return torch.cat((input_ids, new_tokens), dim=-1)


@pytest.fixture
def fake_backend(monkeypatch):
    tokenizer = FakeTokenizer()
    model = FakeModel()
    loaded = {}

    def load_tokenizer(model_name):
        loaded["model_name"] = model_name
        return tokenizer

    def load_model(model_name, *, torch_dtype):
        loaded["dtype"] = torch_dtype
        return model

    monkeypatch.setattr(
        model_runner_module.AutoTokenizer,
        "from_pretrained",
        staticmethod(load_tokenizer),
    )
    monkeypatch.setattr(
        model_runner_module.AutoModelForCausalLM,
        "from_pretrained",
        staticmethod(load_model),
    )
    return model, loaded


def build_engine():
    return LLMEngine(EngineConfig(model_name="tiny-local-test", device="cpu"))


def test_engine_loads_backend_and_generates_completion(fake_backend):
    model, loaded = fake_backend
    engine = build_engine()

    result = engine.generate("test prompt", max_new_tokens=8)

    assert loaded["model_name"] == "tiny-local-test"
    assert loaded["dtype"] == torch.float32
    assert engine.model_load_time_seconds >= 0
    assert result.text == "synthetic completion"
    assert result.prompt_tokens == 3
    assert result.generated_tokens == 2
    assert result.generation_time_seconds >= 0
    assert result.tokens_per_second >= 0
    assert model.generation_args["do_sample"] is False
    assert model.generation_args["max_new_tokens"] == 8


def test_engine_passes_sampling_parameters(fake_backend):
    model, _ = fake_backend
    engine = build_engine()

    engine.generate("test prompt", max_new_tokens=5, temperature=0.7)

    assert model.generation_args["do_sample"] is True
    assert model.generation_args["temperature"] == 0.7


def test_engine_rejects_empty_prompt(fake_backend):
    engine = build_engine()

    with pytest.raises(ValueError, match="prompt"):
        engine.generate("   ")

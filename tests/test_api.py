from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from starlette.datastructures import State

from api import routes
from api.server import app


def test_health_endpoint_reports_ok():
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.parametrize("path", ["/generate", "/generate/stream"])
def test_sampling_options_require_a_continuous_backend(path, monkeypatch):
    monkeypatch.setenv("MINI_VLLM_BACKEND", "microbatch")
    monkeypatch.setattr(app, "state", State({"engine": None}))
    response = TestClient(app).post(path, json={"prompt": "prompt", "seed": 0})
    assert response.status_code == 400
    assert response.json()["detail"] == "top_k, top_p, and seed require a continuous backend"


@pytest.mark.parametrize("path", ["/generate", "/generate/stream"])
def test_chat_prompts_require_a_continuous_backend(path, monkeypatch):
    monkeypatch.setenv("MINI_VLLM_BACKEND", "microbatch")
    monkeypatch.setattr(app, "state", State({"engine": None}))
    response = TestClient(app).post(path, json={"prompt": "prompt", "chat": True})
    assert response.status_code == 400
    assert "Select Raw completion" in response.json()["detail"]


@pytest.mark.parametrize(
    ("name", "engine_type", "paged"),
    [
        ("microbatch", routes.InferenceEngine, False),
        ("continuous", routes.ContinuousInferenceEngine, False),
        ("continuous-paged", routes.ContinuousInferenceEngine, True),
    ],
)
def test_explicit_backend_selection(name, engine_type, paged, monkeypatch):
    monkeypatch.setenv("MINI_VLLM_BACKEND", name)
    assert routes._BACKENDS[name] is engine_type
    monkeypatch.setitem(routes._BACKENDS, name, lambda config: SimpleNamespace(config=config))
    api = SimpleNamespace(state=State({"engine": None}))
    assert routes._get_engine(api).config.use_paged_kv_cache is paged


def test_model_source_can_be_overridden_for_a_mounted_snapshot(monkeypatch):
    monkeypatch.setenv("MINI_VLLM_BACKEND", "continuous-paged")
    monkeypatch.setenv("MINI_VLLM_MODEL", "/models/qwen-snapshot")
    monkeypatch.setitem(
        routes._BACKENDS, "continuous-paged", lambda config: SimpleNamespace(config=config)
    )
    api = SimpleNamespace(state=State({"engine": None}))

    assert routes._get_engine(api).config.model_name == "/models/qwen-snapshot"


@pytest.mark.parametrize(
    "options",
    [
        {"top_k": -1},
        {"top_k": True},
        {"top_p": 0},
        {"top_p": 1.1},
        {"seed": -1},
        {"seed": 2**64},
    ],
)
@pytest.mark.parametrize("path", ["/generate", "/generate/stream"])
def test_sampling_option_validation(path, options):
    response = TestClient(app).post(path, json={"prompt": "prompt", **options})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", next(iter(options))]

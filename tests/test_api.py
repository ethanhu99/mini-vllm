import pytest
from fastapi.testclient import TestClient
from starlette.datastructures import State

from api.server import app


def test_health_endpoint_reports_ok():
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.parametrize("path", ["/generate", "/generate/stream"])
def test_sampling_options_require_a_continuous_backend(path, monkeypatch):
    monkeypatch.delenv("MINI_VLLM_BACKEND", raising=False)
    monkeypatch.setattr(app, "state", State({"engine": None}))
    response = TestClient(app).post(path, json={"prompt": "prompt", "seed": 0})
    assert response.status_code == 400
    assert response.json()["detail"] == "top_k, top_p, and seed require a continuous backend"


@pytest.mark.parametrize(
    "options", [{"top_k": -1}, {"top_k": True}, {"top_p": 0}, {"top_p": 1.1}, {"seed": 2**64}]
)
def test_sampling_option_validation(options):
    response = TestClient(app).post("/generate", json={"prompt": "prompt", **options})
    assert response.status_code == 422

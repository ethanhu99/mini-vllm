import asyncio
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from api import demo_access, routes
from api.demo_access import DemoAccess
from api.server import create_app
from engine.model_runner import GenerationUsage
from scripts.build_portfolio import build

AUTH = {"Authorization": "Bearer test-passcode"}


@pytest.fixture
def shared_demo(monkeypatch):
    monkeypatch.setenv("MINI_VLLM_DEMO_PASSCODE", "test-passcode")
    return create_app()


def test_console_and_portfolio_share_assets(tmp_path, monkeypatch):
    monkeypatch.delenv("MINI_VLLM_DEMO_PASSCODE", raising=False)
    app = create_app()
    client = TestClient(app)
    assert client.get("/").status_code == 200
    assert 'data-mode="live" data-view="playground"' in client.get("/").text
    assert "javascript" in client.get("/assets/console.js").headers["content-type"]
    assert client.get("/assets/replay.json").json()["trial"] == 1
    assert client.get("/metrics").json()["model_loaded"] == 0
    assert app.state.engine is None

    portfolio = tmp_path / "mini-vllm"
    build(portfolio)
    assert 'data-mode="portfolio" data-view="engine"' in (portfolio / "index.html").read_text()
    assert (portfolio / "assets" / "console.js").read_bytes() == client.get(
        "/assets/console.js"
    ).content


def test_shared_demo_authentication(shared_demo):
    client = TestClient(shared_demo)
    assert client.get("/").status_code == 200
    assert client.get("/health").status_code == 200
    assert client.get("/metrics", headers=AUTH).headers["Cache-Control"] == "no-store"
    assert client.get("/metrics", headers={"Authorization": "Bearer incorrect"}).status_code == 401
    assert client.get("/metrics").status_code == 401
    assert client.post("/generate", json={"prompt": "Hello"}).status_code == 401
    assert client.post("/generate/stream", json={"prompt": "Hello"}).status_code == 401
    assert shared_demo.state.engine is None


@pytest.mark.parametrize("path", ["/generate", "/generate/stream"])
def test_shared_demo_limits_before_loading_model(path, shared_demo):
    client = TestClient(shared_demo)
    assert (
        client.post(path, headers=AUTH, json={"prompt": "a", "max_tokens": 257}).status_code == 422
    )
    assert client.post(path, headers=AUTH, json={"prompt": "é" * 4097}).status_code == 413
    assert client.post(path, headers=AUTH, content=b" " * 65537).status_code == 413
    assert shared_demo.state.engine is None


def test_shared_demo_stream_preserves_events_and_applies_deadline(shared_demo, monkeypatch):
    def stream(*args, **kwargs):
        yield "Live text"
        return GenerationUsage(prompt_tokens=3, generated_tokens=2, finish_reason="length")

    monkeypatch.setattr(routes, "_get_engine", lambda app: SimpleNamespace(stream=stream))
    seen_deadlines = []
    original = routes.limit_generation

    def limit(payload):
        limited = original(payload)
        seen_deadlines.append(limited.timeout_seconds)
        return limited

    monkeypatch.setattr(routes, "limit_generation", limit)
    response = TestClient(shared_demo).post(
        "/generate/stream",
        headers=AUTH,
        json={"prompt": "Sample", "timeout_seconds": 300},
    )
    assert response.status_code == 200
    assert response.headers["X-Accel-Buffering"] == "no"
    assert 'event: token\ndata: {"text": "Live text"}' in response.text
    assert 'event: usage\ndata: {"input_tokens": 3, "output_tokens": 2' in response.text
    assert response.text.endswith("event: done\ndata: [DONE]\n\n")
    assert seen_deadlines == [30]


def test_shared_demo_rate_limit_is_shared_across_routes(shared_demo, monkeypatch):
    clock = [200.0]
    monkeypatch.setattr(demo_access, "monotonic", lambda: clock[0])
    client = TestClient(shared_demo)
    for _ in range(12):
        assert client.post("/generate", headers=AUTH, json={"prompt": ""}).status_code == 422
    response = client.post("/generate/stream", headers=AUTH, json={"prompt": ""})
    assert response.status_code == 429
    assert response.headers["Retry-After"] == "60"
    clock[0] += 60
    assert client.post("/generate/stream", headers=AUTH, json={"prompt": ""}).status_code == 422


def test_demo_slot_is_held_until_stream_disconnect():
    async def scenario():
        responses = asyncio.Queue()

        async def downstream(scope, receive, send):
            assert (await receive())["body"] == b"{}"
            await send({"type": "http.response.start", "status": 200, "headers": []})
            assert (await receive())["type"] == "http.disconnect"

        access = DemoAccess(downstream, passcode="test-passcode")

        async def request():
            messages = asyncio.Queue()
            messages.put_nowait({"type": "http.request", "body": b"{", "more_body": True})
            messages.put_nowait({"type": "http.request", "body": b"}"})
            scope = {
                "type": "http",
                "method": "POST",
                "path": "/generate/stream",
                "headers": [(b"authorization", b"Bearer test-passcode")],
            }
            task = asyncio.create_task(access(scope, messages.get, responses.put))
            started = await responses.get()
            assert started["type"] == "http.response.start"
            return task, messages, started["status"]

        streams = [await request() for _ in range(4)]
        assert all(status == 200 for _, _, status in streams)
        assert access.in_flight == 4
        rejected, _, status = await request()
        assert status == 429
        assert (await responses.get())["type"] == "http.response.body"
        await rejected
        assert access.in_flight == 4
        open_stream, messages, _ = streams.pop()
        messages.put_nowait({"type": "http.disconnect"})
        await open_stream
        assert access.in_flight == 3
        streams.append(await request())
        assert streams[-1][2] == 200
        assert access.in_flight == 4
        for task, messages, _ in streams:
            messages.put_nowait({"type": "http.disconnect"})
            await task
        assert access.in_flight == 0

    asyncio.run(asyncio.wait_for(scenario(), timeout=5))

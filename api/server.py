"""FastAPI application entry point."""

from asyncio import to_thread
from contextlib import asynccontextmanager
from os import getenv
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api.demo_access import DemoAccess
from api.routes import close_engine, router
from monitoring.metrics import Metrics

_DEMO_DIR = Path(__file__).with_name("demo")


def demo_page() -> FileResponse:
    return FileResponse(_DEMO_DIR / "index.html", headers={"Cache-Control": "no-cache"})


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.closing = False
    try:
        yield
    finally:
        app.state.closing = True
        await to_thread(close_engine, app)


def create_app() -> FastAPI:
    passcode = getenv("MINI_VLLM_DEMO_PASSCODE")
    if passcode is not None and (
        not passcode or not passcode.isascii() or not passcode.isprintable() or " " in passcode
    ):
        raise ValueError("MINI_VLLM_DEMO_PASSCODE must be a nonempty ASCII passcode without spaces")
    app = FastAPI(title="MiniVLLM", version="0.1.0", lifespan=lifespan)
    app.state.engine = None
    app.state.metrics = Metrics()
    app.state.demo_limits = passcode is not None
    if passcode is not None:
        app.add_middleware(DemoAccess, passcode=passcode)
    app.include_router(router)
    app.add_api_route("/", demo_page, methods=["GET", "HEAD"], include_in_schema=False)
    app.mount("/assets", StaticFiles(directory=_DEMO_DIR / "assets"), name="demo-assets")
    return app


app = create_app()

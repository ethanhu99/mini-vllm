"""FastAPI application entry point."""

from asyncio import to_thread
from contextlib import asynccontextmanager

from fastapi import FastAPI

from api.routes import close_engine, router
from monitoring.metrics import Metrics


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.closing = False
    try:
        yield
    finally:
        app.state.closing = True
        await to_thread(close_engine, app)


def create_app() -> FastAPI:
    app = FastAPI(title="MiniVLLM", version="0.1.0", lifespan=lifespan)
    app.state.engine = None
    app.state.metrics = Metrics()
    app.include_router(router)
    return app


app = create_app()

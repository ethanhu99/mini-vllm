"""FastAPI application entry point."""

from asyncio import to_thread
from contextlib import asynccontextmanager

from fastapi import FastAPI

from api.routes import close_continuous_worker, router


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.closing = False
    try:
        yield
    finally:
        app.state.closing = True
        await to_thread(close_continuous_worker, app)


app = FastAPI(title="MiniVLLM", version="0.1.0", lifespan=lifespan)
app.state.engine = None
app.include_router(router)

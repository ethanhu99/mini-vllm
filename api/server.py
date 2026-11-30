"""FastAPI application entry point."""

from fastapi import FastAPI

from api.routes import router

app = FastAPI(title="MiniVLLM", version="0.1.0")
app.state.engine = None
app.include_router(router)

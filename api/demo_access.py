"""Opt-in access and request limits for the shared demo."""

from __future__ import annotations

from asyncio import wait_for
from collections import deque
from hmac import compare_digest
from math import ceil
from time import monotonic

from fastapi import HTTPException
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from api.schemas import GenerateRequest

MAX_PROMPT_BYTES = 8 * 1024
MAX_OUTPUT_TOKENS = 256
MAX_GENERATION_SECONDS = 30
_MAX_BODY_BYTES = 64 * 1024
_MAX_IN_FLIGHT = 4
_STARTS_PER_MINUTE = 12
_WINDOW_SECONDS = 60
_GENERATION_PATHS = {"/generate", "/generate/stream"}


def limit_generation(payload: GenerateRequest) -> GenerateRequest:
    try:
        prompt_bytes = payload.prompt.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise HTTPException(422, "Enter a valid Unicode prompt.") from exc
    if len(prompt_bytes) > MAX_PROMPT_BYTES:
        raise HTTPException(413, "The demo accepts prompts up to 8 KiB.")
    if payload.max_tokens > MAX_OUTPUT_TOKENS:
        raise HTTPException(422, "The demo can generate up to 256 tokens per request.")
    timeout = min(payload.timeout_seconds or MAX_GENERATION_SECONDS, MAX_GENERATION_SECONDS)
    return payload.model_copy(update={"timeout_seconds": timeout})


async def _read_body(receive: Receive) -> bytes | None:
    body = bytearray()
    while True:
        message = await receive()
        if message["type"] == "http.disconnect":
            return None
        body.extend(message.get("body", b""))
        if len(body) > _MAX_BODY_BYTES:
            raise ValueError("Request body exceeds 64 KiB.")
        if not message.get("more_body", False):
            return bytes(body)


class DemoAccess:
    """Hold one permit until the ASGI response, including its stream, exits."""

    def __init__(self, app: ASGIApp, *, passcode: str) -> None:
        self.app = app
        self.authorization = f"Bearer {passcode}".encode("ascii")
        self.starts: deque[float] = deque()
        self.in_flight = 0

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope["path"]
        root_path = scope.get("root_path", "")
        if root_path and path.startswith(root_path + "/"):
            path = path[len(root_path) :]
        path = path.rstrip("/")
        generation = path in _GENERATION_PATHS and scope["method"] == "POST"
        if path != "/metrics" and not generation:
            await self.app(scope, receive, send)
            return

        supplied = Headers(scope=scope).get("authorization", "").encode("latin-1")
        if not compare_digest(supplied, self.authorization):
            response = JSONResponse(
                {"detail": "Enter the demo passcode."},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer", "Cache-Control": "no-store"},
            )
            await response(scope, receive, send)
            return
        if not generation:
            await self.app(scope, receive, send)
            return

        now = monotonic()
        while self.starts and self.starts[0] <= now - _WINDOW_SECONDS:
            self.starts.popleft()
        if len(self.starts) >= _STARTS_PER_MINUTE:
            retry = ceil(self.starts[0] + _WINDOW_SECONDS - now)
            response = self._busy("Demo rate limit reached.", retry)
        elif self.in_flight >= _MAX_IN_FLIGHT:
            response = self._busy("All demo slots are in use.", 2)
        else:
            # One event loop owns the counters, and there is no await before acquiring a slot.
            self.in_flight += 1
            self.starts.append(now)
            try:
                await self._generation(scope, receive, send)
            finally:
                self.in_flight -= 1
            return
        await response(scope, receive, send)

    @staticmethod
    def _busy(detail: str, retry: int) -> JSONResponse:
        return JSONResponse(
            {"detail": detail}, status_code=429, headers={"Retry-After": str(retry)}
        )

    async def _generation(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            body = await wait_for(_read_body(receive), timeout=5)
        except TimeoutError:
            response = JSONResponse({"detail": "Request body timed out."}, status_code=408)
        except ValueError as exc:
            response = JSONResponse({"detail": str(exc)}, status_code=413)
        else:
            if body is None:
                return
            delivered = False

            async def replay() -> Message:
                nonlocal delivered
                if not delivered:
                    delivered = True
                    return {"type": "http.request", "body": body, "more_body": False}
                return await receive()

            await self.app(scope, replay, send)
            return
        await response(scope, receive, send)

"""FastAPI entrypoint: uvicorn app.main:app --port 8000"""

from __future__ import annotations

import time
import uuid

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from . import __version__
from .auth import ApiKeyAuth, User
from .config import Settings
from .observability import get_logger
from .rag import RAGService

log = get_logger()


class QueryIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=10)


def create_app(settings: Settings | None = None, service: RAGService | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    service = service or RAGService(settings)
    auth = ApiKeyAuth.from_file(settings.api_keys_file)
    app = FastAPI(title="Dispute Ops Knowledge Assistant (FDE project 4)", version=__version__)
    app.state.service = service

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        request.state.request_id = request_id[:64]
        start = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        log.info(
            "http_request",
            extra={
                "fields": {
                    "event": "http_request",
                    "request_id": request.state.request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status": response.status_code,
                    "duration_ms": round((time.perf_counter() - start) * 1000, 3),
                }
            },
        )
        return response

    def current_user(request: Request) -> User:
        user = auth.authenticate(request.headers.get("x-api-key"))
        if user is None:
            service.metrics.inc("rag_auth_failures_total")
            raise HTTPException(status_code=401, detail="missing or invalid API key")
        return user

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "version": __version__,
            "chunks": len(service.chunks),
            "provider": service.provider.name,
        }

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> PlainTextResponse:
        return PlainTextResponse(service.metrics.render(), media_type="text/plain; version=0.0.4")

    @app.get("/whoami")
    def whoami(user: User = Depends(current_user)) -> dict:
        return {"user_id": user.user_id, "groups": sorted(user.groups)}

    @app.post("/query")
    def query(body: QueryIn, request: Request, user: User = Depends(current_user)) -> dict:
        return service.answer(body.question, user, request.state.request_id, body.top_k)

    @app.get("/traces/{request_id}")
    def get_trace(request_id: str, user: User = Depends(current_user)) -> dict:
        trace = service.traces.get(request_id)
        if trace is None or (trace["user_id"] != user.user_id and "admin" not in user.groups):
            raise HTTPException(status_code=404, detail="trace not found")
        return trace

    @app.get("/traces")
    def list_traces(limit: int = 20, user: User = Depends(current_user)) -> list[dict]:
        if "admin" not in user.groups:
            raise HTTPException(status_code=403, detail="admin only")
        return service.traces.recent(min(max(limit, 1), 100))

    return app


app = create_app()

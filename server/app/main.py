import json
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from slowapi.errors import RateLimitExceeded

from app.api.v1.router import api_router
from app.core.config import Settings, get_settings
from app.core.exceptions import (
    AppError,
    app_error_handler,
    http_exception_handler,
    unhandled_exception_handler,
    validation_exception_handler,
)
from app.core.logging import configure_logging, get_logger, request_id_var
from app.core.rate_limit import limiter, rate_limit_exceeded_handler
from app.db.client import close_db, connect_db
from app.db.indexes import ensure_indexes
from app.repositories.job_repo import JobRepository

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    configure_logging(settings.log_level, env=settings.env)
    try:
        db = await connect_db(settings)
        await ensure_indexes(db, embedding_dimension=settings.embedding_dimension)
        recovered = await JobRepository(db).recover_stuck_jobs(
            db, stale_after_seconds=settings.eval_stale_heartbeat_seconds
        )
        if recovered:
            logger.warning("Recovered stuck background jobs on startup", extra={"count": recovered})
        logger.info("Application startup complete", extra={"env": settings.env})
    except Exception as exc:
        logger.error("Failed to connect to MongoDB on startup", extra={"error": type(exc).__name__})
        raise
    yield
    await close_db()
    logger.info("Application shutdown complete")


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    is_prod = cfg.env == "production"

    app = FastAPI(
        title=cfg.app_name,
        version="0.1.0",
        docs_url=None if is_prod else "/docs",
        redoc_url=None if is_prod else "/redoc",
        openapi_url=None if is_prod else "/openapi.json",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    limiter.enabled = cfg.rate_limit_enabled
    app.state.limiter = limiter

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-CSRF-Token", "X-Request-ID"],
    )

    @app.middleware("http")
    async def request_context_and_security_headers(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        token = request_id_var.set(req_id)
        if request.url.path == "/api/v1/auth/login" and request.method == "POST":
            try:
                raw = await request.body()
                parsed = json.loads(raw)
                if isinstance(parsed, dict) and isinstance(parsed.get("email"), str):
                    request.state.login_email = parsed["email"].strip().lower()
            except Exception:
                pass
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)

        response.headers["X-Request-ID"] = req_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"
        if is_prod:
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        return response

    app.add_exception_handler(RateLimitExceeded, rate_limit_exceeded_handler)  # type: ignore[arg-type]
    app.add_exception_handler(AppError, app_error_handler)  # type: ignore[arg-type]
    app.add_exception_handler(HTTPException, http_exception_handler)  # type: ignore[arg-type]
    app.add_exception_handler(RequestValidationError, validation_exception_handler)  # type: ignore[arg-type]
    app.add_exception_handler(Exception, unhandled_exception_handler)

    app.include_router(api_router)
    return app


app = create_app()

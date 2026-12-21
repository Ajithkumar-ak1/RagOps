from fastapi import Request, status
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.core.logging import request_id_var


def get_ip_key(request: Request) -> str:
    return get_remote_address(request) or "unknown"


def get_user_or_ip_key(request: Request) -> str:
    user_id = getattr(request.state, "user_id", None)
    if user_id:
        return f"user:{user_id}"
    return f"ip:{get_ip_key(request)}"


def get_login_key(request: Request) -> str:
    ip = get_ip_key(request)
    email = getattr(request.state, "login_email", "")
    return f"login:{ip}:{email}"


limiter = Limiter(key_func=get_ip_key)


async def rate_limit_exceeded_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    retry_after = "60"
    headers = {"Retry-After": retry_after}
    return JSONResponse(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        content={
            "error": {
                "code": "rate_limit_exceeded",
                "message": f"Rate limit exceeded: {exc.detail}",
                "request_id": request_id_var.get() or "unknown",
            }
        },
        headers=headers,
    )

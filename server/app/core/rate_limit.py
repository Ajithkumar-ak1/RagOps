import ipaddress

from fastapi import Request, status
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.core.logging import request_id_var

_DEFAULT_TRUSTED_PROXIES = ("127.0.0.1", "::1", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")


def _is_trusted_proxy(ip_str: str, trusted_proxies: list[str] | tuple[str, ...]) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    for entry in trusted_proxies:
        try:
            if "/" in entry:
                if addr in ipaddress.ip_network(entry, strict=False):
                    return True
            elif addr == ipaddress.ip_address(entry):
                return True
        except ValueError:
            continue
    return False


def get_client_ip(request: Request) -> str:
    peer = get_remote_address(request) or "unknown"
    app = request.scope.get("app")
    settings = getattr(getattr(app, "state", None), "settings", None) if app is not None else None
    trusted = settings.trusted_proxies if settings is not None else _DEFAULT_TRUSTED_PROXIES

    xff = request.headers.get("x-forwarded-for")
    if xff and _is_trusted_proxy(peer, trusted):
        # Walk right-to-left skipping trusted proxies to resist XFF spoofing
        hops = [part.strip() for part in xff.split(",") if part.strip()]
        for hop in reversed(hops):
            if not _is_trusted_proxy(hop, trusted):
                return hop
        if hops:
            return hops[0]
    return peer


def get_ip_key(request: Request) -> str:
    return get_client_ip(request)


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

import hmac

from fastapi import Request

from app.core.exceptions import ForbiddenError

CSRF_COOKIE_NAME = "csrf_token"
CSRF_HEADER_NAME = "X-CSRF-Token"


def verify_csrf(request: Request) -> None:
    cookie_token = request.cookies.get(CSRF_COOKIE_NAME)
    header_token = request.headers.get(CSRF_HEADER_NAME)
    if not cookie_token or not header_token:
        raise ForbiddenError("Missing CSRF token")
    if not hmac.compare_digest(cookie_token, header_token):
        raise ForbiddenError("Invalid CSRF token")

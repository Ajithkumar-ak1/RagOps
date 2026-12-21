from typing import Any

from fastapi import APIRouter, Depends, Request, Response, status
from pymongo.asynchronous.database import AsyncDatabase

from app.api.deps import UserContext, get_app_settings, get_current_user, get_database
from app.core.config import Settings
from app.core.csrf import CSRF_COOKIE_NAME, verify_csrf
from app.core.rate_limit import get_ip_key, get_login_key, limiter
from app.core.security import generate_csrf_token
from app.repositories.user_repo import UserRepository
from app.schemas.auth import (
    LoginRequest,
    RegisterRequest,
    TokenResponse,
    UpdateMeRequest,
    UserResponse,
)
from app.services.auth_service import AuthService

router = APIRouter(prefix="/auth", tags=["auth"])

REFRESH_COOKIE_NAME = "refresh_token"
REFRESH_COOKIE_PATH = "/api/v1/auth"


def _set_auth_cookies(response: Response, refresh_token: str, settings: Settings) -> None:
    response.set_cookie(
        key=REFRESH_COOKIE_NAME,
        value=refresh_token,
        httponly=True,
        secure=settings.cookie_secure,
        samesite="lax",
        path=REFRESH_COOKIE_PATH,
        max_age=settings.refresh_token_expire_days * 86400,
    )
    response.set_cookie(
        key=CSRF_COOKIE_NAME,
        value=generate_csrf_token(),
        httponly=False,
        secure=settings.cookie_secure,
        samesite="lax",
        path="/",
        max_age=settings.refresh_token_expire_days * 86400,
    )


def _clear_auth_cookies(response: Response, settings: Settings) -> None:
    response.delete_cookie(
        key=REFRESH_COOKIE_NAME,
        path=REFRESH_COOKIE_PATH,
        secure=settings.cookie_secure,
        samesite="lax",
    )
    response.delete_cookie(
        key=CSRF_COOKIE_NAME,
        path="/",
        secure=settings.cookie_secure,
        samesite="lax",
    )


def _client_meta(request: Request) -> tuple[str, str]:
    ua = request.headers.get("user-agent", "")
    ip = request.client.host if request.client else "unknown"
    return ua, ip


@router.post("/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
@limiter.limit("3/minute", key_func=get_ip_key)
async def register(
    request: Request,
    response: Response,
    body: RegisterRequest,
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
) -> TokenResponse:
    ua, ip = _client_meta(request)
    svc = AuthService(UserRepository(db), settings)
    token_resp, raw_refresh = await svc.register(
        name=body.name,
        email=body.email,
        password=body.password,
        user_agent=ua,
        ip=ip,
    )
    _set_auth_cookies(response, raw_refresh, settings)
    return token_resp


@router.post("/login", response_model=TokenResponse)
@limiter.limit("5/minute", key_func=get_login_key)
async def login(
    request: Request,
    response: Response,
    body: LoginRequest,
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
) -> TokenResponse:
    ua, ip = _client_meta(request)
    svc = AuthService(UserRepository(db), settings)
    token_resp, raw_refresh = await svc.login(
        email=body.email,
        password=body.password,
        user_agent=ua,
        ip=ip,
    )
    _set_auth_cookies(response, raw_refresh, settings)
    return token_resp


@router.post("/refresh", response_model=TokenResponse)
@limiter.limit("20/minute", key_func=get_ip_key)
async def refresh(
    request: Request,
    response: Response,
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
) -> TokenResponse:
    verify_csrf(request)
    ua, ip = _client_meta(request)
    raw_refresh = request.cookies.get(REFRESH_COOKIE_NAME)
    svc = AuthService(UserRepository(db), settings)
    token_resp, new_raw_refresh = await svc.refresh(
        raw_refresh_token=raw_refresh,
        user_agent=ua,
        ip=ip,
    )
    _set_auth_cookies(response, new_raw_refresh, settings)
    return token_resp


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
async def logout(
    request: Request,
    response: Response,
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
) -> None:
    verify_csrf(request)
    raw_refresh = request.cookies.get(REFRESH_COOKIE_NAME)
    svc = AuthService(UserRepository(db), settings)
    await svc.logout(raw_refresh)
    _clear_auth_cookies(response, settings)


@router.get("/me", response_model=UserResponse)
async def get_me(
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
) -> UserResponse:
    svc = AuthService(UserRepository(db), settings)
    return await svc.get_me(current_user.id)


@router.patch("/me", response_model=UserResponse)
async def update_me(
    body: UpdateMeRequest,
    current_user: UserContext = Depends(get_current_user),
    db: AsyncDatabase[Any] = Depends(get_database),
    settings: Settings = Depends(get_app_settings),
) -> UserResponse:
    svc = AuthService(UserRepository(db), settings)
    return await svc.update_me(current_user.id, name=body.name, email=body.email)

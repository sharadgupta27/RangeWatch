"""Accounts (`SDM_AUTH_MODE=password`): register, confirm e-mail, sign in/out, reset password.

Answers never reveal whether an address has an account when e-mail is configured: registration
and "forgot password" always give the same reply and the rest happens by e-mail. Without SMTP
nothing can be confirmed by e-mail, so new accounts work immediately and the operator creates
reset links (`python -m src.api.accounts_cli reset-link <e-mail>`).
"""

from __future__ import annotations

import ipaddress
import logging
from datetime import timedelta
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, Response, status

from src.api.auth import (
    CurrentUser,
    User,
    clear_session_cookie,
    me_out,
    session_cookie_name,
    set_session_cookie,
)
from src.api.deps import accounts_dep, settings_dep
from src.api.passwords import (
    PASSWORD_MIN_LENGTH,
    HashingBusyError,
    hash_password,
    needs_rehash,
    password_problem,
    verify_password,
)
from src.api.schemas import (
    AuthConfigOut,
    ForgotPasswordIn,
    LoginIn,
    MeOut,
    PasswordChangeIn,
    RegisterIn,
    RegisterOut,
    ResetPasswordIn,
    VerifyEmailIn,
)
from src.config import Settings
from src.connectors.mailer import email_enabled, send_email
from src.persistence.account_store import Account, AccountStore, normalize_email

log = logging.getLogger(__name__)


def no_store(response: Response) -> None:
    response.headers["Cache-Control"] = "no-store"


router = APIRouter(prefix="/auth", tags=["auth"], dependencies=[Depends(no_store)])
SettingsDep = Annotated[Settings, Depends(settings_dep)]
StoreDep = Annotated[AccountStore, Depends(accounts_dep)]

QUARTER_HOUR, HOUR = 15 * 60, 60 * 60
LOGIN_PER_ACCOUNT_AND_IP = 10  # per 15 min; cleared by a successful sign-in
LOGIN_PER_ACCOUNT = 100  # per hour, all addresses together (distributed guessing)
LOGIN_PER_IP = 100  # per 15 min
REGISTER_PER_IP = 30  # per hour
FORGOT_PER_IP = 30  # per hour
TOKEN_PER_IP = 30  # per 15 min
EMAILS_PER_ADDRESS = 3  # per hour and kind; further requests are silently dropped
VERIFY_TOKEN_TTL = timedelta(hours=24)

INVALID_LINK = "This link is invalid, expired or already used. Request a new one."


# ------------------------------------------------------------------ helpers
def password_mode(settings: SettingsDep) -> None:
    if settings.auth_mode != "password":
        raise HTTPException(status.HTTP_409_CONFLICT, "Password sign-in is not enabled")


PasswordMode = Depends(password_mode)


def client_ip(request: Request) -> str:
    """Caller address (the gateway overwrites X-Forwarded-For, so clients cannot choose it).
    IPv6 callers control a whole /64, which therefore counts as one."""
    host = request.client.host if request.client else "unknown"
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return host
    return str(ipaddress.ip_network(f"{ip}/64", strict=False)) if ip.version == 6 else host


def limit(store: AccountStore, name: str, key: str, maximum: int, window_s: int) -> None:
    if store.hit(name, key, window_s) > maximum:
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "Too many attempts. Please try again later.",
            headers={"Retry-After": str(window_s)},
        )


def _busy(exc: HashingBusyError) -> HTTPException:
    return HTTPException(
        status.HTTP_503_SERVICE_UNAVAILABLE, "The server is busy. Please try again."
    )


def new_hash(password: str, email: str) -> str:
    if problem := password_problem(password, email):
        raise HTTPException(422, problem)
    try:
        return hash_password(password)
    except HashingBusyError as exc:
        raise _busy(exc) from exc


def check_password(account: Account | None, password: str) -> bool:
    try:
        return verify_password(account.password_hash if account else None, password)
    except HashingBusyError as exc:
        raise _busy(exc) from exc


def start_session(
    request: Request, response: Response, store: AccountStore, account: Account, settings: Settings
) -> MeOut:
    """Always a fresh session id; the one the browser held before is ended."""
    if old := request.cookies.get(session_cookie_name(settings)):
        store.delete_session(old)
    store.purge_expired(timedelta(hours=settings.auth_session_idle_hours))
    ttl = timedelta(hours=settings.auth_session_hours)
    set_session_cookie(response, store.create_session(account.user_id, ttl), settings)
    return me_out(User(account.email, account.role, account.user_id), settings)


# ------------------------------------------------------------------ e-mails (background)
def account_link(settings: Settings, page: str, token: str) -> str:
    """Built from configuration, never from the Host header. The token is in the fragment, which
    browsers do not send to servers, so it stays out of access logs and Referer headers."""
    return f"{settings.app_public_url.rstrip('/')}/{page}#token={token}"


def _mail(
    store: AccountStore, settings: Settings, kind: str, to: str, subject: str, body: str
) -> None:
    try:
        send_email(to, subject, body, settings)
    except Exception as exc:  # the request was already answered; the body holds a secret
        log.error("Could not send the %s e-mail: %s", kind, type(exc).__name__)


def _may_mail(store: AccountStore, kind: str, email: str) -> bool:
    return store.hit(f"mail-{kind}", normalize_email(email), HOUR) <= EMAILS_PER_ADDRESS


def send_verification(store: AccountStore, settings: Settings, account: Account) -> None:
    if not _may_mail(store, "verify", account.email):
        return
    token = store.issue_token(account.user_id, "verify_email", VERIFY_TOKEN_TTL)
    _mail(
        store,
        settings,
        "verification",
        account.email,
        "Confirm your RangeWatch account",
        "Someone (hopefully you) created a RangeWatch account with this address.\n\n"
        "To finish, open this link and enter the password you chose:\n"
        f"{account_link(settings, 'verify-email', token)}\n\n"
        "The link works once and expires in 24 hours. If this was not you, ignore this e-mail.",
    )


def finish_registration(
    store: AccountStore, settings: Settings, email: str, password_hash: str
) -> None:
    account = store.create_account(email, password_hash, settings.auth_default_role)
    if account is None:
        existing = store.get_by_email(email)
        if existing is None or existing.disabled:
            return
        if existing.verified:
            if _may_mail(store, "exists", email):
                _mail(
                    store,
                    settings,
                    "existing-account",
                    existing.email,
                    "You already have a RangeWatch account",
                    "Someone tried to create a RangeWatch account with this address, but you "
                    "already have one. Sign in, or choose a new password, here:\n"
                    f"{settings.app_public_url.rstrip('/')}/forgot-password\n\n"
                    "If this was not you, ignore this e-mail. Nothing was changed.",
                )
            return
        store.replace_unverified_password(existing.user_id, password_hash)
        account = existing
    send_verification(store, settings, account)


def send_reset(store: AccountStore, settings: Settings, email: str) -> None:
    account = store.get_by_email(email)
    if account is None or account.disabled or not _may_mail(store, "reset", email):
        return
    minutes = settings.auth_reset_token_minutes
    token = store.issue_token(account.user_id, "reset_password", timedelta(minutes=minutes))
    _mail(
        store,
        settings,
        "password-reset",
        account.email,
        "Reset your RangeWatch password",
        "Use this link to choose a new password:\n"
        f"{account_link(settings, 'reset-password', token)}\n\n"
        f"The link works once and expires in {minutes} minutes. If you did not ask for this, "
        "ignore this e-mail. Your password stays the same.",
    )


def notify_password_changed(store: AccountStore, settings: Settings, email: str) -> None:
    if email_enabled(settings):
        _mail(
            store,
            settings,
            "password-changed",
            email,
            "Your RangeWatch password was changed",
            "The password of your RangeWatch account was changed and every other session was "
            "signed out. If this was not you, reset your password now:\n"
            f"{settings.app_public_url.rstrip('/')}/forgot-password",
        )


# ------------------------------------------------------------------ endpoints
@router.get("/config", response_model=AuthConfigOut, operation_id="getAuthConfig")
def auth_config(settings: SettingsDep) -> AuthConfigOut:
    """What the sign-in pages should offer (public)."""
    return AuthConfigOut(
        auth_mode=settings.auth_mode,
        registration_enabled=settings.auth_mode == "password"
        and settings.auth_registration_enabled,
        email_enabled=email_enabled(settings),
        password_min_length=PASSWORD_MIN_LENGTH,
    )


@router.get("/check", status_code=status.HTTP_204_NO_CONTENT, operation_id="checkSession")
def check(user: CurrentUser) -> None:
    """204 when signed in, else 401. The gateway asks this before serving map tiles."""


@router.post(
    "/register",
    response_model=RegisterOut,
    status_code=status.HTTP_202_ACCEPTED,
    operation_id="register",
    dependencies=[PasswordMode],
)
def register(
    body: RegisterIn,
    request: Request,
    background: BackgroundTasks,
    store: StoreDep,
    settings: SettingsDep,
) -> RegisterOut:
    """Create an account with the default role. With e-mail configured the reply is the same
    whether or not the address is already registered."""
    if not settings.auth_registration_enabled:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Registration is closed")
    limit(store, "register-ip", client_ip(request), REGISTER_PER_IP, HOUR)
    password_hash = new_hash(body.password, body.email)
    if email_enabled(settings):
        background.add_task(finish_registration, store, settings, body.email, password_hash)
        return RegisterOut(email_verification_required=True)
    if store.create_account(body.email, password_hash, settings.auth_default_role) is None:
        raise HTTPException(
            status.HTTP_409_CONFLICT, "An account with this e-mail address already exists"
        )
    return RegisterOut(email_verification_required=False)


@router.post(
    "/verify-email", response_model=MeOut, operation_id="verifyEmail", dependencies=[PasswordMode]
)
def verify_email(
    body: VerifyEmailIn,
    request: Request,
    response: Response,
    store: StoreDep,
    settings: SettingsDep,
) -> MeOut:
    """Confirm the address and sign in. The password is required so that an account someone else
    registered with your address cannot be activated by clicking the link."""
    limit(store, "token-ip", client_ip(request), TOKEN_PER_IP, QUARTER_HOUR)
    account = store.token_account(body.token, "verify_email")
    if account is None:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, INVALID_LINK)
    limit(store, "login-account", account.email, LOGIN_PER_ACCOUNT, HOUR)
    if not check_password(account, body.password):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Wrong password")
    if not store.complete_verification(body.token):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, INVALID_LINK)
    return start_session(request, response, store, account, settings)


@router.post("/login", response_model=MeOut, operation_id="login", dependencies=[PasswordMode])
def login(
    body: LoginIn,
    request: Request,
    response: Response,
    background: BackgroundTasks,
    store: StoreDep,
    settings: SettingsDep,
) -> MeOut:
    email, ip = normalize_email(body.email), client_ip(request)
    limit(store, "login-ip", ip, LOGIN_PER_IP, QUARTER_HOUR)
    limit(store, "login-account-ip", f"{email}|{ip}", LOGIN_PER_ACCOUNT_AND_IP, QUARTER_HOUR)
    limit(store, "login-account", email, LOGIN_PER_ACCOUNT, HOUR)
    account = store.get_by_email(email)
    if not check_password(account, body.password) or account is None or account.disabled:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Wrong e-mail address or password")
    if email_enabled(settings) and not account.verified:
        # Raising would drop the background task, so the mail goes out before the reply.
        send_verification(store, settings, account)
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            "Confirm your e-mail address first. Check your inbox for the link.",
        )
    store.clear_hits("login-account-ip", f"{email}|{ip}", QUARTER_HOUR)
    if needs_rehash(account.password_hash):
        background.add_task(
            store.rehash_password,
            account.user_id,
            account.password_hash,
            hash_password(body.password),
        )
    return start_session(request, response, store, account, settings)


@router.post(
    "/logout",
    status_code=status.HTTP_204_NO_CONTENT,
    operation_id="logout",
    dependencies=[PasswordMode],
)
def logout(request: Request, response: Response, store: StoreDep, settings: SettingsDep) -> None:
    if raw := request.cookies.get(session_cookie_name(settings)):
        store.delete_session(raw)
    clear_session_cookie(response, settings)


@router.post(
    "/forgot-password",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=None,
    operation_id="forgotPassword",
    dependencies=[PasswordMode],
)
def forgot_password(
    body: ForgotPasswordIn,
    request: Request,
    background: BackgroundTasks,
    store: StoreDep,
    settings: SettingsDep,
) -> None:
    """E-mail a reset link if the address has an account. The reply is always the same."""
    if not email_enabled(settings):
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "This server cannot send e-mail. Ask its administrator for a reset link.",
        )
    limit(store, "forgot-ip", client_ip(request), FORGOT_PER_IP, HOUR)
    background.add_task(send_reset, store, settings, body.email)


@router.post(
    "/reset-password",
    status_code=status.HTTP_204_NO_CONTENT,
    operation_id="resetPassword",
    dependencies=[PasswordMode],
)
def reset_password(
    body: ResetPasswordIn,
    request: Request,
    background: BackgroundTasks,
    store: StoreDep,
    settings: SettingsDep,
) -> None:
    """Set a new password with a reset link; ends every session of the account."""
    limit(store, "token-ip", client_ip(request), TOKEN_PER_IP, QUARTER_HOUR)
    account = store.token_account(body.token, "reset_password")
    if account is None:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, INVALID_LINK)
    # A rejected password must not use the link up: validate before consuming.
    if not store.complete_reset(body.token, new_hash(body.password, account.email)):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, INVALID_LINK)
    background.add_task(notify_password_changed, store, settings, account.email)


@router.post(
    "/change-password",
    response_model=MeOut,
    operation_id="changePassword",
    dependencies=[PasswordMode],
)
def change_password(
    body: PasswordChangeIn,
    user: CurrentUser,
    request: Request,
    response: Response,
    background: BackgroundTasks,
    store: StoreDep,
    settings: SettingsDep,
) -> MeOut:
    """Change the password while signed in; ends every other session."""
    limit(store, "change-account", user.name, LOGIN_PER_ACCOUNT_AND_IP, QUARTER_HOUR)
    account = store.get_by_email(user.name)
    if account is None or not check_password(account, body.current_password):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "The current password is wrong")
    store.change_password(account.user_id, new_hash(body.new_password, account.email))
    background.add_task(notify_password_changed, store, settings, account.email)
    return start_session(request, response, store, account, settings)

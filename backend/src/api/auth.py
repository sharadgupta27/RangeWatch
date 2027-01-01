"""Users and roles (U14): viewer < analyst < curator.

* viewer: read everything;
* analyst: run pipelines and projections, upload datasets, configure severity weights,
  study regions and alert subscriptions;
* curator: additionally confirm native-range polygons and annotate records (the expert
  review steps CLAUDE.md requires to stay in human hands).

`SDM_AUTH_MODE=password` (default): accounts of this service (`routers/accounts.py`). The
browser holds a random session id in an HttpOnly cookie; state-changing requests must come from
the dashboard's own origin.

`SDM_AUTH_MODE=header` delegates to an identity-aware proxy in front of the API: it
authenticates the user against the identity provider and passes the user name and groups in
trusted headers; groups map to roles via `SDM_AUTH_ROLE_GROUPS`. The proxy must strip these
headers from incoming client requests and the API must not be reachable around it.

`SDM_AUTH_MODE=none` is a single-user deployment in which every request acts as a curator.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from typing import Annotated
from urllib.parse import urlsplit

from fastapi import Depends, HTTPException, Request, Response, status

from src.api.deps import accounts_dep, settings_dep
from src.api.schemas import MeOut
from src.config import Settings
from src.domain import Role
from src.persistence.account_store import AccountStore

ROLE_ORDER: dict[str, int] = {"viewer": 0, "analyst": 1, "curator": 2}


@dataclass(frozen=True)
class User:
    name: str
    role: Role
    user_id: uuid.UUID | None = None  # accounts of this service only

    def can(self, role: Role) -> bool:
        return ROLE_ORDER[self.role] >= ROLE_ORDER[role]


def me_out(user: User, settings: Settings) -> MeOut:
    return MeOut(
        user=user.name,
        role=user.role,
        auth_mode=settings.auth_mode,
        permissions={"view": True, "run": user.can("analyst"), "curate": user.can("curator")},
    )


# ------------------------------------------------------------------ session cookie
def cookie_secure(settings: Settings) -> bool:
    return urlsplit(settings.app_public_url).scheme == "https"


def session_cookie_name(settings: Settings) -> str:
    # __Host-: browsers only accept it over HTTPS and never from a sibling subdomain.
    return "__Host-rw_session" if cookie_secure(settings) else "rw_session"


def set_session_cookie(response: Response, raw: str, settings: Settings) -> None:
    response.set_cookie(
        session_cookie_name(settings),
        raw,
        max_age=settings.auth_session_hours * 3600,
        path="/",
        secure=cookie_secure(settings),
        httponly=True,
        samesite="lax",
    )


def clear_session_cookie(response: Response, settings: Settings) -> None:
    response.delete_cookie(
        session_cookie_name(settings),
        path="/",
        secure=cookie_secure(settings),
        httponly=True,
        samesite="lax",
    )


# ------------------------------------------------------------------ cross-site requests
def _origin(url: str) -> str:
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}".lower()


def same_origin(request: Request, settings: Settings = Depends(settings_dep)) -> None:
    """Refuse state-changing requests that another site makes with the user's cookie (CSRF), in
    addition to SameSite=Lax. Clients that send neither header are not browsers."""
    if settings.auth_mode != "password" or request.method in ("GET", "HEAD", "OPTIONS"):
        return
    origin = request.headers.get("origin")
    if origin and _origin(origin) in {
        _origin(u) for u in (settings.app_public_url, *settings.cors_origins)
    }:
        return
    site = request.headers.get("sec-fetch-site")
    if site is not None:
        ok = site in ("same-origin", "none")
    else:
        ok = origin is None or urlsplit(origin).netloc == request.headers.get("host")
    if not ok:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Cross-site request refused")


# ------------------------------------------------------------------ current user
def current_user(
    request: Request,
    settings: Settings = Depends(settings_dep),
    accounts: AccountStore = Depends(accounts_dep),
) -> User:
    if settings.auth_mode == "none":
        return User("local", "curator")
    if settings.auth_mode == "password":
        raw = request.cookies.get(session_cookie_name(settings))
        idle = timedelta(hours=settings.auth_session_idle_hours)
        account = accounts.session_account(raw, idle) if raw else None
        if account is None:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Not signed in")
        return User(account.email, account.role, account.user_id)
    name = request.headers.get(settings.auth_user_header)
    if not name:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Not authenticated")
    groups = [
        g.strip()
        for g in request.headers.get(settings.auth_groups_header, "").replace(";", ",").split(",")
        if g.strip()
    ]
    role: Role = settings.auth_default_role
    for g in groups:
        mapped = settings.auth_role_groups.get(g)
        if mapped in ROLE_ORDER and ROLE_ORDER[mapped] > ROLE_ORDER[role]:
            role = mapped  # type: ignore[assignment]
    return User(name, role)


CurrentUser = Annotated[User, Depends(current_user)]
SignedIn = Depends(current_user)


def require_role(role: Role) -> Callable[[User], User]:
    def check(user: CurrentUser) -> User:
        if not user.can(role):
            raise HTTPException(
                status.HTTP_403_FORBIDDEN, f"This action needs the {role} role (you: {user.role})"
            )
        return user

    return check


Analyst = Depends(require_role("analyst"))
Curator = Depends(require_role("curator"))

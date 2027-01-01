"""Accounts (SDM_AUTH_MODE=password): access control, registration, sessions, password reset."""

from __future__ import annotations

import os
import re
from datetime import timedelta

import pytest
from fastapi.routing import iter_route_contexts
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select, update

from src.api import accounts_cli, deps
from src.api.main import create_app
from src.api.passwords import hash_password, password_problem, verify_password
from src.api.routers import accounts
from src.domain import utcnow
from src.persistence import account_store
from src.persistence.account_store import AccountStore
from src.persistence.repository import InMemoryRepository

EMAIL, PASSWORD = "ana@example.org", "correct horse battery"
NEW_PASSWORD = "purple tractor umbrella"
PUBLIC = {"/health", "/auth/config", "/auth/login", "/auth/register", "/auth/verify-email"} | {
    "/auth/forgot-password",
    "/auth/reset-password",
    "/auth/logout",
}


@pytest.fixture
def store(tmp_path):
    # SDM_TEST_POSTGRES_URL runs the same tests on a real (throwaway!) database with schema.sql.
    if url := os.environ.get("SDM_TEST_POSTGRES_URL"):
        s = AccountStore.from_url(url)
        with s.engine.begin() as c:
            for t in reversed(account_store.metadata.sorted_tables):
                c.execute(t.delete())
    else:
        s = AccountStore(create_engine(f"sqlite:///{tmp_path / 'accounts.db'}"))
        account_store.metadata.create_all(s.engine)
    yield s
    s.engine.dispose()


@pytest.fixture
def outbox(monkeypatch):
    # One endless rate-limit window: a test must not straddle a real window boundary.
    monkeypatch.setattr(accounts, "QUARTER_HOUR", 10**10)
    monkeypatch.setattr(accounts, "HOUR", 10**10)
    sent: list[tuple[str, str, str]] = []
    monkeypatch.setattr(
        accounts, "send_email", lambda to, subject, body, s: sent.append((to, subject, body))
    )
    return sent


@pytest.fixture
def make(settings, store, outbox):
    def _make(base_url="http://localhost:8080", **update_) -> TestClient:
        s = settings.model_copy(update={"auth_mode": "password", "cors_origins": [], **update_})
        app = create_app()
        app.dependency_overrides[deps.settings_dep] = lambda: s
        app.dependency_overrides[deps.accounts_dep] = lambda: store
        app.dependency_overrides[deps.repository_dep] = InMemoryRepository
        app.dependency_overrides[deps.queue_dep] = lambda: None
        app.dependency_overrides[deps.gbif_search_dep] = lambda: None
        app.dependency_overrides[deps.inat_search_dep] = lambda: None
        return TestClient(app, base_url=base_url)

    return _make


def creds(password=PASSWORD, email=EMAIL):
    return {"email": email, "password": password}


def signed_in(make, **kw) -> TestClient:
    c = make(**kw)
    c.post("/auth/register", json=creds())
    assert c.post("/auth/login", json=creds()).status_code == 200
    return c


def token_from(mail) -> str:
    return re.search(r"#token=(\S+)", mail[2]).group(1)


def expire(store, table):
    with store.engine.begin() as c:
        c.execute(update(table).values(expires_ts=utcnow() - timedelta(seconds=1)))


# ------------------------------------------------------------------ access control
def api_routes(app):
    for r in iter_route_contexts(app.routes):
        if r.path in ("/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc"):
            continue
        path = re.sub(r"\{\w*id\}", "00000000-0000-0000-0000-000000000000", r.path)
        path = re.sub(r"\{\w+\}", "1", path)
        for method in r.methods - {"HEAD", "OPTIONS"}:
            yield method, r.path, path


def test_every_route_needs_a_session_except_the_public_ones(make):
    c = make()
    routes = list(api_routes(c.app))
    assert len(routes) > 50
    seen_open = set()
    for method, template, path in routes:
        if template in PUBLIC:
            seen_open.add(template)
            continue
        assert c.request(method, path).status_code == 401, (method, template)
    assert seen_open == PUBLIC


def test_viewers_cannot_change_anything(make):
    c = signed_in(make)
    for method, template, path in api_routes(c.app):
        if method != "GET" and not template.startswith("/auth/"):
            assert c.request(method, path, json={}).status_code == 403, (method, template)
    # other people's addresses and webhook URLs
    assert c.get("/alerts/subscriptions").status_code == 403


# ------------------------------------------------------------------ registration and sign-in
def test_register_and_sign_in_without_email_server(make, store):
    c = make()
    r = c.post("/auth/register", json=creds(email="Ana@Example.org"))
    assert r.status_code == 202 and r.json() == {"email_verification_required": False}
    assert c.get("/me").status_code == 401  # registering does not sign in
    assert c.post("/auth/register", json=creds()).status_code == 409  # case-insensitive
    assert c.post("/auth/login", json=creds("wrong password 1")).status_code == 401
    r = c.post("/auth/login", json=creds())
    assert r.json()["user"] == EMAIL and r.json()["role"] == "viewer"
    cookie = r.headers["set-cookie"]
    assert "HttpOnly" in cookie and "SameSite=lax" in cookie and "Path=/" in cookie
    assert r.headers["cache-control"] == "no-store"
    assert c.get("/auth/check").status_code == 204
    # neither the password nor the session id is stored in clear
    with store.engine.connect() as conn:
        assert (
            conn.execute(select(account_store.users.c.password_hash))
            .scalar()
            .startswith("$argon2id$")
        )
        assert conn.execute(select(account_store.sessions.c.token_hash)).scalar() not in cookie


def test_cookie_is_secure_and_host_locked_on_https(make):
    c = make(base_url="https://rw.example.org", app_public_url="https://rw.example.org")
    c.post("/auth/register", json=creds())
    cookie = c.post("/auth/login", json=creds()).headers["set-cookie"]
    assert cookie.startswith("__Host-rw_session=") and "Secure" in cookie
    assert c.get("/me").status_code == 200


def test_registration_with_email_is_confirmed_and_does_not_reveal_accounts(make, outbox):
    c = make(smtp_host="mail")
    first = c.post("/auth/register", json=creds())
    assert first.json() == {"email_verification_required": True}
    assert c.post("/auth/login", json=creds()).status_code == 403  # not confirmed yet
    token = token_from(outbox[-1])
    # the mailbox owner did not choose this password: the link alone must not activate it
    bad = c.post("/auth/verify-email", json={"token": token, "password": "not my password"})
    assert bad.status_code == 400 and c.get("/me").status_code == 401
    ok = c.post("/auth/verify-email", json={"token": token, "password": PASSWORD})
    assert ok.status_code == 200 and c.get("/me").status_code == 200
    again = c.post("/auth/verify-email", json={"token": token, "password": PASSWORD})
    assert again.status_code == 400  # single use
    second = c.post("/auth/register", json=creds(NEW_PASSWORD))
    assert (second.status_code, second.json()) == (first.status_code, first.json())
    assert "already have" in outbox[-1][1]
    assert c.post("/auth/login", json=creds(NEW_PASSWORD)).status_code == 401


def test_registering_an_unconfirmed_address_again_replaces_the_password(make, outbox):
    c = make(smtp_host="mail")
    c.post("/auth/register", json=creds("squatter's password"))
    old = token_from(outbox[-1])
    c.post("/auth/register", json=creds())
    body = {"token": old, "password": "squatter's password"}
    assert c.post("/auth/verify-email", json=body).status_code == 400
    body = {"token": token_from(outbox[-1]), "password": PASSWORD}
    assert c.post("/auth/verify-email", json=body).status_code == 200


def test_registration_can_be_closed(make):
    c = make(auth_registration_enabled=False)
    assert c.get("/auth/config").json()["registration_enabled"] is False
    assert c.post("/auth/register", json=creds()).status_code == 403


def test_password_endpoints_are_off_in_other_modes(make):
    c = make(auth_mode="header")
    assert c.post("/auth/login", json=creds()).status_code == 409
    assert c.post("/auth/register", json=creds()).status_code == 409


@pytest.mark.parametrize(
    "password",
    [
        "short",
        "123456789012",
        "aaaaaaaaaaaaaa",
        "password1234",
        "qwertyuiop123",
        "ana@example.org1",
    ],
)
def test_weak_passwords_are_refused(make, password):
    assert password_problem(password, EMAIL)
    assert make().post("/auth/register", json=creds(password)).status_code == 422


def test_password_hashing():
    stored = hash_password(PASSWORD)
    assert password_problem(PASSWORD, EMAIL) is None
    assert verify_password(stored, PASSWORD) and not verify_password(stored, PASSWORD + "x")
    assert not verify_password(None, "no account has this password")
    assert not verify_password("!", "no account has this password")


# ------------------------------------------------------------------ sessions
def test_logout_ends_the_session_on_the_server(make):
    c = signed_in(make)
    stolen = dict(c.cookies)
    assert c.post("/auth/logout").status_code == 204
    assert not c.cookies
    assert make().get("/me", cookies=stolen).status_code == 401


def test_sign_in_issues_a_new_session_and_ends_the_old_one(make):
    c = signed_in(make)
    before = dict(c.cookies)
    c.post("/auth/login", json=creds())
    assert dict(c.cookies) != before
    assert make().get("/me", cookies=before).status_code == 401


def test_sessions_expire(make, store):
    c = signed_in(make)
    with store.engine.begin() as conn:
        conn.execute(
            update(account_store.sessions).values(last_seen_ts=utcnow() - timedelta(hours=25))
        )
    assert c.get("/me").status_code == 401  # idle
    c.post("/auth/login", json=creds())
    expire(store, account_store.sessions)
    assert c.get("/me").status_code == 401  # absolute


def test_cross_site_requests_are_refused(make):
    c = signed_in(make)
    for headers in (
        {"Origin": "https://evil.example"},
        {"Origin": "null"},
        {"Sec-Fetch-Site": "cross-site"},
        {"Sec-Fetch-Site": "same-site", "Origin": "http://localhost:9999"},
    ):
        assert c.post("/auth/logout", headers=headers).status_code == 403, headers
    assert c.get("/me").status_code == 200
    assert c.post("/auth/logout", headers={"Origin": "http://localhost:8080"}).status_code == 204


def test_repeated_failures_are_rate_limited(make):
    c = make()
    c.post("/auth/register", json=creds())
    for _ in range(accounts.LOGIN_PER_ACCOUNT_AND_IP):
        assert c.post("/auth/login", json=creds("wrong password 1")).status_code == 401
    r = c.post("/auth/login", json=creds())  # even with the right password
    assert r.status_code == 429 and int(r.headers["retry-after"]) > 0


# ------------------------------------------------------------------ password reset
def test_reset_password_by_email(make, store, outbox):
    c = make(smtp_host="mail")
    store.create_account(EMAIL, hash_password(PASSWORD), "viewer", verified=True)
    c.post("/auth/login", json=creds())
    unknown = c.post("/auth/forgot-password", json={"email": "nobody@example.org"})
    assert unknown.status_code == 202 and not outbox
    known = c.post("/auth/forgot-password", json={"email": EMAIL})
    assert (known.status_code, known.content) == (unknown.status_code, unknown.content)
    assert "http://localhost:8080/reset-password#token=" in outbox[-1][2]
    token = token_from(outbox[-1])
    weak = c.post("/auth/reset-password", json={"token": token, "password": "short"})
    assert weak.status_code == 422  # does not use the link up
    body = {"token": token, "password": NEW_PASSWORD}
    assert c.post("/auth/reset-password", json=body).status_code == 204
    assert "was changed" in outbox[-1][1]
    assert c.get("/me").status_code == 401  # existing sessions are ended
    assert c.post("/auth/reset-password", json=body).status_code == 400  # single use
    assert c.post("/auth/login", json=creds()).status_code == 401
    assert c.post("/auth/login", json=creds(NEW_PASSWORD)).status_code == 200


def test_reset_links_expire_and_are_replaced(make, store, outbox):
    c = make(smtp_host="mail")
    store.create_account(EMAIL, hash_password(PASSWORD), "viewer", verified=True)
    c.post("/auth/forgot-password", json={"email": EMAIL})
    c.post("/auth/forgot-password", json={"email": EMAIL})
    old, new = map(token_from, outbox)
    body = {"password": NEW_PASSWORD}
    assert c.post("/auth/reset-password", json={"token": old, **body}).status_code == 400
    expire(store, account_store.tokens)
    assert c.post("/auth/reset-password", json={"token": new, **body}).status_code == 400
    for _ in range(5):
        assert c.post("/auth/forgot-password", json={"email": EMAIL}).status_code == 202
    assert len(outbox) == accounts.EMAILS_PER_ADDRESS  # no mail bombing


def test_a_verification_token_cannot_reset_a_password(make, outbox):
    c = make(smtp_host="mail")
    c.post("/auth/register", json=creds())
    body = {"token": token_from(outbox[-1]), "password": NEW_PASSWORD}
    assert c.post("/auth/reset-password", json=body).status_code == 400


def test_forgot_password_without_email_server_says_so(make):
    assert make().post("/auth/forgot-password", json={"email": EMAIL}).status_code == 503


def test_change_password_ends_other_sessions(make):
    c = signed_in(make)
    other = make()
    other.post("/auth/login", json=creds())
    body = {"current_password": "wrong password 1", "new_password": NEW_PASSWORD}
    assert c.post("/auth/change-password", json=body).status_code == 400
    body["current_password"] = PASSWORD
    assert c.post("/auth/change-password", json=body).status_code == 200
    assert c.get("/me").status_code == 200
    assert other.get("/me").status_code == 401


# ------------------------------------------------------------------ operator commands
def test_operator_commands(make, store, settings, capsys):
    accounts_cli.run(["create", "boss@example.org", "--role", "curator"], store, settings)
    token = re.search(r"#token=(\S+)", capsys.readouterr().out).group(1)
    c = make()
    c.post("/auth/reset-password", json={"token": token, "password": PASSWORD})
    login = creds(email="boss@example.org")
    assert c.post("/auth/login", json=login).json()["permissions"]["curate"] is True

    accounts_cli.run(["set-role", "boss@example.org", "viewer"], store, settings)
    assert c.get("/me").json()["role"] == "viewer"  # effective in the running session
    accounts_cli.run(["disable", "boss@example.org"], store, settings)
    assert c.get("/me").status_code == 401
    assert c.post("/auth/login", json=login).status_code == 401
    with pytest.raises(SystemExit):
        accounts_cli.run(["reset-link", "boss@example.org"], store, settings)

    c.post("/auth/register", json=creds())
    with pytest.raises(SystemExit, match="never confirmed"):
        accounts_cli.run(["set-role", EMAIL, "curator"], store, settings)
    accounts_cli.run(["set-role", EMAIL, "curator", "--allow-unverified"], store, settings)
    accounts_cli.run(["list"], store, settings)
    assert "curator\tunverified" in capsys.readouterr().out

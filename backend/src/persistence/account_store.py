"""Accounts, sessions, one-time tokens and rate limits (`SDM_AUTH_MODE=password`).

Session cookies and e-mailed tokens are random 256-bit values; only their SHA-256 is stored, so
a leaked database does not give access. Passwords arrive here already hashed (argon2id, see
`src.api.passwords`). The tables are created by `db/schema.sql`; the definitions below are used
to build queries (and the schema in tests).
"""

from __future__ import annotations

import hashlib
import secrets
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Literal

from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    Connection,
    DateTime,
    Engine,
    ForeignKey,
    Integer,
    MetaData,
    Table,
    Text,
    Uuid,
    create_engine,
    delete,
    insert,
    select,
    text,
    update,
)
from sqlalchemy.exc import IntegrityError

from src.domain import Role, utcnow

TokenPurpose = Literal["verify_email", "reset_password"]
# A session's last-seen time is written at most this often, not on every tile request.
SESSION_TOUCH_INTERVAL = timedelta(minutes=5)

metadata = MetaData()
users = Table(
    "users",
    metadata,
    Column("user_id", Uuid, primary_key=True),
    Column("email", Text, nullable=False, unique=True),
    Column("password_hash", Text, nullable=False),
    Column("role", Text, nullable=False),
    Column("disabled", Boolean, nullable=False),
    Column("email_verified_ts", DateTime(timezone=True)),
    Column("created_ts", DateTime(timezone=True), nullable=False),
    Column("updated_ts", DateTime(timezone=True), nullable=False),
)
sessions = Table(
    "user_sessions",
    metadata,
    Column("token_hash", Text, primary_key=True),
    Column("user_id", Uuid, ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False),
    Column("created_ts", DateTime(timezone=True), nullable=False),
    Column("last_seen_ts", DateTime(timezone=True), nullable=False),
    Column("expires_ts", DateTime(timezone=True), nullable=False),
)
tokens = Table(
    "user_tokens",
    metadata,
    Column("token_hash", Text, primary_key=True),
    Column("user_id", Uuid, ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False),
    Column("purpose", Text, nullable=False),
    Column("expires_ts", DateTime(timezone=True), nullable=False),
)
rate_limits = Table(
    "auth_rate_limits",
    metadata,
    Column("bucket", Text, primary_key=True),
    Column("hits", Integer, nullable=False),
    Column("expires_epoch", BigInteger, nullable=False),
)


@dataclass(frozen=True)
class Account:
    user_id: uuid.UUID
    email: str
    password_hash: str
    role: Role
    disabled: bool
    email_verified_ts: datetime | None
    created_ts: datetime

    @property
    def verified(self) -> bool:
        return self.email_verified_ts is not None


_ACCOUNT_COLS = [users.c[f] for f in Account.__dataclass_fields__]


def normalize_email(email: str) -> str:
    return email.strip().lower()


def hash_token(raw: str) -> str:
    return hashlib.sha256(raw.encode()).hexdigest()


def _account(row: Any) -> Account | None:
    return Account(**row._mapping) if row is not None else None


class AccountStore:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    @classmethod
    def from_url(cls, url: str) -> AccountStore:
        return cls(create_engine(url, pool_pre_ping=True))

    # ------------------------------------------------------------ accounts
    def create_account(
        self, email: str, password_hash: str, role: Role, verified: bool = False
    ) -> Account | None:
        """The new account, or None when the address is already registered."""
        now = utcnow()
        try:
            with self.engine.begin() as c:
                c.execute(
                    insert(users).values(
                        user_id=uuid.uuid4(),
                        email=normalize_email(email),
                        password_hash=password_hash,
                        role=role,
                        disabled=False,
                        email_verified_ts=now if verified else None,
                        created_ts=now,
                        updated_ts=now,
                    )
                )
        except IntegrityError:
            return None
        return self.get_by_email(email)

    def get_by_email(self, email: str) -> Account | None:
        q = select(*_ACCOUNT_COLS).where(users.c.email == normalize_email(email))
        with self.engine.connect() as c:
            return _account(c.execute(q).first())

    def list_accounts(self) -> list[Account]:
        with self.engine.connect() as c:
            rows = c.execute(select(*_ACCOUNT_COLS).order_by(users.c.email))
            return [Account(**r._mapping) for r in rows]

    def set_role(self, user_id: uuid.UUID, role: Role) -> None:
        with self.engine.begin() as c:
            self._update_user(c, user_id, role=role)

    def set_disabled(self, user_id: uuid.UUID, disabled: bool) -> None:
        with self.engine.begin() as c:
            self._update_user(c, user_id, disabled=disabled)
            if disabled:
                self._revoke(c, user_id)

    def rehash_password(self, user_id: uuid.UUID, old_hash: str, new_hash: str) -> None:
        """Store the same password under newer hash parameters (no-op if it changed since)."""
        with self.engine.begin() as c:
            c.execute(
                update(users)
                .where(users.c.user_id == user_id, users.c.password_hash == old_hash)
                .values(password_hash=new_hash)
            )

    def replace_unverified_password(self, user_id: uuid.UUID, password_hash: str) -> None:
        """Someone registers an address that was never confirmed: the latest attempt counts."""
        with self.engine.begin() as c:
            c.execute(
                update(users)
                .where(users.c.user_id == user_id, users.c.email_verified_ts.is_(None))
                .values(password_hash=password_hash, updated_ts=utcnow())
            )

    def change_password(self, user_id: uuid.UUID, password_hash: str) -> None:
        """Set a new password and sign the account out everywhere."""
        with self.engine.begin() as c:
            self._update_user(c, user_id, password_hash=password_hash)
            self._revoke(c, user_id)

    @staticmethod
    def _update_user(c: Connection, user_id: uuid.UUID, **values: Any) -> None:
        c.execute(
            update(users).where(users.c.user_id == user_id).values(**values, updated_ts=utcnow())
        )

    @staticmethod
    def _revoke(c: Connection, user_id: uuid.UUID) -> None:
        c.execute(delete(sessions).where(sessions.c.user_id == user_id))
        c.execute(delete(tokens).where(tokens.c.user_id == user_id))

    # ------------------------------------------------------------ one-time tokens
    def issue_token(self, user_id: uuid.UUID, purpose: TokenPurpose, ttl: timedelta) -> str:
        """A new token; earlier ones for the same purpose stop working."""
        raw = secrets.token_urlsafe(32)
        with self.engine.begin() as c:
            c.execute(
                delete(tokens).where(tokens.c.user_id == user_id, tokens.c.purpose == purpose)
            )
            c.execute(
                insert(tokens).values(
                    token_hash=hash_token(raw),
                    user_id=user_id,
                    purpose=purpose,
                    expires_ts=utcnow() + ttl,
                )
            )
        return raw

    def token_account(self, raw: str, purpose: TokenPurpose) -> Account | None:
        """The account a valid token belongs to, without using the token up."""
        q = (
            select(*_ACCOUNT_COLS)
            .join(tokens, tokens.c.user_id == users.c.user_id)
            .where(
                tokens.c.token_hash == hash_token(raw),
                tokens.c.purpose == purpose,
                tokens.c.expires_ts > utcnow(),
                users.c.disabled.is_(False),
            )
        )
        with self.engine.connect() as c:
            return _account(c.execute(q).first())

    @staticmethod
    def _consume(c: Connection, raw: str, purpose: TokenPurpose) -> uuid.UUID | None:
        # DELETE … RETURNING: two concurrent requests cannot both use one token.
        return c.execute(
            delete(tokens)
            .where(
                tokens.c.token_hash == hash_token(raw),
                tokens.c.purpose == purpose,
                tokens.c.expires_ts > utcnow(),
            )
            .returning(tokens.c.user_id)
        ).scalar_one_or_none()

    def complete_verification(self, raw: str) -> bool:
        with self.engine.begin() as c:
            user_id = self._consume(c, raw, "verify_email")
            if user_id is None:
                return False
            self._update_user(c, user_id, email_verified_ts=utcnow())
        return True

    def complete_reset(self, raw: str, password_hash: str) -> bool:
        """Set the password and end every session. The link proves control of the mailbox (or
        was handed over by the operator), so the address counts as confirmed."""
        with self.engine.begin() as c:
            user_id = self._consume(c, raw, "reset_password")
            if user_id is None:
                return False
            self._update_user(c, user_id, password_hash=password_hash, email_verified_ts=utcnow())
            self._revoke(c, user_id)
        return True

    # ------------------------------------------------------------ sessions
    def create_session(self, user_id: uuid.UUID, ttl: timedelta) -> str:
        raw = secrets.token_urlsafe(32)
        now = utcnow()
        with self.engine.begin() as c:
            c.execute(
                insert(sessions).values(
                    token_hash=hash_token(raw),
                    user_id=user_id,
                    created_ts=now,
                    last_seen_ts=now,
                    expires_ts=now + ttl,
                )
            )
        return raw

    def session_account(self, raw: str, idle: timedelta) -> Account | None:
        """The enabled account behind an unexpired session. The role is read from the account
        each time, so role changes and disabling take effect immediately."""
        now, h = utcnow(), hash_token(raw)
        q = (
            select(*_ACCOUNT_COLS)
            .add_columns((sessions.c.last_seen_ts < now - SESSION_TOUCH_INTERVAL).label("touch"))
            .join(sessions, sessions.c.user_id == users.c.user_id)
            .where(
                sessions.c.token_hash == h,
                sessions.c.expires_ts > now,
                sessions.c.last_seen_ts > now - idle,
                users.c.disabled.is_(False),
            )
        )
        with self.engine.connect() as c:
            row = c.execute(q).first()
        if row is None:
            return None
        values = dict(row._mapping)
        if values.pop("touch"):
            with self.engine.begin() as c:
                c.execute(
                    update(sessions).where(sessions.c.token_hash == h).values(last_seen_ts=now)
                )
        return Account(**values)

    def delete_session(self, raw: str) -> None:
        with self.engine.begin() as c:
            c.execute(delete(sessions).where(sessions.c.token_hash == hash_token(raw)))

    # ------------------------------------------------------------ rate limits
    def hit(self, name: str, key: str, window_s: int) -> int:
        """Count one attempt in the current fixed window; returns the attempts so far. Kept in
        the database so that all API replicas share the limits."""
        epoch = int(utcnow().timestamp())
        with self.engine.begin() as c:
            return c.execute(
                text(
                    "INSERT INTO auth_rate_limits (bucket, hits, expires_epoch) "
                    "VALUES (:b, 1, :e) ON CONFLICT (bucket) "
                    "DO UPDATE SET hits = auth_rate_limits.hits + 1 RETURNING hits"
                ),
                {"b": self._bucket(name, key, epoch, window_s), "e": epoch + window_s},
            ).scalar_one()

    def clear_hits(self, name: str, key: str, window_s: int) -> None:
        bucket = self._bucket(name, key, int(utcnow().timestamp()), window_s)
        with self.engine.begin() as c:
            c.execute(delete(rate_limits).where(rate_limits.c.bucket == bucket))

    @staticmethod
    def _bucket(name: str, key: str, epoch: int, window_s: int) -> str:
        # Hashed: the table should not become a list of attempted addresses.
        return f"{name}:{epoch // window_s}:{hash_token(key)}"

    def purge_expired(self, idle: timedelta) -> None:
        now = utcnow()
        with self.engine.begin() as c:
            c.execute(
                delete(sessions).where(
                    (sessions.c.expires_ts <= now) | (sessions.c.last_seen_ts <= now - idle)
                )
            )
            c.execute(delete(tokens).where(tokens.c.expires_ts <= now))
            c.execute(delete(rate_limits).where(rate_limits.c.expires_epoch < now.timestamp()))

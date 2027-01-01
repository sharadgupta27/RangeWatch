"""Password policy and hashing (argon2id)."""

from __future__ import annotations

import threading
import unicodedata

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

PASSWORD_MIN_LENGTH = 12
PASSWORD_MAX_LENGTH = 128
# Never verifies: accounts created by the operator until the owner sets a password.
UNUSABLE_HASH = "!"

# Above the OWASP minimum (19 MiB, t=2, p=1).
_hasher = PasswordHasher(time_cost=3, memory_cost=32 * 1024, parallelism=1)
_DUMMY_HASH = _hasher.hash("no account has this password")
# Hashing is deliberately expensive: cap how many run at once so that a burst of sign-in
# requests cannot exhaust the API's memory and worker threads.
_slots = threading.BoundedSemaphore(4)
_SLOT_TIMEOUT_S = 5.0

# Predictable passwords that are long enough to pass the length rule.
_COMMON = (
    "password",
    "passw0rd",
    "qwerty",
    "letmein",
    "welcome",
    "iloveyou",
    "administrator",
    "changeme",
    "rangewatch",
)
_SEQUENCES = ("01234567890123456789", "abcdefghijklmnopqrstuvwxyz", "qwertyuiopasdfghjklzxcvbnm")


class HashingBusyError(RuntimeError):
    pass


def _normalize(password: str) -> str:
    # The same characters typed on different systems must give the same bytes.
    return unicodedata.normalize("NFKC", password)


def _without_runs(text: str) -> str:
    """Drop keyboard, alphabet and digit runs of four or more characters."""
    out, i = "", 0
    while i < len(text):
        n = 4
        while i + n <= len(text) and any(
            text[i : i + n] in s or text[i : i + n] in s[::-1] for s in _SEQUENCES
        ):
            n += 1
        if n > 4:
            i += n - 1
        else:
            out += text[i]
            i += 1
    return out


def password_problem(password: str, email: str) -> str | None:
    """Why a new password is not acceptable, or None. Length and predictability only: forced
    character classes make passwords worse (NIST SP 800-63B)."""
    pw = _normalize(password).lower()
    if len(pw) < PASSWORD_MIN_LENGTH:
        return f"Use at least {PASSWORD_MIN_LENGTH} characters"
    rest = pw
    for word in (*_COMMON, email.lower(), email.lower().split("@")[0]):
        if len(word) >= 4:
            rest = rest.replace(word, "")
    rest = _without_runs(rest)
    if len(set(pw)) < 5 or len(rest) < 6:
        return "This password is too easy to guess; try several unrelated words"
    return None


class _Slot:
    def __enter__(self) -> None:
        if not _slots.acquire(timeout=_SLOT_TIMEOUT_S):
            raise HashingBusyError

    def __exit__(self, *exc: object) -> None:
        _slots.release()


def hash_password(password: str) -> str:
    with _Slot():
        return _hasher.hash(_normalize(password))


def verify_password(stored: str | None, password: str) -> bool:
    """Check a password. Without a usable hash the same work is done against a dummy, so the
    response time does not reveal whether an account exists."""
    usable = stored is not None and stored != UNUSABLE_HASH
    with _Slot():
        try:
            ok = _hasher.verify(stored if usable else _DUMMY_HASH, _normalize(password))
        except (VerificationError, InvalidHashError):
            return False
    return ok and usable


def needs_rehash(stored: str) -> bool:
    return _hasher.check_needs_rehash(stored)

"""Operator commands for accounts (`SDM_AUTH_MODE=password`). Needs shell access to the server.

    python -m src.api.accounts_cli create you@example.org --role curator
    python -m src.api.accounts_cli reset-link someone@example.org
    python -m src.api.accounts_cli set-role someone@example.org analyst
    python -m src.api.accounts_cli disable|enable someone@example.org
    python -m src.api.accounts_cli list

`create` and `reset-link` print a one-time link with which the owner sets the password; send it
over a private channel. Passwords are never typed on the command line.
"""

from __future__ import annotations

import argparse
from datetime import timedelta

from email_validator import EmailNotValidError, validate_email

from src.api.deps import accounts_dep
from src.api.passwords import UNUSABLE_HASH
from src.api.routers.accounts import account_link
from src.config import Settings, get_settings
from src.persistence.account_store import Account, AccountStore

ROLES = ("viewer", "analyst", "curator")


def _find(store: AccountStore, email: str) -> Account:
    account = store.get_by_email(email)
    if account is None:
        raise SystemExit(f"No account for {email}")
    return account


def _print_link(store: AccountStore, settings: Settings, account: Account, hours: int) -> None:
    token = store.issue_token(account.user_id, "reset_password", timedelta(hours=hours))
    print(f"One-time link for {account.email} (expires in {hours} h):")
    print(account_link(settings, "reset-password", token))


def run(argv: list[str] | None, store: AccountStore, settings: Settings) -> None:
    parser = argparse.ArgumentParser(prog="accounts_cli", description="Manage accounts")
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("create", help="create an account and print a set-password link")
    create.add_argument("email")
    create.add_argument("--role", choices=ROLES, default="viewer")
    create.add_argument("--hours", type=int, default=24)
    link = sub.add_parser("reset-link", help="print a one-time password-reset link")
    link.add_argument("email")
    link.add_argument("--hours", type=int, default=24)
    role = sub.add_parser("set-role", help="change an account's role")
    role.add_argument("email")
    role.add_argument("role", choices=ROLES)
    role.add_argument(
        "--allow-unverified",
        action="store_true",
        help="the address was never confirmed, but you know who registered it",
    )
    for name in ("disable", "enable"):
        sub.add_parser(name, help=f"{name} an account").add_argument("email")
    sub.add_parser("list", help="list accounts")
    args = parser.parse_args(argv)

    if args.command == "list":
        for a in store.list_accounts():
            flags = ", ".join(
                f for f, on in (("disabled", a.disabled), ("unverified", not a.verified)) if on
            )
            print(f"{a.email}\t{a.role}\t{flags or 'ok'}\t{a.created_ts:%Y-%m-%d}")
    elif args.command == "create":
        try:
            email = validate_email(args.email, check_deliverability=False).normalized
        except EmailNotValidError as exc:
            raise SystemExit(str(exc)) from exc
        account = store.create_account(email, UNUSABLE_HASH, args.role)
        if account is None:
            raise SystemExit(f"{email} already has an account (use set-role or reset-link)")
        _print_link(store, settings, account, args.hours)
    elif args.command == "reset-link":
        account = _find(store, args.email)
        if account.disabled:
            raise SystemExit("The account is disabled")
        _print_link(store, settings, account, args.hours)
    elif args.command == "set-role":
        account = _find(store, args.email)
        if not account.verified and args.role != "viewer" and not args.allow_unverified:
            raise SystemExit(
                f"{account.email} was never confirmed, so anyone could have registered it. "
                "Repeat with --allow-unverified if you know this is the right person."
            )
        store.set_role(account.user_id, args.role)
        print(f"{account.email} is now {args.role}")
    else:
        account = _find(store, args.email)
        store.set_disabled(account.user_id, args.command == "disable")
        print(f"{account.email} {args.command}d")


def main() -> None:
    settings = get_settings()
    run(None, accounts_dep(), settings)


if __name__ == "__main__":
    main()

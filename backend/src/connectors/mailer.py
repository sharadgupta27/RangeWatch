"""Outgoing e-mail over SMTP (settings `SDM_SMTP_*`): alerts and account messages."""

from __future__ import annotations

import smtplib
import ssl
from email.message import EmailMessage

from src.config import Settings

SMTP_TIMEOUT_S = 10.0


def email_enabled(settings: Settings) -> bool:
    return bool(settings.smtp_host)


def send_email(to: str, subject: str, body: str, settings: Settings) -> None:
    if not settings.smtp_host:
        raise RuntimeError("e-mail delivery is not configured (SDM_SMTP_HOST)")
    msg = EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = settings.smtp_from, to, subject
    msg.set_content(body)
    with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=SMTP_TIMEOUT_S) as smtp:
        if settings.smtp_starttls:
            # Without an explicit context smtplib does not verify the server certificate, so
            # password-reset links could be read by an active attacker on the network.
            smtp.starttls(context=ssl.create_default_context())
        if settings.smtp_user and settings.smtp_password:
            smtp.login(settings.smtp_user, settings.smtp_password)
        smtp.send_message(msg)

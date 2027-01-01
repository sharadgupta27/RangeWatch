"""FastAPI application. Pure JSON/OpenAPI service — it knows nothing about UI rendering."""

from __future__ import annotations

import logging
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.auth import SignedIn, cookie_secure, same_origin
from src.api.routers import (
    accounts,
    alerts,
    annotations,
    bias,
    bulletin,
    datasets,
    exports,
    jobs,
    layers,
    lists,
    meta,
    models,
    species,
    validation,
)
from src.config import Settings, get_settings

log = logging.getLogger(__name__)


def warn_about_auth(settings: Settings) -> None:
    local = urlsplit(settings.app_public_url).hostname in ("localhost", "127.0.0.1", "::1")
    if settings.auth_mode == "none":
        log.warning("SDM_AUTH_MODE=none: anyone who can reach this API acts as a curator")
    elif settings.auth_mode == "password" and not cookie_secure(settings) and not local:
        log.warning(
            "SDM_APP_PUBLIC_URL is not https: passwords and session cookies cross the network "
            "unencrypted. Put the gateway behind TLS."
        )


def create_app() -> FastAPI:
    settings = get_settings()
    warn_about_auth(settings)
    app = FastAPI(
        title="RangeWatch API",
        version="0.1.0",
        description=(
            "Species-keyed MLOps service for MaxEnt species distribution models: incremental "
            "GBIF/iNaturalist ingestion, conditional retraining, model lineage, map-layer "
            "descriptors (titiler / pg_tileserv) and automated bulletins."
        ),
        dependencies=[Depends(same_origin)],
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Public: sign-in itself, /health (probes) and /me (answers 401). `meta` protects its other
    # routes one by one; everything below requires a signed-in user.
    app.include_router(meta.router)
    app.include_router(accounts.router)
    for r in (
        species.router,
        lists.router,
        bias.router,
        datasets.router,
        annotations.router,
        alerts.router,
        models.router,
        exports.router,
        layers.router,
        bulletin.router,
        jobs.router,
        validation.router,
    ):
        app.include_router(r, dependencies=[SignedIn])
    return app


logging.basicConfig(level=logging.INFO)
app = create_app()

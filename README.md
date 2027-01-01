# RangeWatch

**Living species distribution models, continuously updated from GBIF & iNaturalist.**

RangeWatch maps where a species lives, where it has already established outside its native
range, and where the climate could support it next, and keeps those models current as new
records arrive. Pick a species. Occurrences are pulled from GBIF (primary) and iNaturalist (supplementary), a
MaxEnt model (`elapid`) is trained on a versioned WorldClim bioclim stack with spatial block
cross-validation, and suitability, MESS extrapolation, range zones and a transparent severity
index are projected globally and published as map tiles and a PDF bulletin. Tracked species are
re-checked for new records and **retrained only when warranted**, with every model version
logged (MLflow + model-lineage table) for reproducibility.

The science is standard (MaxEnt + bioclim + MESS); the contribution is the MLOps layer —
persistence, incremental ingestion, conditional retraining, lineage, automated bulletins — and a
React frontend.

```
React SPA (TanStack Router/Query/Table/Form/Store, MapLibre + deck.gl, shadcn/ui)
   │  typed client generated from FastAPI's OpenAPI schema
   ▼
FastAPI ──► Celery (Redis) ──► Prefect flows: raw_occurrences → features → model → suitability_raster → bulletin
   │                                   │
   │                                   ├─ connectors: pygbif / pyinaturalist
   │                                   ├─ features: rasterio (versioned 19-band COG)
   │                                   ├─ modeling: elapid MaxEnt, spatial CV, MESS, severity
   │                                   └─ persistence: PostGIS · artifact volume · MLflow
   ▼
pg_tileserv (occurrence / native-range vector tiles) · titiler (suitability / MESS / zones COG tiles)
```

![Species page: observed occurrences next to the projected suitability](docs/images/02-species-maps.webp)

*Observed records (left) next to projected suitability with the MESS extrapolation overlay
(right), here for* Linepithema humile. More screenshots are in the
[reference](docs/REFERENCE.md#screenshots).

## Quick start (Docker)

```bash
cp .env.example .env            # optional: add GBIF credentials for DOI-backed downloads
docker compose up -d --build
# one-time global static layer (10′ ≈ 50 MB for a quick start; 2.5m recommended for production)
docker compose run --rm api python -m src.features.bioclim_store build --version bioclim_v1 --resolution 10m
# your own account with full rights: prints a one-time link to set the password
docker compose exec api python -m src.api.accounts_cli create you@example.org --role curator
```

| Service | URL |
| --- | --- |
| Dashboard | http://localhost:8080 (`SDM_GATEWAY_PORT`) |
| API + OpenAPI docs | http://localhost:8080/api/docs |
| MLflow · Prefect UI (localhost only) | http://127.0.0.1:5000 · http://127.0.0.1:4200 |

Search a species → **Start analysis** → review and edit the proposed native range →
**Confirm & train**. Nothing is trained until you confirm the range. Progress and map layers
update live.

Settings live in `.env`; [.env.example](.env.example) describes each one. Three to know first:

- **`SDM_GBIF_USER` / `PWD` / `EMAIL`** switch first-time ingestion to GBIF's DOI-backed
  downloads, the citable route. Without them the search API is used, capped at 100k records
  (`SDM_GBIF_SEARCH_MAX_RECORDS`), and the bulletin says so.
- **`SDM_SMTP_*`** let the server e-mail confirmation and password-reset links. Without them,
  the administrator creates reset links on the command line.
- **`SDM_APP_PUBLIC_URL`** is the address users open. Before others can reach the server, put the
  gateway behind TLS and set this to the `https://` address. See
  [Accounts, users and roles](docs/REFERENCE.md#accounts-users-and-roles).

## How it works

1. **New species:** all records are ingested and a draft native range is proposed for review.
2. **Tracked species:** only new records are fetched. The model is retrained when they exceed
   5 % of the total or any falls where the current model predicts unsuitable; otherwise the
   update is flagged as pending.
3. **Training:** Model B (native + introduced records) where introduced records exist, else
   Model A (native only, labelled lower confidence). Settings are tuned by spatial block
   cross-validation, never random folds.
4. **Publishing:** suitability, range zones, MESS and further extrapolation diagnostics,
   severity, a hashed training snapshot, an MLflow run and a PDF bulletin.

Optional extras include CMIP6 scenarios with GCM ensembles, regional 30″ projections, CHELSA
climate and SoilGrids soil predictors, ensemble models, independent survey data, alerts and
accessibility maps. The [reference](docs/REFERENCE.md) covers each.

## Reading the maps

- **Projections are hypotheses, not forecasts.** SDMs transfer only moderately to invaded ranges
  (published mean AUC ≈ 0.7). In our validation suite, native-only models averaged 0.690 on
  introduced records, and five of six reference invaders passed the known-range check.
- **Check the extrapolation overlay.** Where MESS < 0 the climate lies outside what the model was
  trained on.
- **Suitable climate is not establishment, and neither is invasion risk.**
- **The severity index is a documented weighted composite** with editable weights. Extrapolation
  lowers its confidence label, never the score.

Results for the eight tracked species are in the
[reference](docs/REFERENCE.md#results).

## Development

```bash
# backend (Python 3.11+)
cd backend && python -m venv .venv && .venv/Scripts/pip install -e ".[dev]"   # or bin/ on Unix
python -m pytest            # offline: GBIF/iNat are faked, a synthetic bioclim stack is generated
ruff check src tests && black --check src tests
uvicorn src.api.main:app --reload

# frontend
cd frontend && npm ci
npm run gen:api:backend     # export OpenAPI from the backend + regenerate src/api/schema.d.ts
npm run dev                 # http://localhost:5173
npm test && npm run typecheck && npm run build
```

Regenerate the API types after **every** backend schema change; frontend types are never
hand-written.

## Documentation

| Topic | Where |
| --- | --- |
| Pipeline, data quality, sampling bias, algorithms | [How the lifecycle works](docs/REFERENCE.md#how-the-lifecycle-works) |
| Climate and soil layers, scenarios, DVC, validation | [Data layers, projections and validation](docs/REFERENCE.md#data-layers-projections-and-validation) |
| Kubernetes | [Deployment](docs/REFERENCE.md#deployment-on-kubernetes) |
| Blank maps, missing basemap | [Troubleshooting](docs/REFERENCE.md#troubleshooting) |
| What the models cannot do yet | [Known limitations](docs/REFERENCE.md#known-limitations--next-steps) |
| Architecture decisions | [docs/adr/](docs/adr/) |
| Rules for contributors and coding agents | [CLAUDE.md](CLAUDE.md) |

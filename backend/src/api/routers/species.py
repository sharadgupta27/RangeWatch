"""Species endpoints: search, registry status, pipeline runs, native range, occurrences,
severity configuration."""

from __future__ import annotations

import logging
import shutil
import uuid
from functools import lru_cache
from typing import Annotated, Literal

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query, status

from src.api.auth import Analyst, Curator, CurrentUser
from src.api.converters import job_out, model_summary, native_range_out, species_summary
from src.api.deps import (
    InatSearch,
    JobQueue,
    TaxonSearch,
    artifacts_dep,
    gbif_search_dep,
    inat_search_dep,
    queue_dep,
    repository_dep,
    settings_dep,
)
from src.api.schemas import (
    EffectiveAnnotationOut,
    EnvironmentUpdate,
    HiresRequest,
    JobOut,
    NativeRangeOut,
    NativeRangeUpdate,
    NativeRangeUpdateResult,
    OccurrencePage,
    OccurrenceRow,
    OccurrenceSources,
    PredictorComparisonRequest,
    PredictorConfigModel,
    RunRequest,
    SeverityConfigModel,
    SeverityResult,
    SpeciesDetail,
    SpeciesSummary,
    StudyRegionOut,
    StudyRegionUpdate,
    TaxonSearchResult,
    Timeline,
    TimelineYear,
)
from src.config import Settings
from src.domain import Job, JobKind, JobStatus, SpeciesStatus
from src.features.annotations import effective_annotations
from src.features.raster_sampler import (
    METADATA_FILENAME,
    RESOLUTION_DEG,
    BioclimMetadata,
    choose_crosscheck_version,
    hires_region_problem,
)
from src.modeling.severity_index import SeverityConfig
from src.orchestration.registry_ops import recompute_severity, update_native_range
from src.persistence.artifact_store import ArtifactStore
from src.persistence.repository import Repository

log = logging.getLogger(__name__)
router = APIRouter(prefix="/species", tags=["species"])

RepoDep = Annotated[Repository, Depends(repository_dep)]
QueueDep = Annotated[JobQueue, Depends(queue_dep)]


def _get_species_or_404(repo: Repository, taxon_key: int):
    sp = repo.get_species(taxon_key)
    if sp is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Species {taxon_key} not in registry")
    return sp


@router.get("/search", response_model=list[TaxonSearchResult], operation_id="searchSpecies")
def search_species(
    repo: RepoDep,
    q: Annotated[str, Query(min_length=2, max_length=100)],
    limit: Annotated[int, Query(ge=1, le=25)] = 10,
    gbif: TaxonSearch = Depends(gbif_search_dep),
    inat: InatSearch | None = Depends(inat_search_dep),
) -> list[TaxonSearchResult]:
    """Resolve free text to canonical GBIF backbone taxon keys, enriched with iNat metadata."""
    suggestions = [
        s
        for s in gbif.suggest_species(q, limit=limit)
        if (s.rank or "").upper() in {"SPECIES", "SUBSPECIES", "VARIETY", ""}
    ]
    inat_by_name: dict[str, object] = {}
    if inat is not None:
        try:
            for t in inat.autocomplete(q, limit=limit):
                inat_by_name[t.name.lower()] = t
        except Exception as exc:  # enrichment only
            log.warning("iNaturalist autocomplete failed: %s", exc)
    out: list[TaxonSearchResult] = []
    for s in suggestions:
        t = inat_by_name.get((s.canonical_name or s.scientific_name).lower())
        reg = repo.get_species(s.taxon_key)
        out.append(
            TaxonSearchResult(
                taxon_key=s.taxon_key,
                scientific_name=s.scientific_name,
                canonical_name=s.canonical_name,
                rank=s.rank,
                breadcrumb=[
                    x for x in (s.kingdom, s.phylum, s.class_, s.order, s.family, s.genus) if x
                ],
                common_name=getattr(t, "common_name", None),
                thumbnail_url=getattr(t, "thumbnail_url", None),
                inat_taxon_id=getattr(t, "inat_taxon_id", None),
                in_registry=reg is not None,
                status=reg.status if reg else None,
            )
        )
    return out


@router.get("", response_model=list[SpeciesSummary], operation_id="listSpecies")
def list_species(repo: RepoDep, list_id: uuid.UUID | None = None) -> list[SpeciesSummary]:
    """The registry, optionally only the species of one species list (U9)."""
    species = repo.list_species()
    if list_id is not None:
        sl = repo.get_species_list(list_id)
        if sl is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Species list not found")
        keys = set(sl.taxon_keys)
        species = [sp for sp in species if sp.taxon_key in keys]
    return [species_summary(repo, sp) for sp in species]


@router.get("/{taxon_key}", response_model=SpeciesDetail, operation_id="getSpecies")
def get_species(
    taxon_key: int, repo: RepoDep, settings: Settings = Depends(settings_dep)
) -> SpeciesDetail:
    sp = _get_species_or_404(repo, taxon_key)
    nr = repo.get_native_range(taxon_key)
    summary = species_summary(repo, sp)
    return SpeciesDetail(
        **summary.model_dump(),
        canonical_name=sp.canonical_name,
        inat_taxon_id=sp.inat_taxon_id,
        last_gbif_download_key=sp.last_gbif_download_key,
        last_gbif_download_doi=sp.last_gbif_download_doi,
        bioclim_version_used=sp.bioclim_version_used,
        last_error=sp.last_error,
        native_range_status=nr.status if nr else "missing",
        sources=OccurrenceSources(
            **repo.source_counts(taxon_key), last_inat_fetch_ts=sp.last_inat_fetch_ts
        ),
        current_model=model_summary(repo, sp),
        severity_config=SeverityConfigModel.model_validate(
            SeverityConfig.from_dict(sp.severity_config).to_dict()
        ),
        study_region=_study_region_out(sp.study_region),
        climate_version=sp.climate_version,
        effective_climate_version=sp.climate_version or settings.bioclim_version,
        predictor_config=PredictorConfigModel.model_validate(
            sp.predictor_config or {"mode": "auto"}
        ),
    )


@router.delete(
    "/{taxon_key}",
    status_code=status.HTTP_204_NO_CONTENT,
    operation_id="deleteSpecies",
    dependencies=[Curator],
)
def delete_species(
    taxon_key: int,
    repo: RepoDep,
    confirm: Annotated[int, Query(description="Repeat the taxon key to confirm")],
    artifacts: ArtifactStore = Depends(artifacts_dep),
) -> None:
    """Remove a species that is not needed, with everything stored for it: occurrence records,
    native range, model versions and their rasters / bulletins, reference datasets,
    annotations, alerts, subscriptions and jobs. Not undoable. MLflow run history and curated
    native-range polygon files are kept. Refused while a job of the species is queued or
    running (discard it first)."""
    sp = _get_species_or_404(repo, taxon_key)
    if confirm != taxon_key:
        raise HTTPException(422, "confirm must repeat the taxon key")
    active = [
        j
        for j in repo.list_jobs(taxon_key, limit=50)
        if j.status in (JobStatus.QUEUED, JobStatus.RUNNING)
    ]
    if active:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f"{sp.scientific_name} has a {active[0].kind.value} job in progress; discard it "
            "first",
        )
    repo.delete_species(taxon_key)
    folder = artifacts.local_path(str(artifacts.species_dir(taxon_key)))
    shutil.rmtree(folder, ignore_errors=True)
    log.info("Deleted species %s (%s) and %s", taxon_key, sp.scientific_name, folder)


@router.post(
    "/{taxon_key}/runs",
    response_model=JobOut,
    status_code=status.HTTP_202_ACCEPTED,
    operation_id="runSpeciesPipeline",
    dependencies=[Analyst],
)
def run_pipeline(
    taxon_key: int, repo: RepoDep, queue: QueueDep, body: RunRequest | None = None
) -> JobOut:
    """Enqueue the incremental-fetch / conditional-retrain pipeline (full run if new)."""
    job = repo.create_job(Job(kind=JobKind.PIPELINE, taxon_key=taxon_key, message="Queued"))
    body = body or RunRequest()
    queue.enqueue_pipeline(str(job.job_id), taxon_key, body.force_retrain, body.full_resync)
    return job_out(job)


@router.post(
    "/{taxon_key}/scenarios",
    response_model=JobOut,
    status_code=status.HTTP_202_ACCEPTED,
    operation_id="projectScenarios",
    dependencies=[Analyst],
)
def project_scenarios(taxon_key: int, repo: RepoDep, queue: QueueDep) -> JobOut:
    """Project the current model onto registered climate scenarios (no retraining)."""
    sp = _get_species_or_404(repo, taxon_key)
    if not sp.model_version:
        raise HTTPException(status.HTTP_409_CONFLICT, "No trained model yet")
    job = repo.create_job(Job(kind=JobKind.SCENARIOS, taxon_key=taxon_key, message="Queued"))
    queue.enqueue_scenarios(str(job.job_id), taxon_key)
    return job_out(job)


@router.post(
    "/{taxon_key}/crosscheck",
    response_model=JobOut,
    status_code=status.HTTP_202_ACCEPTED,
    operation_id="runClimateCrossCheck",
    dependencies=[Analyst],
)
def run_crosscheck(
    taxon_key: int,
    repo: RepoDep,
    queue: QueueDep,
    settings: Settings = Depends(settings_dep),
) -> JobOut:
    """Refit the current model on the independent cross-check climate stack (e.g. CHELSA)."""
    sp = _get_species_or_404(repo, taxon_key)
    if not sp.model_version:
        raise HTTPException(status.HTTP_409_CONFLICT, "No trained model yet")
    mv = repo.get_model_version(taxon_key, sp.model_version)
    trained = (mv.metrics.get("reproducibility") or {}).get("bioclim_version_used") if mv else None
    alt = (
        choose_crosscheck_version(
            settings.bioclim_root,
            trained or settings.bioclim_version,
            [settings.crosscheck_bioclim_version, settings.bioclim_version],
        )
        if settings.crosscheck_bioclim_version
        else None
    )
    if not alt or not (settings.bioclim_root / alt / METADATA_FILENAME).exists():
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            "No cross-check climate stack installed (bioclim_store build-chelsa, then set "
            "SDM_CROSSCHECK_BIOCLIM_VERSION)",
        )
    job = repo.create_job(Job(kind=JobKind.CROSSCHECK, taxon_key=taxon_key, message="Queued"))
    queue.enqueue_crosscheck(str(job.job_id), taxon_key)
    return job_out(job)


@router.post(
    "/{taxon_key}/hires",
    response_model=JobOut,
    status_code=status.HTTP_202_ACCEPTED,
    operation_id="projectHighResolution",
    dependencies=[Analyst],
)
def project_hires(
    taxon_key: int,
    body: HiresRequest,
    repo: RepoDep,
    queue: QueueDep,
    settings: Settings = Depends(settings_dep),
) -> JobOut:
    """Project the current model at high resolution (e.g. 30″) inside a region."""
    sp = _get_species_or_404(repo, taxon_key)
    if not sp.model_version:
        raise HTTPException(status.HTTP_409_CONFLICT, "No trained model yet")
    mv = repo.get_model_version(taxon_key, sp.model_version)
    assert mv is not None
    version = mv.metrics["reproducibility"]["bioclim_version_used"]
    meta_path = settings.bioclim_root / version / METADATA_FILENAME
    meta = BioclimMetadata.load(meta_path) if meta_path.exists() else None
    resolution = meta.finest_hires() if meta else None
    if meta is None or resolution is None:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f"No high-resolution stack registered for {version} (bioclim_store add-hires)",
        )
    west, south, east, north = body.bbox
    west, east = max(west, -180.0), min(east, 180.0)
    south, north = max(south, -90.0), min(north, 90.0)
    if not (west < east and south < north):
        raise HTTPException(422, "bbox must be [west, south, east, north] inside the globe")
    problem = hires_region_problem(meta, resolution, [west, south, east, north])
    if problem:
        raise HTTPException(422, problem)
    # The worker re-checks against the actual grid; this rejects oversize requests up front.
    cell = RESOLUTION_DEG.get(resolution)
    n_cells = round((east - west) / cell) * round((north - south) / cell) if cell else 0
    if n_cells > settings.hires_max_cells:
        raise HTTPException(
            422,
            f"Region too large: ~{n_cells:,} cells (max {settings.hires_max_cells:,}). "
            "Zoom in or choose a smaller area.",
        )
    job = repo.create_job(Job(kind=JobKind.HIRES, taxon_key=taxon_key, message="Queued"))
    queue.enqueue_hires(str(job.job_id), taxon_key, [west, south, east, north])
    return job_out(job)


# ----------------------------------------------------------- native range
@router.get(
    "/{taxon_key}/native-range", response_model=NativeRangeOut, operation_id="getNativeRange"
)
def get_native_range(taxon_key: int, repo: RepoDep) -> NativeRangeOut:
    _get_species_or_404(repo, taxon_key)
    nr = repo.get_native_range(taxon_key)
    if nr is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No native-range polygon yet")
    return native_range_out(nr)


@router.put(
    "/{taxon_key}/native-range",
    response_model=NativeRangeUpdateResult,
    operation_id="updateNativeRange",
    dependencies=[Analyst],
)
def put_native_range(
    taxon_key: int, body: NativeRangeUpdate, repo: RepoDep, queue: QueueDep, user: CurrentUser
) -> NativeRangeUpdateResult:
    """Save a user-reviewed polygon (analyst). Confirming it — which unlocks (re)training —
    is an expert review step and needs the curator role."""
    _get_species_or_404(repo, taxon_key)
    if not user.can("curator" if body.confirm else "analyst"):
        needed = "curator" if body.confirm else "analyst"
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            f"{'Confirming' if body.confirm else 'Editing'} the native range needs the "
            f"{needed} role (you: {user.role})",
        )
    # Reject before saving: a rejected request must not downgrade a confirmed range to draft.
    if body.train and not body.confirm:
        raise HTTPException(
            status.HTTP_409_CONFLICT, "Training requires confirming the native range"
        )
    try:
        nr = update_native_range(
            repo, taxon_key, body.geometry.model_dump(), body.confirm, body.note
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    job = None
    if body.train:
        job = repo.create_job(Job(kind=JobKind.PIPELINE, taxon_key=taxon_key, message="Queued"))
        queue.enqueue_pipeline(str(job.job_id), taxon_key, False)
    return NativeRangeUpdateResult(
        native_range=native_range_out(nr), job=job_out(job) if job else None
    )


# ------------------------------------------------------------ occurrences
@router.get(
    "/{taxon_key}/occurrences", response_model=OccurrencePage, operation_id="listOccurrences"
)
def list_occurrences(
    taxon_key: int,
    repo: RepoDep,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    source: Literal["GBIF", "iNaturalist"] | None = None,
    range_label: Literal["native", "introduced", "unknown"] | None = None,
    artifacts: ArtifactStore = Depends(artifacts_dep),
) -> OccurrencePage:
    """Paginated occurrence list for table views (map layers use pg_tileserv vector tiles)."""
    sp = _get_species_or_404(repo, taxon_key)
    df, total = repo.page_occurrences(taxon_key, offset, limit, source, range_label)
    lookup = _quality_lookup(repo, artifacts, sp.taxon_key, sp.model_version)
    eff = effective_annotations(repo.list_annotations(taxon_key))
    notes = {
        (a["source"], int(a["record_id"])): a
        for a in eff.astype(object).where(pd.notna(eff), None).to_dict(orient="records")
    }
    rows = []
    for r in df.astype(object).where(pd.notna(df), None).to_dict(orient="records"):
        key = (r["source"], int(r["record_id"]))
        flags, tier = lookup.get(key, (None, None))
        issues = r.get("issues")
        rows.append(
            OccurrenceRow.model_validate(
                {
                    **r,
                    "issues": list(issues) if issues is not None else None,
                    "quality_flags": flags,
                    "quality_tier": tier,
                    "annotation": (
                        EffectiveAnnotationOut.model_validate(notes[key]) if key in notes else None
                    ),
                }
            )
        )
    return OccurrencePage(items=rows, total=total, offset=offset, limit=limit)


def _quality_lookup(
    repo: Repository, artifacts: ArtifactStore, taxon_key: int, version: int
) -> dict[tuple[str, int], tuple[list[str], str]]:
    """(source, record_id) → (flags, tier) from the current version's quality snapshot."""
    if not version:
        return {}
    mv = repo.get_model_version(taxon_key, version)
    uri = mv.artifacts.get("quality_flags") if mv else None
    if not uri:
        return {}
    path = artifacts.local_path(uri)
    return _read_quality_snapshot(str(path), path.stat().st_mtime) if path.exists() else {}


@lru_cache(maxsize=8)
def _read_quality_snapshot(path: str, mtime: float) -> dict[tuple[str, int], tuple[list[str], str]]:
    # Snapshots are immutable per version; mtime only guards against a rewritten file.
    df = pd.read_parquet(path, columns=["source", "record_id", "quality_flags", "quality_tier"])
    return {
        (str(s), int(r)): ([f for f in str(fl).split(";") if f], str(t))
        for s, r, fl, t in zip(
            df["source"], df["record_id"], df["quality_flags"], df["quality_tier"], strict=True
        )
    }


@router.get(
    "/{taxon_key}/occurrences/timeline",
    response_model=Timeline,
    operation_id="getOccurrenceTimeline",
)
def occurrence_timeline(taxon_key: int, repo: RepoDep) -> Timeline:
    _get_species_or_404(repo, taxon_key)
    df = repo.occurrence_timeline(taxon_key)
    if df.empty:
        return Timeline(years=[], min_year=None, max_year=None)
    piv = df.pivot_table(
        index="year", columns="range_label", values="n", aggfunc="sum", fill_value=0
    )
    piv = piv.reindex(range(int(piv.index.min()), int(piv.index.max()) + 1), fill_value=0)
    for c in ("native", "introduced", "unknown"):
        if c not in piv:
            piv[c] = 0
    cum = piv[["native", "introduced", "unknown"]].sum(axis=1).cumsum()
    years = [
        TimelineYear(
            year=int(y),
            native=int(r["native"]),
            introduced=int(r["introduced"]),
            unknown=int(r["unknown"]),
            cumulative=int(cum.loc[y]),
        )
        for y, r in piv.iterrows()
    ]
    return Timeline(years=years, min_year=years[0].year, max_year=years[-1].year)


# --------------------------------------------------------------- severity
@router.put(
    "/{taxon_key}/severity-config",
    response_model=SeverityResult | None,
    operation_id="updateSeverityConfig",
    dependencies=[Analyst],
)
def put_severity_config(
    taxon_key: int, body: SeverityConfigModel, repo: RepoDep
) -> SeverityResult | None:
    """Update the severity weights/priors and re-weight the current model's components
    (no retraining; returns null if no model exists yet)."""
    _get_species_or_404(repo, taxon_key)
    try:
        cfg = SeverityConfig.from_dict(body.model_dump())
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    result = recompute_severity(repo, taxon_key, cfg)
    return SeverityResult.model_validate(result) if result else None


# ------------------------------------------------------------- study region (U2)
@router.put(
    "/{taxon_key}/study-region",
    response_model=SpeciesDetail,
    operation_id="updateStudyRegion",
    dependencies=[Analyst],
)
def put_study_region(
    taxon_key: int,
    body: StudyRegionUpdate,
    repo: RepoDep,
    settings: Settings = Depends(settings_dep),
) -> SpeciesDetail:
    """Train and project a regional model inside `bbox` (optionally at a registered high
    resolution), or remove the region (bbox null) to return to the global model. Changing it
    flags a retrain; the current model stays published until then."""
    sp = _get_species_or_404(repo, taxon_key)
    region = None
    if body.bbox is not None:
        west, south, east, north = body.bbox
        west, east = max(west, -180.0), min(east, 180.0)
        south, north = max(south, -90.0), min(north, 90.0)
        if not (west < east and south < north):
            raise HTTPException(422, "bbox must be [west, south, east, north] inside the globe")
        climate = sp.climate_version or settings.bioclim_version
        meta_path = settings.bioclim_root / climate / METADATA_FILENAME
        meta = BioclimMetadata.load(meta_path) if meta_path.exists() else None
        if body.resolution is not None and (meta is None or body.resolution not in meta.hires):
            raise HTTPException(
                422,
                f"No {body.resolution} high-resolution stack registered for "
                f"{climate} (bioclim_store add-hires / build-chelsa --with-hires)",
            )
        problem = (
            hires_region_problem(meta, body.resolution, [west, south, east, north])
            if meta and body.resolution
            else None
        )
        if problem:
            raise HTTPException(422, problem)
        res = body.resolution or (meta.resolution if meta else None)
        cell = RESOLUTION_DEG.get(res or "")
        n_cells = round((east - west) / cell) * round((north - south) / cell) if cell else 0
        if n_cells > settings.hires_max_cells:
            raise HTTPException(
                422,
                f"Region too large: ~{n_cells:,} cells (max {settings.hires_max_cells:,}).",
            )
        region = {"bbox": [west, south, east, north], "resolution": body.resolution}
    if region != sp.study_region:
        fields: dict = {"study_region": region}
        if sp.model_version > 0:
            fields.update(retrain_needed=True, status=SpeciesStatus.RETRAIN_PENDING)
        repo.update_species(taxon_key, **fields)
    return get_species(taxon_key, repo, settings)


# ------------------------------------------------- climate data + predictor choice
@router.put(
    "/{taxon_key}/environment",
    response_model=SpeciesDetail,
    operation_id="updateEnvironment",
    dependencies=[Analyst],
)
def put_environment(
    taxon_key: int,
    body: EnvironmentUpdate,
    repo: RepoDep,
    settings: Settings = Depends(settings_dep),
) -> SpeciesDetail:
    """Choose the species' climate data (WorldClim, CHELSA, …; null = deployment default)
    and how its predictors are chosen (automatic VIF shortlist, or the user's variables).
    Changing either flags a retrain; the current model stays published until then."""
    sp = _get_species_or_404(repo, taxon_key)
    version = body.climate_version or settings.bioclim_version
    meta_path = settings.bioclim_root / version / METADATA_FILENAME
    if not meta_path.exists():
        raise HTTPException(422, f"Climate data {version} is not installed")
    meta = BioclimMetadata.load(meta_path)
    cfg = body.predictor_config
    if cfg.mode == "custom":
        offered = set(meta.predictor_bands)
        unknown = [p for p in cfg.predictors if p not in offered]
        if unknown:
            raise HTTPException(
                422, f"{version} does not offer {', '.join(unknown)} (pick from its predictors)"
            )
        chosen = list(dict.fromkeys(cfg.predictors))
        if len(chosen) < 2:
            raise HTTPException(422, "Choose at least two predictors")
        stray = [p for p in cfg.protected if p not in chosen]
        if stray:
            raise HTTPException(422, f"Protected predictors must be chosen: {', '.join(stray)}")
        config = {
            "mode": "custom",
            "predictors": chosen,
            "vif_screen": cfg.vif_screen,
            "protected": list(dict.fromkeys(cfg.protected)),
        }
    else:
        config = None  # automatic: the version's shortlist
    region = sp.study_region
    if region and region.get("resolution") and region["resolution"] not in meta.hires:
        raise HTTPException(
            422,
            f"The study region uses {region['resolution']}, which {version} does not have; "
            "change the study region first",
        )
    fields: dict = {}
    if body.climate_version != sp.climate_version:
        fields["climate_version"] = body.climate_version
    if config != sp.predictor_config:
        fields["predictor_config"] = config
    if fields:
        if sp.model_version > 0:
            fields.update(retrain_needed=True, status=SpeciesStatus.RETRAIN_PENDING)
        repo.update_species(taxon_key, **fields)
    return get_species(taxon_key, repo, settings)


@router.post(
    "/{taxon_key}/predictor-comparison",
    response_model=JobOut,
    status_code=status.HTTP_202_ACCEPTED,
    operation_id="comparePredictorSets",
    dependencies=[Analyst],
)
def run_predictor_comparison(
    taxon_key: int,
    repo: RepoDep,
    queue: QueueDep,
    body: PredictorComparisonRequest | None = None,
) -> JobOut:
    """Refit the current version's exact training locations with candidate predictor sets
    (temperature, precipitation, humidity/wind, … or the given sets) and rank them by
    spatial-CV CBI. Nothing is retrained; the result is stored with the version."""
    sp = _get_species_or_404(repo, taxon_key)
    if not sp.model_version:
        raise HTTPException(status.HTTP_409_CONFLICT, "No trained model yet")
    sets = [s.model_dump() for s in body.sets] if body and body.sets else None
    job = repo.create_job(Job(kind=JobKind.PREDICTOR_SETS, taxon_key=taxon_key, message="Queued"))
    queue.enqueue_predictor_sets(str(job.job_id), taxon_key, sets)
    return job_out(job)


def _study_region_out(region: dict | None) -> StudyRegionOut | None:
    return StudyRegionOut.model_validate(region) if region else None

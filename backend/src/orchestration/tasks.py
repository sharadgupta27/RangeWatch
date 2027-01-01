"""Celery tasks wrapping the Prefect flows and keeping the `jobs` table up to date."""

from __future__ import annotations

import logging
import uuid
from datetime import timedelta
from typing import Any

from celery.signals import worker_ready

from src.config import get_settings
from src.domain import JobStatus, RunDiscarded, SpeciesStatus
from src.orchestration.celery_app import celery_app
from src.orchestration.factory import get_repository
from src.persistence.repository import LOST_JOB_MESSAGE, STALE_JOB_MESSAGE

log = logging.getLogger(__name__)


def _run_job(job_id: str, fn: Any, /, **kwargs: Any) -> dict[str, Any]:
    """Run `fn(**kwargs)` while tracking the job row. Positional-only so `kwargs` may itself
    carry a `job_id` for the flow's progress reporting.

    The broker delivers at least once, so the same job can arrive twice: a copy that arrives
    while the job runs, or after it ended, is dropped."""
    with get_repository().try_task_lock(f"job:{job_id}") as acquired:
        if not acquired:
            log.warning("Job %s is already running; duplicate delivery ignored", job_id)
            return {"duplicate": True}
        return _run_job_once(job_id, fn, **kwargs)


def _run_job_once(job_id: str, fn: Any, /, **kwargs: Any) -> dict[str, Any]:
    jid = uuid.UUID(job_id)
    repo = get_repository()
    job = repo.get_job(jid)
    if job is not None and job.status == JobStatus.CANCELLED:
        log.info("Job %s was discarded before it started", job_id)
        return {"discarded": True}
    if job is not None and job.status in (JobStatus.SUCCEEDED, JobStatus.FAILED):
        log.warning("Job %s already %s; duplicate delivery ignored", job_id, job.status)
        return {"duplicate": True}
    repo.update_job(jid, status=JobStatus.RUNNING, progress=0.01, message="Started")
    try:
        result = fn(**kwargs)
    except RunDiscarded:
        log.info("Job %s discarded by the user", job_id)
        repo.update_job(jid, status=JobStatus.CANCELLED, message="Discarded by user")
        _release_species(repo, kwargs.get("taxon_key"))
        return {"discarded": True}
    except Exception as exc:
        log.exception("Job %s failed", job_id)
        repo.update_job(jid, status=JobStatus.FAILED, message=f"{type(exc).__name__}: {exc}")
        raise
    job = repo.get_job(jid)
    late = job is not None and job.status == JobStatus.CANCELLED
    repo.update_job(
        jid,
        status=JobStatus.SUCCEEDED,
        progress=1.0,
        result=result,
        # The discard arrived after the last checkpoint (e.g. while the bulletin rendered):
        # the work is complete and published, so the job is reported as such.
        message="Completed before the discard took effect" if late else "Completed",
    )
    return result


def _release_species(repo: Any, taxon_key: Any) -> None:
    """A discarded run must not leave its species shown as ingesting / training."""
    if taxon_key is None:
        return
    sp = repo.get_species(int(taxon_key))
    # The pipeline's own failure handling records "RunDiscarded: …"; stuck states are reset.
    stuck = sp is not None and sp.status in (SpeciesStatus.INGESTING, SpeciesStatus.TRAINING)
    recorded = sp is not None and (sp.last_error or "").startswith(RunDiscarded.__name__)
    if stuck or recorded:
        repo.update_species(
            int(taxon_key),
            status=SpeciesStatus.FAILED,
            last_error="Run discarded by user — run again to continue",
        )


@celery_app.task(name="sdm.run_species_pipeline")
def run_species_pipeline(
    job_id: str, taxon_key: int, force_retrain: bool = False, full_resync: bool = False
) -> dict:
    from src.orchestration.flows import species_pipeline_flow

    return _run_job(
        job_id,
        species_pipeline_flow,
        taxon_key=taxon_key,
        force_retrain=force_retrain,
        full_resync=full_resync,
        job_id=job_id,
    )


@celery_app.task(name="sdm.generate_bulletin")
def generate_bulletin(job_id: str, taxon_key: int, model_version: int | None = None) -> dict:
    from src.orchestration.flows import bulletin_flow

    return _run_job(job_id, bulletin_flow, taxon_key=taxon_key, model_version=model_version)


@celery_app.task(name="sdm.project_scenarios")
def project_scenarios(job_id: str, taxon_key: int) -> dict:
    from src.orchestration.flows import scenarios_flow

    return _run_job(job_id, scenarios_flow, taxon_key=taxon_key, job_id=job_id)


@celery_app.task(name="sdm.climate_crosscheck")
def climate_crosscheck(job_id: str, taxon_key: int) -> dict:
    from src.orchestration.flows import crosscheck_flow

    return _run_job(job_id, crosscheck_flow, taxon_key=taxon_key, job_id=job_id)


@celery_app.task(name="sdm.compare_predictor_sets")
def compare_predictor_sets(job_id: str, taxon_key: int, sets: list[dict] | None = None) -> dict:
    from src.orchestration.flows import predictor_sets_flow

    return _run_job(job_id, predictor_sets_flow, taxon_key=taxon_key, sets=sets, job_id=job_id)


@celery_app.task(name="sdm.project_hires")
def project_hires(job_id: str, taxon_key: int, bbox: list[float]) -> dict:
    from src.orchestration.flows import hires_flow

    return _run_job(job_id, hires_flow, taxon_key=taxon_key, bbox=bbox, job_id=job_id)


@celery_app.task(name="sdm.evaluate_references")
def evaluate_references(job_id: str, taxon_key: int) -> dict:
    from src.orchestration.flows import evaluation_flow

    return _run_job(job_id, evaluation_flow, taxon_key=taxon_key, job_id=job_id)


@celery_app.task(name="sdm.run_validation_suite")
def run_validation_suite(
    job_id: str, taxon_keys: list[int] | None = None, train: bool = True
) -> dict:
    from src.orchestration.flows import validation_flow

    return _run_job(job_id, validation_flow, taxon_keys=taxon_keys, train=train, job_id=job_id)


@celery_app.task(name="sdm.refresh_all_species")
def refresh_all_species() -> list:
    from src.orchestration.flows import refresh_all_species_flow

    # One sweep at a time: a re-delivered or overlapping sweep would double the GBIF traffic.
    with get_repository().try_task_lock("refresh-all-species") as acquired:
        if not acquired:
            log.warning("A species sweep is already running; this one is skipped")
            return []
        return refresh_all_species_flow()


def _fail_lost_jobs(repo: Any) -> list[int | None]:
    """Fail running jobs that no worker holds; returns their taxon keys.

    `_run_job` holds the job's lock for the whole run and the lock dies with its worker, so a
    job marked running whose lock is free was lost, however recent its last progress report."""
    lost: list[int | None] = []
    for job in repo.list_running_jobs():
        with repo.try_task_lock(f"job:{job.job_id}") as acquired:
            if not acquired:
                continue
            # Re-read under the lock: the job may have ended since it was listed.
            current = repo.get_job(job.job_id)
            if current is None or current.status != JobStatus.RUNNING:
                continue
            repo.update_job(job.job_id, status=JobStatus.FAILED, message=LOST_JOB_MESSAGE)
            lost.append(job.taxon_key)
    return lost


@worker_ready.connect
def _reap_on_worker_start(**_: Any) -> None:
    """A restarted worker reports the runs its predecessor lost without waiting for beat."""
    reap_stale_jobs.delay()


@celery_app.task(name="sdm.reap_stale_jobs")
def reap_stale_jobs(max_silence_minutes: int | None = None) -> int:
    """Fail jobs whose worker died without reporting (keeps the UI from polling forever).

    Running jobs whose worker is gone are failed at once. The silence window covers the rest
    (e.g. a queued job whose message was lost); its default is the GBIF download timeout plus
    an hour of slack.
    """
    if max_silence_minutes is None:
        max_silence_minutes = get_settings().gbif_download_timeout_seconds // 60 + 60
    repo = get_repository()
    lost = _fail_lost_jobs(repo)
    stale = repo.fail_stale_jobs(timedelta(minutes=max_silence_minutes))
    reaped = lost + stale
    for key in {k for k in reaped if k is not None}:
        # A lost job leaves the species mid-stage; surface that instead of "ingesting" forever.
        message = LOST_JOB_MESSAGE if key in lost else STALE_JOB_MESSAGE
        sp = repo.get_species(key)
        if sp is not None and sp.status in (SpeciesStatus.INGESTING, SpeciesStatus.TRAINING):
            repo.update_species(key, status=SpeciesStatus.FAILED, last_error=message)
    if reaped:
        log.warning("Marked %d lost or stale job(s) as failed", len(reaped))
    return len(reaped)


@celery_app.task(name="sdm.archive_inactive_species")
def archive_inactive_species() -> list[int]:
    """Archive feature tables of species not requested for SDM_ARCHIVE_INACTIVE_AFTER_DAYS."""
    from src.orchestration.factory import get_artifact_store
    from src.orchestration.maintenance import archive_inactive_features

    days = get_settings().archive_inactive_after_days
    if days <= 0:
        return []
    return archive_inactive_features(get_repository(), get_artifact_store(), timedelta(days=days))


@celery_app.task(name="sdm.run_virtual_species_benchmark")
def run_virtual_species_benchmark(job_id: str, request: dict) -> dict:
    from src.orchestration.flows import benchmark_flow

    return _run_job(job_id, benchmark_flow, request=request, job_id=job_id)


@celery_app.task(name="sdm.run_batch")
def run_batch(job_id: str, taxon_keys: list[int], force_retrain: bool = False) -> dict:
    from src.orchestration.flows import batch_flow

    return _run_job(
        job_id, batch_flow, taxon_keys=taxon_keys, force_retrain=force_retrain, job_id=job_id
    )


@celery_app.task(name="sdm.compare_target_groups")
def compare_target_groups(job_id: str, taxon_key: int) -> dict:
    from src.orchestration.flows import target_group_flow

    return _run_job(job_id, target_group_flow, taxon_key=taxon_key, job_id=job_id)


@celery_app.task(name="sdm.estimate_shared_bias")
def estimate_shared_bias(job_id: str, taxon_key: int) -> dict:
    from src.orchestration.flows import shared_bias_flow

    return _run_job(job_id, shared_bias_flow, taxon_key=taxon_key, job_id=job_id)


@celery_app.task(name="sdm.run_backtest")
def run_backtest(job_id: str, request: dict) -> dict:
    from src.orchestration.flows import backtest_flow

    return _run_job(job_id, backtest_flow, request=request, job_id=job_id)

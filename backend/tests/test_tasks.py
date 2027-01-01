"""Celery task wrappers: job-status bookkeeping around the Prefect flows (flows mocked)."""

from __future__ import annotations

import pytest

from src.domain import Job, JobKind, JobStatus
from src.orchestration import flows, tasks
from src.persistence.repository import InMemoryRepository


@pytest.fixture
def repo(monkeypatch):
    r = InMemoryRepository()
    monkeypatch.setattr(tasks, "get_repository", lambda: r)
    return r


def test_pipeline_task_marks_job_succeeded_and_forwards_job_id(repo, monkeypatch):
    job = repo.create_job(Job(kind=JobKind.PIPELINE, taxon_key=7))
    seen = {}

    def fake_flow(**kwargs):
        seen.update(kwargs)
        return {"decision": "served_cached_results"}

    monkeypatch.setattr(flows, "species_pipeline_flow", fake_flow)
    out = tasks.run_species_pipeline.run(job_id=str(job.job_id), taxon_key=7)
    assert out == {"decision": "served_cached_results"}
    assert seen == {
        "taxon_key": 7,
        "force_retrain": False,
        "full_resync": False,
        "job_id": str(job.job_id),
    }
    done = repo.get_job(job.job_id)
    assert done.status == JobStatus.SUCCEEDED and done.progress == 1.0


def test_task_failure_is_recorded(repo, monkeypatch):
    job = repo.create_job(Job(kind=JobKind.BULLETIN, taxon_key=7))

    def boom(**kwargs):
        raise RuntimeError("no model")

    monkeypatch.setattr(flows, "bulletin_flow", boom)
    with pytest.raises(RuntimeError):
        tasks.generate_bulletin.run(job_id=str(job.job_id), taxon_key=7)
    failed = repo.get_job(job.job_id)
    assert failed.status == JobStatus.FAILED and "no model" in failed.message


def test_stale_jobs_are_reaped(repo):
    from dataclasses import replace
    from datetime import timedelta

    from src.domain import SpeciesRecord, SpeciesStatus, utcnow

    repo.create_species(
        SpeciesRecord(taxon_key=7, scientific_name="X", status=SpeciesStatus.INGESTING)
    )
    old = repo.create_job(Job(kind=JobKind.PIPELINE, taxon_key=7))
    fresh = repo.create_job(Job(kind=JobKind.PIPELINE, taxon_key=8))
    repo._jobs[old.job_id] = replace(old, updated_ts=utcnow() - timedelta(hours=5))
    assert tasks.reap_stale_jobs.run() == 1
    assert repo.get_job(old.job_id).status == JobStatus.FAILED
    assert repo.get_job(fresh.job_id).status == JobStatus.QUEUED
    assert repo.get_species(7).status == SpeciesStatus.FAILED  # not stuck "ingesting"


def test_job_of_a_dead_worker_is_reaped_without_waiting_for_the_silence_window(repo):
    from src.domain import SpeciesRecord, SpeciesStatus

    for key in (7, 8):
        repo.create_species(
            SpeciesRecord(taxon_key=key, scientific_name="X", status=SpeciesStatus.INGESTING)
        )
    lost = repo.create_job(Job(kind=JobKind.PIPELINE, taxon_key=7))
    alive = repo.create_job(Job(kind=JobKind.PIPELINE, taxon_key=8))
    for job in (lost, alive):
        repo.update_job(job.job_id, status=JobStatus.RUNNING)
    with repo.try_task_lock(f"job:{alive.job_id}"):  # held by its worker for the whole run
        assert tasks.reap_stale_jobs.run() == 1
    assert repo.get_job(lost.job_id).status == JobStatus.FAILED
    assert "worker stopped" in repo.get_job(lost.job_id).message
    assert repo.get_species(7).status == SpeciesStatus.FAILED
    assert repo.get_job(alive.job_id).status == JobStatus.RUNNING
    assert repo.get_species(8).status == SpeciesStatus.INGESTING


def test_pipeline_factory_trains_with_the_configured_seed(monkeypatch):
    from src.config import get_settings
    from src.orchestration import factory

    monkeypatch.setenv("SDM_RANDOM_SEED", "7")
    get_settings.cache_clear()
    try:
        assert factory.build_pipeline().training_config.seed == 7
    finally:
        get_settings.cache_clear()


def test_redis_does_not_redeliver_long_tasks():
    from src.config import get_settings
    from src.orchestration.celery_app import celery_app

    timeout = celery_app.conf.broker_transport_options["visibility_timeout"]
    # Well above the 6-8 h a nightly sweep has taken, and above the longest GBIF download.
    assert timeout >= 24 * 3600 > get_settings().gbif_download_timeout_seconds


def test_duplicate_delivery_of_a_running_job_is_ignored(repo, monkeypatch):
    job = repo.create_job(Job(kind=JobKind.PIPELINE, taxon_key=7))
    calls = []

    def flow_receiving_a_duplicate(**kwargs):
        calls.append(kwargs)
        duplicate = tasks.run_species_pipeline.run(job_id=str(job.job_id), taxon_key=7)
        assert duplicate == {"duplicate": True}
        return {"decision": "retrained"}

    monkeypatch.setattr(flows, "species_pipeline_flow", flow_receiving_a_duplicate)
    out = tasks.run_species_pipeline.run(job_id=str(job.job_id), taxon_key=7)
    assert out == {"decision": "retrained"} and len(calls) == 1
    assert repo.get_job(job.job_id).status == JobStatus.SUCCEEDED


@pytest.mark.parametrize("status", [JobStatus.SUCCEEDED, JobStatus.FAILED])
def test_redelivery_of_a_finished_job_is_ignored(repo, monkeypatch, status):
    job = repo.create_job(Job(kind=JobKind.PIPELINE, taxon_key=7))
    repo.update_job(job.job_id, status=status)
    monkeypatch.setattr(flows, "species_pipeline_flow", lambda **_: pytest.fail("ran again"))
    out = tasks.run_species_pipeline.run(job_id=str(job.job_id), taxon_key=7)
    assert out == {"duplicate": True}
    assert repo.get_job(job.job_id).status == status


def test_sweeps_do_not_overlap(repo, monkeypatch):
    calls = []

    def sweep():
        calls.append(1)
        assert tasks.refresh_all_species.run() == []  # a second delivery while this one runs
        return [{"taxon_key": 7}]

    monkeypatch.setattr(flows, "refresh_all_species_flow", sweep)
    assert tasks.refresh_all_species.run() == [{"taxon_key": 7}]
    assert len(calls) == 1
    # The lock is released even when a sweep fails.
    monkeypatch.setattr(flows, "refresh_all_species_flow", lambda: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        tasks.refresh_all_species.run()
    with repo.try_task_lock("refresh-all-species") as acquired:
        assert acquired

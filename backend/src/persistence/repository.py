"""Repository protocol + an in-memory implementation (used by tests and local dry-runs).

Occurrence data is append-only: `append_occurrences` inserts only unseen (source, record_id)
keys; for keys already stored it only fills `issues` / `details` while still NULL (records
ingested before they were recorded), and `fill_features` only fills bio* columns still NULL.
Only species_registry, native_ranges, reference_datasets, model_versions (severity recompute)
and jobs rows are updated in place. The one exception to append-only is `delete_species`: a
user removing a species they do not need, which removes everything stored for it.
Reference records are append-only; a reference dataset is
removed as a whole (with its records), never edited row by row. Record annotations (U11) are
append-only: a correction is a newer annotation, never an edit. Alerts are append-only except
for their delivery log; alert subscriptions are created and deleted, never edited. Species
lists (U9) are user-maintained and edited in place.
"""

from __future__ import annotations

import copy
import threading
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import asdict, replace
from datetime import timedelta
from typing import Any, Protocol

import pandas as pd

from src.domain import (
    BIOCLIM_BANDS,
    Alert,
    AlertSubscription,
    Job,
    JobStatus,
    ModelVersionRecord,
    NativeRange,
    OccurrenceRecord,
    RecordAnnotation,
    ReferenceDataset,
    ReferenceRecord,
    SpeciesList,
    SpeciesRecord,
    utcnow,
)

OCCURRENCE_COLUMNS: tuple[str, ...] = (
    "source",
    "record_id",
    "longitude",
    "latitude",
    "event_date",
    "coordinate_uncertainty_m",
    "basis_of_record",
    "country_code",
    "range_label",
    "inat_crossref_id",
    "issues",
    "details",
    "ingested_ts",
    *BIOCLIM_BANDS,
    "bioclim_version",
)
REFERENCE_COLUMNS: tuple[str, ...] = (
    "dataset_id",
    "record_id",
    "occurrence_status",
    "longitude",
    "latitude",
    "event_date",
    "coordinate_uncertainty_m",
    "basis_of_record",
    "country_code",
    "sampling_protocol",
    "source_dataset_key",
    "ingested_ts",
)


STALE_JOB_MESSAGE = "Marked failed: no progress heartbeat (worker lost or task crashed)"
LOST_JOB_MESSAGE = "Interrupted: the worker stopped or restarted during this run. Run it again."


class NotFoundError(KeyError):
    pass


class Repository(Protocol):
    # species registry
    def get_species(self, taxon_key: int) -> SpeciesRecord | None: ...
    def list_species(self) -> list[SpeciesRecord]: ...
    def create_species(self, rec: SpeciesRecord) -> SpeciesRecord: ...
    def update_species(self, taxon_key: int, **fields: Any) -> SpeciesRecord: ...
    def delete_species(self, taxon_key: int) -> None: ...

    # occurrences (append-only)
    def append_occurrences(self, records: Sequence[OccurrenceRecord]) -> int: ...
    def load_occurrences(self, taxon_key: int) -> pd.DataFrame: ...
    def occurrence_counts(self, taxon_key: int) -> dict[str, int]: ...
    def inat_crossref_ids(self, taxon_key: int) -> set[int]: ...
    def source_counts(self, taxon_key: int) -> dict[str, int]: ...
    def fill_features(
        self, taxon_key: int, keys: pd.DataFrame, features: pd.DataFrame, bioclim_version: str
    ) -> int: ...
    def page_occurrences(
        self,
        taxon_key: int,
        offset: int,
        limit: int,
        source: str | None = None,
        range_label: str | None = None,
    ) -> tuple[pd.DataFrame, int]: ...
    def occurrence_timeline(self, taxon_key: int) -> pd.DataFrame: ...

    # reference (evaluation-only) datasets
    def list_reference_datasets(self, taxon_key: int) -> list[ReferenceDataset]: ...
    def get_reference_dataset(self, taxon_key: int, dataset_id: str) -> ReferenceDataset | None: ...
    def save_reference_dataset(self, ds: ReferenceDataset) -> ReferenceDataset: ...
    def delete_reference_dataset(self, taxon_key: int, dataset_id: str) -> None: ...
    def append_reference_records(self, records: Sequence[ReferenceRecord]) -> int: ...
    def load_reference_records(
        self, taxon_key: int, dataset_id: str | None = None
    ) -> pd.DataFrame: ...

    # native range
    def get_native_range(self, taxon_key: int) -> NativeRange | None: ...
    def save_native_range(self, nr: NativeRange) -> NativeRange: ...

    # model lineage
    def add_model_version(self, mv: ModelVersionRecord) -> None: ...
    def list_model_versions(self, taxon_key: int) -> list[ModelVersionRecord]: ...
    def get_model_version(self, taxon_key: int, version: int) -> ModelVersionRecord | None: ...
    def update_model_severity(
        self, taxon_key: int, version: int, severity: dict[str, Any]
    ) -> None: ...
    def update_model_artifacts(
        self, taxon_key: int, version: int, artifacts: dict[str, Any]
    ) -> None: ...

    # record annotations (append-only)
    def add_annotation(self, ann: RecordAnnotation) -> RecordAnnotation: ...
    def list_annotations(self, taxon_key: int) -> list[RecordAnnotation]: ...

    # early-detection alerts + subscriptions
    def add_alert(self, alert: Alert) -> Alert: ...
    def list_alerts(self, taxon_key: int | None = None, limit: int = 50) -> list[Alert]: ...
    def update_alert_deliveries(
        self, alert_id: uuid.UUID, deliveries: list[dict[str, Any]]
    ) -> None: ...
    def save_subscription(self, sub: AlertSubscription) -> AlertSubscription: ...
    def list_subscriptions(self, taxon_key: int | None = None) -> list[AlertSubscription]: ...
    def delete_subscription(self, subscription_id: uuid.UUID) -> None: ...

    # species lists (U9)
    def save_species_list(self, sl: SpeciesList) -> SpeciesList: ...
    def get_species_list(self, list_id: uuid.UUID) -> SpeciesList | None: ...
    def list_species_lists(self) -> list[SpeciesList]: ...
    def delete_species_list(self, list_id: uuid.UUID) -> None: ...

    # jobs
    def create_job(self, job: Job) -> Job: ...
    def update_job(self, job_id: uuid.UUID, **fields: Any) -> Job: ...
    def get_job(self, job_id: uuid.UUID) -> Job | None: ...
    def list_jobs(self, taxon_key: int | None = None, limit: int = 20) -> list[Job]: ...
    def list_running_jobs(self) -> list[Job]: ...
    def fail_stale_jobs(self, older_than: timedelta) -> list[int | None]: ...

    # per-species mutual exclusion (one pipeline / projection run at a time)
    def species_lock(
        self, taxon_key: int, on_wait: Callable[[], None] | None = None
    ) -> AbstractContextManager[None]: ...

    # non-blocking mutual exclusion of background tasks; yields whether the lock was obtained
    def try_task_lock(self, name: str) -> AbstractContextManager[bool]: ...


def _missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and value != value)


def records_to_frame(records: Sequence[OccurrenceRecord]) -> pd.DataFrame:
    df = pd.DataFrame([asdict(r) for r in records])
    df["issues"] = [list(r.issues) for r in records]
    df["details"] = pd.Series(
        [None if r.details is None else dict(r.details) for r in records], dtype=object
    )
    for b in BIOCLIM_BANDS:
        df[b] = float("nan")
    df["bioclim_version"] = None
    df["ingested_ts"] = utcnow()
    return df


class InMemoryRepository:
    """Thread-safe in-memory repository implementing the Repository protocol."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._species: dict[int, SpeciesRecord] = {}
        self._occ: dict[int, pd.DataFrame] = {}
        self._native: dict[int, NativeRange] = {}
        self._models: dict[int, dict[int, ModelVersionRecord]] = {}
        self._jobs: dict[uuid.UUID, Job] = {}
        self._species_locks: dict[int, threading.Lock] = {}
        self._task_locks: dict[str, threading.Lock] = {}
        self._ref_datasets: dict[tuple[int, str], ReferenceDataset] = {}
        self._ref_records: dict[tuple[int, str], pd.DataFrame] = {}
        self._annotations: list[RecordAnnotation] = []
        self._alerts: list[Alert] = []
        self._subscriptions: dict[uuid.UUID, AlertSubscription] = {}
        self._species_lists: dict[uuid.UUID, SpeciesList] = {}

    # ---------------------------------------------------------- species
    def get_species(self, taxon_key: int) -> SpeciesRecord | None:
        with self._lock:
            rec = self._species.get(taxon_key)
            return copy.deepcopy(rec) if rec else None

    def list_species(self) -> list[SpeciesRecord]:
        with self._lock:
            return [copy.deepcopy(r) for r in self._species.values()]

    def create_species(self, rec: SpeciesRecord) -> SpeciesRecord:
        with self._lock:
            if rec.taxon_key in self._species:
                raise ValueError(f"Species {rec.taxon_key} already registered")
            self._species[rec.taxon_key] = copy.deepcopy(rec)
            self._occ[rec.taxon_key] = pd.DataFrame(columns=list(OCCURRENCE_COLUMNS))
            return copy.deepcopy(rec)

    def update_species(self, taxon_key: int, **fields: Any) -> SpeciesRecord:
        with self._lock:
            rec = self._species.get(taxon_key)
            if rec is None:
                raise NotFoundError(taxon_key)
            rec = replace(rec, **fields, updated_ts=utcnow())
            self._species[taxon_key] = rec
            return copy.deepcopy(rec)

    def delete_species(self, taxon_key: int) -> None:
        with self._lock:
            if taxon_key not in self._species:
                raise NotFoundError(taxon_key)
            for store in (self._species, self._occ, self._native, self._models):
                store.pop(taxon_key, None)
            for k in [k for k in self._ref_datasets if k[0] == taxon_key]:
                self._ref_datasets.pop(k, None)
                self._ref_records.pop(k, None)
            self._annotations = [a for a in self._annotations if a.taxon_key != taxon_key]
            self._alerts = [a for a in self._alerts if a.taxon_key != taxon_key]
            self._subscriptions = {
                k: v for k, v in self._subscriptions.items() if v.taxon_key != taxon_key
            }
            self._jobs = {k: v for k, v in self._jobs.items() if v.taxon_key != taxon_key}

    # ------------------------------------------------------ occurrences
    def append_occurrences(self, records: Sequence[OccurrenceRecord]) -> int:
        if not records:
            return 0
        with self._lock:
            inserted = 0
            new = records_to_frame(records)
            for key, grp in new.groupby("taxon_key"):
                key = int(key)
                if key not in self._species:
                    raise NotFoundError(key)
                cur = self._occ[key]
                pos = {
                    (s, int(r)): i
                    for i, (s, r) in enumerate(zip(cur["source"], cur["record_id"], strict=True))
                }
                grp = grp.drop_duplicates(["source", "record_id"])
                mask = []
                for s, r, issues, details in zip(
                    grp["source"], grp["record_id"], grp["issues"], grp["details"], strict=True
                ):
                    i = pos.get((s, int(r)))
                    mask.append(i is None)
                    if i is None:
                        continue
                    # Only fills fields still unknown (rows ingested before they were kept).
                    row = cur.index[i]
                    if cur.at[row, "issues"] is None:
                        cur.at[row, "issues"] = list(issues)
                    if _missing(cur.at[row, "details"]) and details is not None:
                        cur.at[row, "details"] = dict(details)
                add = grp.loc[mask, list(OCCURRENCE_COLUMNS)]
                if len(add):
                    self._occ[key] = (
                        add.copy() if cur.empty else pd.concat([cur, add], ignore_index=True)
                    )
                inserted += len(add)
            return inserted

    def load_occurrences(self, taxon_key: int) -> pd.DataFrame:
        with self._lock:
            return self._occ.get(taxon_key, pd.DataFrame(columns=list(OCCURRENCE_COLUMNS))).copy()

    def occurrence_counts(self, taxon_key: int) -> dict[str, int]:
        df = self.load_occurrences(taxon_key)
        vc = df["range_label"].value_counts() if not df.empty else pd.Series(dtype=int)
        return {
            "total": len(df),
            "native": int(vc.get("native", 0)),
            "introduced": int(vc.get("introduced", 0)),
            "unknown": int(vc.get("unknown", 0)),
        }

    def source_counts(self, taxon_key: int) -> dict[str, int]:
        df = self.load_occurrences(taxon_key)
        if df.empty:
            return {"gbif": 0, "gbif_from_inaturalist": 0, "inaturalist_direct": 0}
        gbif = df["source"] == "GBIF"
        return {
            "gbif": int(gbif.sum()),
            "gbif_from_inaturalist": int((gbif & df["inat_crossref_id"].notna()).sum()),
            "inaturalist_direct": int((df["source"] == "iNaturalist").sum()),
        }

    def inat_crossref_ids(self, taxon_key: int) -> set[int]:
        df = self.load_occurrences(taxon_key)
        return {int(v) for v in df["inat_crossref_id"].dropna()} if not df.empty else set()

    def fill_features(
        self, taxon_key: int, keys: pd.DataFrame, features: pd.DataFrame, bioclim_version: str
    ) -> int:
        with self._lock:
            df = self._occ[taxon_key]
            idx = pd.MultiIndex.from_frame(
                df[["source", "record_id"]].astype({"record_id": "int64"})
            )
            key_idx = pd.MultiIndex.from_frame(
                keys[["source", "record_id"]].astype({"record_id": "int64"})
            )
            pos = idx.get_indexer(key_idx)
            n = 0
            for i, p in enumerate(pos):
                if p < 0 or pd.notna(df.at[p, "bio1"]):
                    continue
                for c in features.columns:
                    df.at[p, c] = features.iloc[i][c]
                df.at[p, "bioclim_version"] = bioclim_version
                n += 1
            return n

    def page_occurrences(
        self,
        taxon_key: int,
        offset: int,
        limit: int,
        source: str | None = None,
        range_label: str | None = None,
    ) -> tuple[pd.DataFrame, int]:
        df = self.load_occurrences(taxon_key)
        if source:
            df = df[df["source"] == source]
        if range_label:
            df = df[df["range_label"] == range_label]
        df = df.sort_values(["ingested_ts", "record_id"], ascending=[False, True])
        return df.iloc[offset : offset + limit].reset_index(drop=True), len(df)

    def occurrence_timeline(self, taxon_key: int) -> pd.DataFrame:
        df = self.load_occurrences(taxon_key)
        if df.empty:
            return pd.DataFrame(columns=["year", "range_label", "n"])
        years = pd.to_datetime(df["event_date"], errors="coerce").dt.year
        out = (
            df.assign(year=years)
            .dropna(subset=["year"])
            .groupby(["year", "range_label"])
            .size()
            .reset_index(name="n")
        )
        out["year"] = out["year"].astype(int)
        return out

    # ----------------------------------------------- reference datasets
    def list_reference_datasets(self, taxon_key: int) -> list[ReferenceDataset]:
        with self._lock:
            out = [copy.deepcopy(d) for (k, _), d in self._ref_datasets.items() if k == taxon_key]
            return sorted(out, key=lambda d: d.created_ts)

    def get_reference_dataset(self, taxon_key: int, dataset_id: str) -> ReferenceDataset | None:
        with self._lock:
            ds = self._ref_datasets.get((taxon_key, dataset_id))
            return copy.deepcopy(ds) if ds else None

    def save_reference_dataset(self, ds: ReferenceDataset) -> ReferenceDataset:
        with self._lock:
            if ds.taxon_key not in self._species:
                raise NotFoundError(ds.taxon_key)
            key = (ds.taxon_key, ds.dataset_id)
            old = self._ref_datasets.get(key)
            saved = replace(
                ds, created_ts=old.created_ts if old else ds.created_ts, updated_ts=utcnow()
            )
            self._ref_datasets[key] = copy.deepcopy(saved)
            self._ref_records.setdefault(key, pd.DataFrame(columns=list(REFERENCE_COLUMNS)))
            return copy.deepcopy(saved)

    def delete_reference_dataset(self, taxon_key: int, dataset_id: str) -> None:
        with self._lock:
            self._ref_datasets.pop((taxon_key, dataset_id), None)
            self._ref_records.pop((taxon_key, dataset_id), None)

    def append_reference_records(self, records: Sequence[ReferenceRecord]) -> int:
        if not records:
            return 0
        with self._lock:
            new = pd.DataFrame([asdict(r) for r in records])
            new["ingested_ts"] = utcnow()
            inserted = 0
            for (taxon_key, dataset_id), grp in new.groupby(["taxon_key", "dataset_id"]):
                key = (int(taxon_key), str(dataset_id))
                if key not in self._ref_datasets:
                    raise NotFoundError(key)
                cur = self._ref_records[key]
                seen = {int(r) for r in cur["record_id"]}
                grp = grp.drop_duplicates("record_id")
                add = grp.loc[[int(r) not in seen for r in grp["record_id"]]]
                add = add[list(REFERENCE_COLUMNS)]
                if len(add):
                    self._ref_records[key] = (
                        add.copy() if cur.empty else pd.concat([cur, add], ignore_index=True)
                    )
                inserted += len(add)
            return inserted

    def load_reference_records(self, taxon_key: int, dataset_id: str | None = None) -> pd.DataFrame:
        with self._lock:
            frames = [
                df
                for (k, d), df in self._ref_records.items()
                if k == taxon_key and (dataset_id is None or d == dataset_id) and not df.empty
            ]
            if not frames:
                return pd.DataFrame(columns=list(REFERENCE_COLUMNS))
            return pd.concat(frames, ignore_index=True)

    # ------------------------------------------------------ native range
    def get_native_range(self, taxon_key: int) -> NativeRange | None:
        with self._lock:
            nr = self._native.get(taxon_key)
            return copy.deepcopy(nr) if nr else None

    def save_native_range(self, nr: NativeRange) -> NativeRange:
        with self._lock:
            if nr.taxon_key not in self._species:
                raise NotFoundError(nr.taxon_key)
            self._native[nr.taxon_key] = copy.deepcopy(nr)
            return copy.deepcopy(nr)

    # --------------------------------------------------- model lineage
    def add_model_version(self, mv: ModelVersionRecord) -> None:
        with self._lock:
            versions = self._models.setdefault(mv.taxon_key, {})
            if mv.model_version in versions:
                raise ValueError("model_version already exists")
            versions[mv.model_version] = copy.deepcopy(mv)

    def list_model_versions(self, taxon_key: int) -> list[ModelVersionRecord]:
        with self._lock:
            vs = self._models.get(taxon_key, {})
            return [copy.deepcopy(vs[k]) for k in sorted(vs, reverse=True)]

    def get_model_version(self, taxon_key: int, version: int) -> ModelVersionRecord | None:
        with self._lock:
            mv = self._models.get(taxon_key, {}).get(version)
            return copy.deepcopy(mv) if mv else None

    def update_model_severity(self, taxon_key: int, version: int, severity: dict[str, Any]) -> None:
        with self._lock:
            self._models[taxon_key][version].severity = copy.deepcopy(severity)

    def update_model_artifacts(
        self, taxon_key: int, version: int, artifacts: dict[str, Any]
    ) -> None:
        """Add derived artifacts (e.g. new scenario projections); the model itself is unchanged."""
        with self._lock:
            self._models[taxon_key][version].artifacts = copy.deepcopy(artifacts)

    # ------------------------------------------------ record annotations
    def add_annotation(self, ann: RecordAnnotation) -> RecordAnnotation:
        with self._lock:
            if ann.taxon_key not in self._species:
                raise NotFoundError(ann.taxon_key)
            self._annotations.append(copy.deepcopy(ann))
            return copy.deepcopy(ann)

    def list_annotations(self, taxon_key: int) -> list[RecordAnnotation]:
        with self._lock:
            out = [copy.deepcopy(a) for a in self._annotations if a.taxon_key == taxon_key]
            return sorted(out, key=lambda a: a.created_ts)

    # ------------------------------------------------------------ alerts
    def add_alert(self, alert: Alert) -> Alert:
        with self._lock:
            self._alerts.append(copy.deepcopy(alert))
            return copy.deepcopy(alert)

    def list_alerts(self, taxon_key: int | None = None, limit: int = 50) -> list[Alert]:
        with self._lock:
            out = [
                copy.deepcopy(a)
                for a in self._alerts
                if taxon_key is None or a.taxon_key == taxon_key
            ]
            out.sort(key=lambda a: a.created_ts, reverse=True)
            return out[:limit]

    def update_alert_deliveries(
        self, alert_id: uuid.UUID, deliveries: list[dict[str, Any]]
    ) -> None:
        with self._lock:
            for a in self._alerts:
                if a.alert_id == alert_id:
                    a.deliveries = copy.deepcopy(deliveries)
                    return
            raise NotFoundError(alert_id)

    def save_subscription(self, sub: AlertSubscription) -> AlertSubscription:
        with self._lock:
            self._subscriptions[sub.subscription_id] = copy.deepcopy(sub)
            return copy.deepcopy(sub)

    def list_subscriptions(self, taxon_key: int | None = None) -> list[AlertSubscription]:
        """All subscriptions, or those covering one species (its own + every-species ones)."""
        with self._lock:
            subs = [
                copy.deepcopy(s)
                for s in self._subscriptions.values()
                if taxon_key is None or s.taxon_key in (None, taxon_key)
            ]
            return sorted(subs, key=lambda s: s.created_ts)

    def delete_subscription(self, subscription_id: uuid.UUID) -> None:
        with self._lock:
            if self._subscriptions.pop(subscription_id, None) is None:
                raise NotFoundError(subscription_id)

    # --------------------------------------------------------- species lists
    def save_species_list(self, sl: SpeciesList) -> SpeciesList:
        with self._lock:
            self._species_lists[sl.list_id] = copy.deepcopy(sl)
            return copy.deepcopy(sl)

    def get_species_list(self, list_id: uuid.UUID) -> SpeciesList | None:
        with self._lock:
            sl = self._species_lists.get(list_id)
            return copy.deepcopy(sl) if sl else None

    def list_species_lists(self) -> list[SpeciesList]:
        with self._lock:
            return sorted(
                (copy.deepcopy(s) for s in self._species_lists.values()), key=lambda s: s.name
            )

    def delete_species_list(self, list_id: uuid.UUID) -> None:
        with self._lock:
            if self._species_lists.pop(list_id, None) is None:
                raise NotFoundError(list_id)

    # --------------------------------------------------------- jobs
    def create_job(self, job: Job) -> Job:
        with self._lock:
            self._jobs[job.job_id] = copy.deepcopy(job)
            return copy.deepcopy(job)

    def update_job(self, job_id: uuid.UUID, **fields: Any) -> Job:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise NotFoundError(job_id)
            job = replace(job, **fields, updated_ts=utcnow())
            self._jobs[job_id] = job
            return copy.deepcopy(job)

    def get_job(self, job_id: uuid.UUID) -> Job | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return copy.deepcopy(job) if job else None

    def list_jobs(self, taxon_key: int | None = None, limit: int = 20) -> list[Job]:
        with self._lock:
            jobs = [j for j in self._jobs.values() if taxon_key is None or j.taxon_key == taxon_key]
            jobs.sort(key=lambda j: j.created_ts, reverse=True)
            return [copy.deepcopy(j) for j in jobs[:limit]]

    def list_running_jobs(self) -> list[Job]:
        with self._lock:
            return [copy.deepcopy(j) for j in self._jobs.values() if j.status == JobStatus.RUNNING]

    def fail_stale_jobs(self, older_than: timedelta) -> list[int | None]:
        """Fail active jobs silent for longer than `older_than`; returns their taxon keys."""
        with self._lock:
            cutoff = utcnow() - older_than
            reaped: list[int | None] = []
            for jid, job in self._jobs.items():
                active = job.status in (JobStatus.QUEUED, JobStatus.RUNNING)
                if active and job.updated_ts < cutoff:
                    self._jobs[jid] = replace(
                        job, status=JobStatus.FAILED, message=STALE_JOB_MESSAGE, updated_ts=utcnow()
                    )
                    reaped.append(job.taxon_key)
            return reaped

    @contextmanager
    def try_task_lock(self, name: str) -> Iterator[bool]:
        with self._lock:
            lock = self._task_locks.setdefault(name, threading.Lock())
        acquired = lock.acquire(blocking=False)
        try:
            yield acquired
        finally:
            if acquired:
                lock.release()

    @contextmanager
    def species_lock(
        self, taxon_key: int, on_wait: Callable[[], None] | None = None
    ) -> Iterator[None]:
        with self._lock:
            lock = self._species_locks.setdefault(taxon_key, threading.Lock())
        if not lock.acquire(blocking=False):
            if on_wait is not None:
                on_wait()
            lock.acquire()
        try:
            yield
        finally:
            lock.release()

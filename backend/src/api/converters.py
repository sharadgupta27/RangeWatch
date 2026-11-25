"""Domain → API-schema conversion helpers."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from src.api.schemas import (
    ClimateVersionOut,
    HiresRegionOut,
    JobOut,
    ModelSummary,
    ModelVersionDetail,
    ModelVersionOut,
    NativeRangeOut,
    PredictorInfo,
    ReferenceDatasetOut,
    ReferenceEvaluationOut,
    SeverityResult,
    SpeciesSummary,
)
from src.config import Settings
from src.domain import (
    PREDICTOR_DESCRIPTIONS,
    PREDICTOR_GROUP_LABELS,
    Job,
    ModelVersionRecord,
    NativeRange,
    ReferenceDataset,
    SpeciesRecord,
    predictor_group,
)
from src.features.raster_sampler import BioclimMetadata
from src.modeling.native_range import validate_geojson_polygon
from src.persistence.repository import Repository


def _severity(mv: ModelVersionRecord | None) -> SeverityResult | None:
    return SeverityResult.model_validate(mv.severity) if mv and mv.severity else None


def species_summary(repo: Repository, sp: SpeciesRecord) -> SpeciesSummary:
    mv = repo.get_model_version(sp.taxon_key, sp.model_version) if sp.model_version else None
    sev = mv.severity if mv else None
    return SpeciesSummary(
        taxon_key=sp.taxon_key,
        scientific_name=sp.scientific_name,
        common_name=sp.common_name,
        thumbnail_url=sp.thumbnail_url,
        status=sp.status,
        n_occurrences_total=sp.n_occurrences_total,
        n_occurrences_native=sp.n_occurrences_native,
        n_pending_records=sp.n_pending_records,
        model_version=sp.model_version,
        model_trained_ts=sp.model_trained_ts,
        last_gbif_fetch_ts=sp.last_gbif_fetch_ts,
        retrain_needed=sp.retrain_needed,
        severity_score=sev["score_0_100"] if sev else None,
        model_type=mv.model_type if mv else None,
    )


def model_summary(repo: Repository, sp: SpeciesRecord) -> ModelSummary | None:
    if not sp.model_version:
        return None
    mv = repo.get_model_version(sp.taxon_key, sp.model_version)
    if mv is None:
        return None
    m = mv.metrics
    return ModelSummary(
        model_version=mv.model_version,
        model_type=mv.model_type,
        confidence_label=m["confidence_label"],
        trained_ts=mv.trained_ts,
        trigger=mv.trigger,
        auc_mean=m.get("auc_mean"),
        cbi_mean=m.get("cbi_mean"),
        tss_mean=m.get("tss_mean"),
        transferability_caveat=m["transferability_caveat"],
        severity=_severity(mv),
    )


def native_range_out(nr: NativeRange) -> NativeRangeOut:
    return NativeRangeOut(
        taxon_key=nr.taxon_key,
        geometry=validate_geojson_polygon(nr.geometry),
        status=nr.status,
        source=nr.source,
        note=nr.note,
        updated_ts=nr.updated_ts,
        confirmed_ts=nr.confirmed_ts,
    )


def job_out(job: Job) -> JobOut:
    return JobOut.model_validate(job)


def _version_fields(mv: ModelVersionRecord) -> dict[str, Any]:
    m = mv.metrics
    return {
        "model_version": mv.model_version,
        "model_type": mv.model_type,
        "confidence_label": m["confidence_label"],
        "trained_ts": mv.trained_ts,
        "trigger": mv.trigger,
        **{
            k: m.get(k)
            for k in ("auc_mean", "auc_std", "cbi_mean", "cbi_std", "tss_mean", "tss_std")
        },
        "n_presence": m["n_presence"],
        "n_background": m["n_background"],
        "n_cv_folds": m["n_cv_folds"],
        "feature_classes": m["feature_classes"],
        "beta_multiplier": m["beta_multiplier"],
        "severity_score": (mv.severity or {}).get("score_0_100"),
        "mlflow_run_id": mv.mlflow_run_id,
        "algorithm": m.get("algorithm", "maxent"),
        "threshold_rule": m.get("threshold_rule", "10th percentile training presence"),
        "reproducibility": m["reproducibility"],
    }


def model_version_out(mv: ModelVersionRecord) -> ModelVersionOut:
    return ModelVersionOut.model_validate(_version_fields(mv))


def model_version_detail(mv: ModelVersionRecord) -> ModelVersionDetail:
    m = mv.metrics
    return ModelVersionDetail.model_validate(
        {
            **_version_fields(mv),
            "threshold": m["threshold"],
            "thresholds": m.get("thresholds") or {},
            "cv_method": m["cv_method"],
            "predictors": m["predictors"],
            "variable_importance": m["variable_importance"],
            "folds": m["folds"],
            "tuning": m["tuning"],
            "projection": m["projection"],
            "transferability_caveat": m["transferability_caveat"],
            "severity": mv.severity,
            "n_records_by_effective_label": m["n_records_by_effective_label"],
            "crosschecks": list(mv.artifacts.get("crosschecks", {}).values()),
            "predictor_comparison": mv.artifacts.get("predictor_comparison"),
            "scenarios_unavailable": mv.artifacts.get("scenarios_unavailable") or {},
            "sampling_effort": m.get("sampling_effort"),
            "response_curves": m.get("response_curves"),
            "ensemble": m.get("ensemble"),
            "integrated": m.get("integrated"),
            "point_process": m.get("point_process"),
            "inferred_absences": m.get("inferred_absences"),
            "change_previous": m.get("change_previous"),
            "survey_priority": m.get("survey_priority"),
            "accessibility": m.get("accessibility"),
        }
    )


def reference_dataset_out(
    ds: ReferenceDataset, versions: list[ModelVersionRecord]
) -> ReferenceDatasetOut:
    # Each model version stores its own scores on every reference dataset (newest first).
    evaluations = []
    for mv in versions:
        entry = (mv.artifacts.get("independent_evaluation") or {}).get(ds.dataset_id)
        if entry:
            evaluations.append(
                ReferenceEvaluationOut.model_validate(
                    {**entry, "model_type": mv.model_type, "trained_ts": mv.trained_ts}
                )
            )
    return ReferenceDatasetOut.model_validate({**asdict(ds), "evaluations": evaluations})


def climate_version_out(meta: BioclimMetadata, settings: Settings) -> ClimateVersionOut:
    """An installed climate data version with its predictors, grouped for the UI."""
    family = meta.family
    name = {"worldclim": "WorldClim v2.1", "chelsa": "CHELSA V2.1"}.get(family, meta.source)
    detail = ", ".join(x for x in (meta.baseline, meta.resolution) if x)
    extras = []
    if meta.climate_layers:
        extras.append(f"+ {len(meta.climate_layers)} extra climate variables")
    if any(e.get("kind") == "soil" for e in meta.static_layers.values()):
        extras.append("+ soil")
    if extras:
        name = f"{name} {' '.join(extras)}"
    has_scenarios = bool(meta.scenarios)
    predictors = []
    for p in meta.predictor_bands:
        if p in meta.climate_layers:
            kind = "climate_layer"
            scen = set(meta.climate_layers[p].get("scenarios") or {})
            future = bool(scen & set(meta.scenarios)) if has_scenarios else None
        else:
            kind = "soil" if p in meta.static_layers else "climate_band"
            future = True if has_scenarios else None
        group = predictor_group(p)
        predictors.append(
            PredictorInfo(
                name=p,
                description=PREDICTOR_DESCRIPTIONS.get(p, p),
                group=group,
                group_label=PREDICTOR_GROUP_LABELS[group],
                kind=kind,
                future_available=future,
            )
        )
    return ClimateVersionOut(
        version=meta.version,
        family=family if family in ("worldclim", "chelsa") else "other",
        label=f"{name} ({detail})" if detail else name,
        source=meta.source,
        baseline_period=meta.baseline,
        resolution=meta.resolution,
        hires_resolutions=list(meta.hires),
        hires_regions=[
            HiresRegionOut(
                resolution=res,
                bbox=list(r.get("grid_bbox") or r["bbox"]),
                scenarios=list(meta.hires_scenarios(res)),
                source=r.get("source"),
            )
            for res, r in meta.hires_regions.items()
        ],
        scenarios=list(meta.scenarios),
        selected_predictors=list(meta.selected_predictors),
        predictors=predictors,
        citation=meta.citation,
        is_default=meta.version == settings.bioclim_version,
        is_crosscheck=meta.version == settings.crosscheck_bioclim_version,
    )

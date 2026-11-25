"""As-of backtesting of model-update policies (research question RQ1).

Does iteratively updating an SDM forecast range expansion better than a static model, and do
the extrapolation diagnostics predict where forecasts fail?

For each species and cutoff year the occurrence store is cut to the records observed up to the
cutoff (`event_date` year ≤ cutoff; undated records are left out and counted), a model is fitted
on that as-of snapshot with the production training code (`SpeciesPipeline.fit_model`: same
quality tests, annotations, effective range labels, Model A/B choice, thinning, background and
spatial block CV), and scored on the records observed afterwards. Three update policies are
compared over the same cutoffs:

* ``static``  — train once at the first cutoff, then frozen;
* ``fixed``   — retrain at every cutoff;
* ``trigger`` — replay the reviewed retrain rule at every cutoff (`delta_retrain_reason`: the
  new records since the previous check exceed `settings.retrain_delta_fraction` of the previous
  total, or at least `settings.envelope_min_outside_points` of them fall outside the current
  model's suitability envelope). The production threshold is reused, never changed.

Leakage control: the target-group background (GBIF map-API density) is requested through the
connector with a year range ending at the cutoff (`year=…,cutoff`); when that fails the
production fallback (uniform buffered background) is used and its reason logged. Training
uploads are not used (they carry no as-of provenance). Every training seed is logged.

Isolation: the backtest reads the repository through a read-only view — it never writes
`species_registry`, never creates a model version, and leaves occurrences untouched. Results go
to `artifacts/backtests/` and to a separate MLflow experiment ("backtest"), never registered.

    python -m src.orchestration.backtest run --species 2925303 [--cutoffs 2005 2010 2015 2020]
"""

from __future__ import annotations

import argparse
import json
import logging
import uuid
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from src.domain import BIOCLIM_BANDS, utcnow
from src.features.annotations import apply_exclusions, effective_annotations
from src.features.background_sampler import sample_buffered_background
from src.features.raster_sampler import BioclimStack
from src.modeling.evaluation import (
    EXTRAPOLATION_DIAGNOSTICS,
    extrapolation_diagnostics,
    forecast_skill,
    mess,
    new_cell_detection_rate,
    omission_by_extrapolation,
)
from src.modeling.maxent_trainer import TRANSFERABILITY_CAVEAT, TrainingResult
from src.orchestration.pipeline import (
    SpeciesPipeline,
    delta_retrain_reason,
    outside_envelope_mask,
)

log = logging.getLogger(__name__)

BACKTEST_DIR = "backtests"
MLFLOW_EXPERIMENT = "backtest"
POLICIES: tuple[str, ...] = ("static", "fixed", "trigger")
DEFAULT_CUTOFFS: tuple[int, ...] = (2005, 2010, 2015, 2020)
# Lower bound of the as-of effort window when the training code asks for no year filter.
EARLIEST_EFFORT_YEAR = 1600
# A new cell counts as "extrapolated" by consensus when a majority of the five diagnostics
# flag it (the same majority the projection summary reports).
CONSENSUS_MAJORITY = len(EXTRAPOLATION_DIAGNOSTICS) // 2 + 1
EVAL_BACKGROUND_SEED_OFFSET = 11

BACKTEST_CAVEATS: tuple[str, ...] = (
    TRANSFERABILITY_CAVEAT,
    "As-of is by observation date (event_date), not by publication date: records digitised "
    "or shared after a cutoff but observed before it count as known at that cutoff, so the "
    "replay is somewhat optimistic about what the system could have seen at the time.",
    "Range labels use the current confirmed native-range polygon and current expert "
    "annotations / data-quality references (hindsight the model would not have had).",
    "AUC and CBI treat background points as pseudo-absences; sensitivity and the new-cell "
    "detection rate measure omission only — a model predicting everything suitable scores 1.",
)


# ---------------------------------------------------------------- isolation wrappers
class ReadOnlyRepository:
    """The repository methods the as-of training needs, read-only. Training uploads are
    hidden (no as-of provenance); every other attribute raises, so a backtest can never write
    the registry, model versions or occurrences."""

    _READS = frozenset(
        {
            "get_species",
            "get_native_range",
            "list_annotations",
            "load_occurrences",
            "load_reference_records",
            "get_reference_dataset",
            "get_model_version",
            "list_model_versions",
        }
    )

    def __init__(self, repo: Any) -> None:
        self._repo = repo

    def list_reference_datasets(self, taxon_key: int) -> list[Any]:
        return []

    def __getattr__(self, name: str) -> Any:
        if name in self._READS:
            return getattr(self._repo, name)
        raise PermissionError(f"backtests are read-only: repository.{name} is not allowed")


class AsOfGbif:
    """GBIF connector view whose sampling-effort requests end at the cutoff year."""

    def __init__(self, gbif: Any, cutoff: int) -> None:
        self._gbif = gbif
        self.cutoff = int(cutoff)
        self.effort_queries: list[dict[str, Any]] = []

    def get_taxon(self, taxon_key: int) -> Any:
        return self._gbif.get_taxon(taxon_key)

    def fetch_effort_density(
        self,
        taxon_key: int,
        bbox: tuple[float, float, float, float],
        max_pixel_deg: float,
        basis_of_record: Any = None,
        years: tuple[int, int] | None = None,
    ) -> Any:
        start = EARLIEST_EFFORT_YEAR if years is None else int(years[0])
        end = self.cutoff if years is None else min(int(years[1]), self.cutoff)
        window = (min(start, end), end)
        self.effort_queries.append({"taxon_key": taxon_key, "years": list(window)})
        return self._gbif.fetch_effort_density(
            taxon_key,
            bbox,
            max_pixel_deg=max_pixel_deg,
            basis_of_record=basis_of_record,
            years=window,
        )

    def __getattr__(self, name: str) -> Any:
        # Occurrence/absence searches and downloads are not part of an as-of fit.
        raise PermissionError(f"backtests do not call GBIF.{name}")


# ---------------------------------------------------------------- data preparation
def occurrence_years(event_date: pd.Series) -> pd.Series:
    """Observation year per record (NaN when undated or unparseable)."""
    return pd.to_datetime(event_date.astype("string"), errors="coerce").dt.year


def grid_cell_ids(lon: np.ndarray, lat: np.ndarray, stack: BioclimStack) -> np.ndarray:
    """Index of the climate-grid cell holding each point (row-major)."""
    t = stack.transform
    col = np.floor((np.asarray(lon, "float64") - t.c) / t.a).astype("int64")
    row = np.floor((np.asarray(lat, "float64") - t.f) / t.e).astype("int64")
    return row * int(stack.width) + col


@dataclass
class SpeciesData:
    taxon_key: int
    stack: BioclimStack
    region: dict[str, Any] | None
    occ: pd.DataFrame  # dated records with predictors sampled (training input)
    year: np.ndarray  # observation year of each `occ` row
    clean: np.ndarray  # passes the data-quality tests and annotation exclusions
    cell: np.ndarray  # climate-grid cell of each `occ` row
    n_total: int
    n_undated: int


def prepare_species(pipeline: SpeciesPipeline, taxon_key: int) -> SpeciesData:
    species = pipeline.repo.get_species(taxon_key)
    assert species is not None
    stack, region = pipeline.training_stack(species)
    occ = pipeline.repo.load_occurrences(taxon_key)
    n_total = len(occ)
    year = occurrence_years(occ["event_date"]) if n_total else pd.Series(dtype="float64")
    dated = year.notna().to_numpy()
    occ = occ[dated].reset_index(drop=True)
    year = year[dated].astype("int64").to_numpy()
    # Same feature table as SpeciesPipeline.extract_features, without writing anything back.
    feats = stack.sample(occ["longitude"], occ["latitude"], stack.predictor_bands)
    occ = occ.drop(columns=[c for c in BIOCLIM_BANDS if c in occ.columns]).join(feats)
    occ["bioclim_version"] = stack.version
    # Evaluation records: the same quality tests and expert exclusions as training (judged
    # on all dated records with climate data).
    bands = list(stack.metadata.selected_predictors or stack.predictor_bands)
    has_x = ~occ[bands].isna().any(axis=1).to_numpy()
    clean = np.zeros(len(occ), dtype=bool)
    if has_x.any():
        sub = occ[has_x].reset_index(drop=True)
        quality = pipeline.assess_quality(sub, bands, stack)
        annotations = effective_annotations(pipeline.repo.list_annotations(taxon_key))
        excluded, _ = apply_exclusions(sub, quality.excluded, annotations)
        clean[np.flatnonzero(has_x)] = ~np.asarray(excluded, dtype=bool)
    return SpeciesData(
        taxon_key=taxon_key,
        stack=stack,
        region=region,
        occ=occ,
        year=year,
        clean=clean,
        cell=grid_cell_ids(occ["longitude"], occ["latitude"], stack),
        n_total=n_total,
        n_undated=int((~dated).sum()),
    )


# ---------------------------------------------------------------- as-of training
@dataclass
class AsOfModel:
    cutoff: int
    result: TrainingResult | None
    info: dict[str, Any]


def train_as_of(
    pipeline: SpeciesPipeline, data: SpeciesData, nr: Any, cutoff: int, tune: bool | None
) -> AsOfModel:
    """Fit the production training recipe on the records observed up to `cutoff`."""
    cfg = pipeline.training_config
    overrides: dict[str, Any] = {}
    if cfg.algorithm != "maxent":
        # Ensembles / integrated / point-process models need pseudo-absences, survey uploads
        # or effort offsets with no clean as-of definition; the backtest compares MaxEnt.
        overrides["algorithm"] = "maxent"
    if tune is not None:
        overrides["tune"] = tune
    gbif = AsOfGbif(pipeline.gbif, cutoff)
    bt = replace(
        pipeline,
        repo=ReadOnlyRepository(pipeline.repo),
        gbif=gbif,
        inat=None,
        bulletin=None,
        training_config=replace(cfg, **overrides) if overrides else cfg,
        settings=pipeline.settings.model_copy(update={"inferred_absence_check": False}),
        progress=lambda *_: None,
    )
    occ = data.occ[data.year <= cutoff].reset_index(drop=True)
    base: dict[str, Any] = {
        "cutoff": cutoff,
        "n_records_as_of": len(occ),
        **({"config_overrides": overrides} if overrides else {}),
    }
    try:
        result, info = bt.fit_model(occ, nr, data.stack, data.region)
    except Exception as exc:  # too few records at an early cutoff is an expected outcome
        log.info("Backtest fit at %s skipped: %s", cutoff, exc)
        return AsOfModel(cutoff, None, {**base, "status": "skipped", "reason": str(exc)})
    background = info.get("background") or {}
    return AsOfModel(
        cutoff,
        result,
        {
            **base,
            "status": "trained",
            "model_type": result.model_type,
            "n_presences": result.n_presence,
            "n_background": result.n_background,
            "threshold": round(float(result.threshold), 6),
            "threshold_rule": result.threshold_rule,
            "feature_classes": result.feature_classes,
            "beta_multiplier": result.beta_multiplier,
            "cv_auc_mean": _num(result.cv_summary.get("auc_mean")),
            "cv_cbi_mean": _num(result.cv_summary.get("cbi_mean")),
            "background_method": background.get("method", result.background_method),
            "background_fallback_reason": background.get("fallback_reason"),
            "effort_queries": gbif.effort_queries,
            "seeds": info.get("seeds", {}),
            "predictors": list(result.predictors),
        },
    )


# ---------------------------------------------------------------- evaluation
def _num(v: Any) -> float | None:
    return round(float(v), 4) if v is not None and np.isfinite(v) else None


def _predict(result: TrainingResult, x: pd.DataFrame) -> np.ndarray:
    if not len(x):
        return np.zeros(0)
    xx = x[result.predictors]
    ok = ~xx.isna().any(axis=1).to_numpy()
    out = np.full(len(x), np.nan)
    if ok.any():
        out[ok] = np.asarray(result.model.predict(xx[ok]), dtype="float64").ravel()
    return out


def evaluate_window(
    model: AsOfModel,
    data: SpeciesData,
    cutoff: int,
    end: int | None,
    background: pd.DataFrame,
) -> dict[str, Any]:
    """Forecast skill of `model` on the clean records observed in (cutoff, end]."""
    assert model.result is not None
    res = model.result
    later = data.clean & (data.year > cutoff) & (data.year <= (end or 10_000))
    known_cells = set(data.cell[data.clean & (data.year <= cutoff)].tolist())
    x = data.occ[later].reset_index(drop=True)
    pred = _predict(res, x)
    skill = forecast_skill(pred, _predict(res, background), res.threshold)
    # Newly occupied cells: one row per cell (records in a cell share its climate).
    cells = data.cell[later]
    first = pd.Series(np.arange(len(cells))).groupby(cells).first().to_numpy()
    new = np.array([c not in known_cells for c in cells[first]], dtype=bool)
    new_rows = first[new]
    new_pred = pred[new_rows]
    out: dict[str, Any] = {
        "window": [cutoff, end],
        "n_records": int(later.sum()),
        "n_cells": len(first),
        **skill,
        "n_new_cells": int(new.sum()),
        "new_cell_detection_rate": _num(new_cell_detection_rate(new_pred, res.threshold)),
        "extrapolation": None,
    }
    finite = np.isfinite(new_pred)
    if finite.any():
        xn = x.iloc[new_rows[finite]][res.predictors].to_numpy("float64")
        mess_v, _ = mess(res.mess_reference, xn)
        ext: dict[str, Any] = {
            "mess": omission_by_extrapolation(new_pred[finite], res.threshold, mess_v < 0)
        }
        if res.extrapolation_reference is not None:
            diag = extrapolation_diagnostics(res.extrapolation_reference, xn, mess_v)
            ext["consensus"] = omission_by_extrapolation(
                new_pred[finite], res.threshold, diag.consensus >= CONSENSUS_MAJORITY
            )
        out["extrapolation"] = ext
    return out


def evaluation_background(
    pipeline: SpeciesPipeline, data: SpeciesData, seed: int, n: int
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """One uniform buffered background around every clean dated record — the same for every
    policy and cutoff, so their AUC/CBI are comparable."""
    cfg = pipeline.training_config
    pts = data.occ[data.clean]
    bg = sample_buffered_background(
        pts["longitude"],
        pts["latitude"],
        data.stack,
        n,
        cfg.background_buffer_km,
        seed,
        list(data.stack.predictor_bands),
    )
    return bg.features.reset_index(drop=True), {
        "method": bg.method,
        "n": len(bg.features),
        "buffer_km": cfg.background_buffer_km,
        "seed": seed,
    }


# ---------------------------------------------------------------- policies
def replay_policy(
    policy: str,
    cutoffs: list[int],
    models: dict[int, AsOfModel],
    data: SpeciesData,
    pipeline: SpeciesPipeline,
) -> list[dict[str, Any]]:
    """Which model each policy has in use after its decision at each cutoff, and why.

    Every policy starts with the first cutoff at which a model can be fitted (an early cutoff
    may have too few records). `trigger` then replays the production rule at each later
    cutoff: the delta is every dated record observed since the previous check (unfiltered, as
    the pipeline counts stored records); the envelope test uses the model in use."""
    steps: list[dict[str, Any]] = []
    current: AsOfModel | None = None
    prev: int | None = None
    for c in cutoffs:
        cand = models[c]
        retrained, reason = False, None
        if current is None:
            reason = "initial training"
            if cand.result is not None:
                current, retrained = cand, True
            else:
                reason += f" (fit skipped: {cand.info.get('reason')})"
        elif policy == "fixed":
            reason = "scheduled retrain (fixed policy)"
            if cand.result is not None:
                current, retrained = cand, True
            else:
                reason += f" (fit skipped: {cand.info.get('reason')})"
        elif policy == "trigger" and prev is not None:
            window = (data.year > prev) & (data.year <= c)
            n_new = int(window.sum())
            prev_total = int((data.year <= prev).sum())
            n_out = 0
            if n_new and current.result is not None:
                suit = _predict(current.result, data.occ[window])
                n_out = int(outside_envelope_mask(suit, current.result.threshold).sum())
            outside = n_out >= pipeline.settings.envelope_min_outside_points
            rule = (
                delta_retrain_reason(
                    n_new, prev_total, outside, pipeline.settings.retrain_delta_fraction
                )
                if n_new
                else None
            )
            if rule is not None and cand.result is not None:
                current, retrained = cand, True
                reason = rule
            elif rule is not None:
                reason = f"{rule} (fit skipped: {cand.info.get('reason')})"
            elif n_new:
                reason = f"minor update: {n_new} new records, {n_out} outside the envelope"
            else:
                reason = "no new records"
        steps.append(
            {
                "cutoff": c,
                "model_cutoff": current.cutoff if current is not None else None,
                "retrained": retrained,
                "decision": reason or "frozen (static policy)",
            }
        )
        prev = c
    return steps


def _mean(values: list[Any]) -> float | None:
    vals = [float(v) for v in values if v is not None and np.isfinite(v)]
    return round(float(np.mean(vals)), 4) if vals else None


SUMMARY_KEYS: tuple[str, ...] = (
    "mean_auc_next",
    "mean_cbi_next",
    "mean_sensitivity_next",
    "mean_new_cell_detection_next",
    "mean_omission_mess_extrapolated",
    "mean_omission_mess_not_extrapolated",
)


def _policy_summary(steps: list[dict[str, Any]]) -> dict[str, Any]:
    def nxt(key: str) -> list[Any]:
        return [(s.get("next") or {}).get(key) for s in steps]

    def ext(key: str) -> list[Any]:
        return [
            (((s.get("next") or {}).get("extrapolation") or {}).get("mess") or {}).get(key)
            for s in steps
        ]

    return {
        "n_retrains": sum(bool(s["retrained"]) for s in steps),
        "retrain_cutoffs": [s["cutoff"] for s in steps if s["retrained"]],
        "mean_auc_next": _mean(nxt("auc")),
        "mean_cbi_next": _mean(nxt("cbi")),
        "mean_sensitivity_next": _mean(nxt("sensitivity")),
        "mean_new_cell_detection_next": _mean(nxt("new_cell_detection_rate")),
        "mean_omission_mess_extrapolated": _mean(ext("omission_extrapolated")),
        "mean_omission_mess_not_extrapolated": _mean(ext("omission_not_extrapolated")),
    }


# ---------------------------------------------------------------- species / report
def backtest_species(
    pipeline: SpeciesPipeline,
    taxon_key: int,
    cutoffs: list[int],
    policies: list[str],
    tune: bool | None = None,
) -> dict[str, Any]:
    species = pipeline.repo.get_species(taxon_key)
    entry: dict[str, Any] = {
        "taxon_key": taxon_key,
        "scientific_name": species.scientific_name if species else None,
    }
    if species is None:
        return {**entry, "status": "skipped", "reason": "species not in the registry"}
    nr = pipeline.repo.get_native_range(taxon_key)
    if nr is None or nr.status != "confirmed":
        # Constraint 6: never train on an unreviewed native-range polygon.
        return {**entry, "status": "skipped", "reason": "native range not confirmed"}
    data = prepare_species(pipeline, taxon_key)
    models: dict[int, AsOfModel] = {}
    for i, c in enumerate(cutoffs):
        pipeline.progress(
            "backtest", 0.05 + 0.7 * i / len(cutoffs), f"{species.scientific_name}: as of {c}"
        )
        models[c] = train_as_of(pipeline, data, nr, c, tune)
    cfg = pipeline.training_config
    bg_seed = cfg.seed + EVAL_BACKGROUND_SEED_OFFSET
    background, bg_info = evaluation_background(
        pipeline, data, bg_seed, min(cfg.n_background, 10_000)
    )
    latest = int(data.year.max()) if len(data.year) else None
    cache: dict[tuple[int, int, int | None], dict[str, Any]] = {}

    def scored(m: AsOfModel, c: int, end: int | None) -> dict[str, Any]:
        key = (m.cutoff, c, end)
        if key not in cache:
            cache[key] = evaluate_window(m, data, c, end, background)
        return cache[key]

    policy_out = []
    for policy in policies:
        steps = replay_policy(policy, cutoffs, models, data, pipeline)
        for i, s in enumerate(steps):
            c = s["cutoff"]
            m = models.get(s["model_cutoff"]) if s["model_cutoff"] is not None else None
            end = cutoffs[i + 1] if i + 1 < len(cutoffs) else latest
            if m is None or m.result is None:
                s["next"] = s["all_later"] = None
                continue
            s["next"] = scored(m, c, end)
            s["all_later"] = scored(m, c, None)
        policy_out.append({"policy": policy, "steps": steps, **_policy_summary(steps)})
    trained = any(m.result is not None for m in models.values())
    return {
        **entry,
        "status": "evaluated" if trained else "no_model",
        "n_records_total": data.n_total,
        "n_undated_excluded": data.n_undated,
        "n_dated_clean": int(data.clean.sum()),
        "latest_record_year": latest,
        "bioclim_version": data.stack.version,
        "evaluation_background": bg_info,
        "models": [m.info for m in models.values()],
        "policies": policy_out,
    }


def _summary(species: list[dict[str, Any]], policies: list[str]) -> list[dict[str, Any]]:
    out = []
    for policy in policies:
        rows = [p for sp in species for p in sp.get("policies", []) if p["policy"] == policy]
        out.append(
            {
                "policy": policy,
                "n_species": len(rows),
                "total_retrains": sum(r["n_retrains"] for r in rows),
                **{k: _mean([r[k] for r in rows]) for k in SUMMARY_KEYS},
            }
        )
    return out


def normalise_request(request: dict[str, Any]) -> dict[str, Any]:
    cutoffs = sorted({int(c) for c in request.get("cutoffs") or DEFAULT_CUTOFFS})
    wanted = request.get("policies") or POLICIES
    return {
        "taxon_keys": [int(k) for k in request["taxon_keys"]],
        "cutoffs": cutoffs,
        "policies": [p for p in POLICIES if p in wanted],
        "tune": request.get("tune"),
    }


def run_backtest(pipeline: SpeciesPipeline, request: dict[str, Any]) -> dict[str, Any]:
    req = normalise_request(request)
    species = []
    for key in req["taxon_keys"]:
        try:
            species.append(
                backtest_species(pipeline, key, req["cutoffs"], req["policies"], req["tune"])
            )
        except Exception as exc:  # one species must not abort the run
            log.exception("Backtest failed for %s", key)
            species.append(
                {"taxon_key": key, "status": "error", "reason": f"{type(exc).__name__}: {exc}"}
            )
    s = pipeline.settings
    report: dict[str, Any] = {
        "backtest_id": uuid.uuid4().hex[:12],
        "created_ts": utcnow().isoformat(),
        "request": req,
        "trigger_rule": {
            "retrain_delta_fraction": s.retrain_delta_fraction,
            "envelope_min_outside_points": s.envelope_min_outside_points,
            "mode_replayed": "envelope",
            "production_mode": s.retrain_trigger_mode,
            "rule": "retrain when the records observed since the previous check exceed the "
            "delta fraction of the previous total, or enough of them fall outside the "
            "suitability envelope of the model in use (CLAUDE.md contract)",
        },
        "species": species,
        "summary": _summary(species, req["policies"]),
        "caveats": list(BACKTEST_CAVEATS),
        "transferability_caveat": TRANSFERABILITY_CAVEAT,
    }
    store_report(pipeline, report)
    pipeline.progress("done", 1.0, f"Backtest of {len(species)} species stored")
    return report


def store_report(pipeline: SpeciesPipeline, report: dict[str, Any]) -> None:
    """Report artifact (latest + by id) and a run in the separate MLflow experiment."""
    out = pipeline.artifacts.local_path(BACKTEST_DIR)
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, default=str)
    path = out / f"{report['backtest_id']}.json"
    path.write_text(text, encoding="utf-8")
    (out / "latest.json").write_text(text, encoding="utf-8")
    log_run = getattr(pipeline.registry, "log_backtest_run", None)
    if log_run is None:
        return
    try:
        log_run(
            MLFLOW_EXPERIMENT,
            run_name=f"backtest-{report['backtest_id']}",
            params={
                "cutoffs": report["request"]["cutoffs"],
                "policies": report["request"]["policies"],
                "taxon_keys": report["request"]["taxon_keys"],
                **{f"trigger_{k}": v for k, v in report["trigger_rule"].items() if k != "rule"},
            },
            metrics={
                f"{row['policy']}_{k}": float(row[k])
                for row in report["summary"]
                for k in ("total_retrains", "mean_cbi_next", "mean_new_cell_detection_next")
                if row[k] is not None
            },
            tags={"kind": "backtest", "backtest_id": report["backtest_id"]},
            artifact_paths=[path],
        )
    except Exception as exc:  # tracking is best-effort; the report artifact is the record
        log.warning("MLflow backtest logging failed: %s", exc)


def main() -> None:
    from src.orchestration.factory import build_pipeline

    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--species", type=int, nargs="+", required=True, help="taxon keys")
    r.add_argument("--cutoffs", type=int, nargs="*", default=list(DEFAULT_CUTOFFS))
    r.add_argument("--policies", nargs="*", default=list(POLICIES), choices=POLICIES)
    args = ap.parse_args()
    report = run_backtest(
        build_pipeline(),
        {"taxon_keys": args.species, "cutoffs": args.cutoffs, "policies": args.policies},
    )
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()

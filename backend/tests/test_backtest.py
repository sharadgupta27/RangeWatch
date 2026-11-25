"""As-of backtest (RQ1) on the synthetic world: metrics, policy replay, isolation, API."""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from datetime import date

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api import deps
from src.api.main import create_app
from src.api.schemas import BacktestReport
from src.domain import SpeciesRecord
from src.modeling.evaluation import (
    forecast_skill,
    new_cell_detection_rate,
    omission_by_extrapolation,
    sensitivity_at_threshold,
)
from src.orchestration import backtest as bt
from src.orchestration.pipeline import delta_retrain_reason, outside_envelope_mask
from src.persistence.artifact_store import ArtifactStore
from src.persistence.repository import InMemoryRepository
from tests.conftest import TAXON_KEY, FakeGbif, FakeInat, box_records
from tests.test_api import RecordingQueue
from tests.test_pipeline import confirm_native, make_pipeline


# ------------------------------------------------------------------ metric functions
def test_sensitivity_and_new_cell_detection():
    pred = np.array([0.1, 0.5, 0.9, np.nan])
    assert sensitivity_at_threshold(pred, 0.5) == pytest.approx(2 / 3)
    assert new_cell_detection_rate(pred, 0.95) == 0.0
    assert np.isnan(sensitivity_at_threshold(np.array([np.nan]), 0.5))


def test_forecast_skill_needs_enough_presences():
    rng = np.random.default_rng(0)
    bg = rng.uniform(0, 1, 2000)
    good = forecast_skill(rng.beta(5, 1.5, 200), bg, 0.5)
    assert good["auc"] > 0.7 and good["cbi"] > 0.5 and good["n_presences"] == 200
    few = forecast_skill(np.array([0.9, 0.8]), bg, 0.5)
    assert few["auc"] is None and few["cbi"] is None and few["sensitivity"] == 1.0


def test_omission_by_extrapolation_splits_inside_and_outside():
    pred = np.array([0.1, 0.2, 0.9, 0.8, 0.9, 0.1, np.nan])
    flag = np.array([True, True, True, False, False, False, True])
    out = omission_by_extrapolation(pred, 0.5, flag)
    assert out["n_extrapolated"] == 3 and out["n_not_extrapolated"] == 3
    assert out["omission_extrapolated"] == pytest.approx(2 / 3, abs=1e-4)
    assert out["omission_not_extrapolated"] == pytest.approx(1 / 3, abs=1e-4)
    assert out["omission_ratio"] == pytest.approx(2.0, abs=1e-3)
    none = omission_by_extrapolation(pred[:3], 0.5, np.ones(3, dtype=bool))
    assert none["omission_not_extrapolated"] is None and none["omission_ratio"] is None


def test_retrain_rule_helpers_match_contract():
    assert delta_retrain_reason(6, 100, False, 0.05).startswith("delta 6 records")
    assert delta_retrain_reason(5, 100, False, 0.05) is None  # exactly 5 % is not > 5 %
    assert delta_retrain_reason(1, 100, True, 0.05) == "new records outside suitability envelope"
    assert delta_retrain_reason(1, 0, False, 0.05) is not None  # no previous records
    mask = outside_envelope_mask(np.array([0.1, 0.6, np.nan]), 0.5)
    assert mask.tolist() == [True, False, False]


# ------------------------------------------------------------------ isolation wrappers
def test_as_of_gbif_clamps_effort_years_to_cutoff():
    gbif = FakeGbif(initial=[])
    view = bt.AsOfGbif(gbif, 2010)
    view.fetch_effort_density(408, (0, 30, 10, 40), max_pixel_deg=1.0)
    view.fetch_effort_density(408, (0, 30, 10, 40), max_pixel_deg=1.0, years=(1990, 2020))
    assert [f["years"] for f in gbif.effort_filters] == [
        (bt.EARLIEST_EFFORT_YEAR, 2010),
        (1990, 2010),
    ]
    with pytest.raises(PermissionError):
        view.search_occurrences(TAXON_KEY)


def test_read_only_repository_blocks_writes():
    view = bt.ReadOnlyRepository(InMemoryRepository())
    assert view.get_species(1) is None
    assert view.list_reference_datasets(1) == []
    for name in ("update_species", "add_model_version", "append_occurrences", "fill_features"):
        with pytest.raises(PermissionError):
            getattr(view, name)


# ------------------------------------------------------------------ end-to-end
def dated(records, years):
    return [replace(r, event_date=date(years[i % len(years)], 6, 1)) for i, r in enumerate(records)]


def expansion_records():
    """Native core known by 2005, native spread 2006–10, a jump to America 2011–15, a trickle
    of core records 2016–20 (below the 5 % delta) and a few undated records."""
    early = dated(box_records(220, (0, 40), (35, 55), 1, seed=1), range(1995, 2005))
    spread = dated(box_records(150, (5, 40), (32, 58), 1_000, seed=3), range(2006, 2011))
    jump = dated(
        box_records(80, (-100, -80), (35, 50), 10_000, label="introduced", seed=2),
        range(2011, 2016),
    )
    trickle = dated(box_records(4, (15, 25), (42, 48), 20_000, seed=4), range(2016, 2021))
    undated = [replace(r, event_date=None) for r in box_records(7, (0, 40), (35, 55), 30_000)]
    return early + spread + jump + trickle + undated


@pytest.fixture
def ready(settings):
    p = make_pipeline(settings, FakeGbif(initial=expansion_records()), FakeInat())
    p.run(TAXON_KEY)  # ingest + draft polygon; no production model
    confirm_native(p)
    return p


def test_backtest_replays_policies_without_touching_production(ready):
    p = ready
    before = copy.deepcopy(p.repo.get_species(TAXON_KEY))
    n_occ = len(p.repo.load_occurrences(TAXON_KEY))
    p.gbif.effort_filters.clear()

    report = bt.run_backtest(p, {"taxon_keys": [TAXON_KEY], "cutoffs": [2015, 2005, 2010, 2020]})

    # Isolation: no registry change, no model version, no occurrence change, no MLflow
    # model version — only a run in the separate backtest experiment.
    assert p.repo.get_species(TAXON_KEY) == before
    assert p.repo.list_model_versions(TAXON_KEY) == []
    assert len(p.repo.load_occurrences(TAXON_KEY)) == n_occ
    assert p.registry.logged == []
    assert [b["experiment"] for b in p.registry.backtests] == ["backtest"]

    # As-of background: every effort request ended at its model's cutoff.
    sp = report["species"][0]
    assert sp["status"] == "evaluated"
    assert sp["n_undated_excluded"] == 7
    for m in sp["models"]:
        assert m["status"] == "trained", m
        assert m["seeds"]["background_sampling"] and m["seeds"]["cv_fold_assignment"] >= 0
        for q in m["effort_queries"]:
            assert q["years"][1] <= m["cutoff"]
    assert all(f["years"] is not None for f in p.gbif.effort_filters)
    assert [m["cutoff"] for m in sp["models"]] == [2005, 2010, 2015, 2020]
    assert sp["models"][0]["n_records_as_of"] == 220

    policies = {x["policy"]: x for x in sp["policies"]}
    assert policies["static"]["n_retrains"] == 1
    assert {s["model_cutoff"] for s in policies["static"]["steps"]} == {2005}
    assert policies["fixed"]["n_retrains"] == 4
    trig = policies["trigger"]
    # 2010 and 2015 exceed the 5 % delta; the 2016–20 trickle (4 records) does not — it
    # retrains only if one of them falls outside the envelope of the model in use.
    assert trig["retrain_cutoffs"][:3] == [2005, 2010, 2015]
    assert trig["steps"][1]["decision"].startswith("delta 150 records")
    last = trig["steps"][3]
    assert last["retrained"] == last["decision"].startswith("new records outside")

    # The 2005 model forecast the 2006–10 window; the static model misses the America jump.
    nxt = policies["static"]["steps"][1]["next"]  # window (2010, 2015]
    assert nxt["n_new_cells"] > 0 and nxt["extrapolation"] is not None
    assert 0 <= nxt["new_cell_detection_rate"] <= 1
    assert policies["static"]["steps"][0]["next"]["window"] == [2005, 2010]
    assert policies["static"]["steps"][3]["all_later"]["window"] == [2020, None]

    # The report validates against the API contract and is stored as the latest artifact.
    BacktestReport.model_validate(report)
    stored = json.loads(p.artifacts.local_path("backtests/latest.json").read_text())
    assert stored["backtest_id"] == report["backtest_id"]
    assert {r["policy"] for r in report["summary"]} == {"static", "fixed", "trigger"}
    assert report["transferability_caveat"]


def test_backtest_skips_species_without_confirmed_range(settings):
    p = make_pipeline(settings, FakeGbif(initial=expansion_records()))
    p.run(TAXON_KEY)  # draft polygon only
    report = bt.run_backtest(p, {"taxon_keys": [TAXON_KEY, 42]})
    status = {s["taxon_key"]: (s["status"], s["reason"]) for s in report["species"]}
    assert status[TAXON_KEY] == ("skipped", "native range not confirmed")
    assert status[42] == ("skipped", "species not in the registry")


def test_early_cutoff_without_enough_records_is_skipped(ready):
    report = bt.run_backtest(
        ready, {"taxon_keys": [TAXON_KEY], "cutoffs": [1990, 2005], "policies": ["static"]}
    )
    sp = report["species"][0]
    first = sp["models"][0]
    assert first["status"] == "skipped" and first["n_records_as_of"] == 0
    steps = sp["policies"][0]["steps"]
    assert steps[0]["model_cutoff"] is None and steps[0]["next"] is None
    assert steps[1]["retrained"] and steps[1]["model_cutoff"] == 2005


# ------------------------------------------------------------------ API
class BacktestQueue(RecordingQueue):
    def enqueue_backtest(self, job_id: str, request: dict) -> None:
        self.calls.append(("backtest", job_id, request))


@pytest.fixture
def api(settings):
    repo = InMemoryRepository()
    repo.create_species(SpeciesRecord(taxon_key=TAXON_KEY, scientific_name="Testus invasivus"))
    artifacts = ArtifactStore(settings.artifact_root, "/data/artifacts")
    app = create_app()
    queue = BacktestQueue()
    app.dependency_overrides[deps.repository_dep] = lambda: repo
    app.dependency_overrides[deps.queue_dep] = lambda: queue
    app.dependency_overrides[deps.settings_dep] = lambda: settings
    app.dependency_overrides[deps.artifacts_dep] = lambda: artifacts
    c = TestClient(app)
    c.queue = queue  # type: ignore[attr-defined]
    c.artifacts = artifacts  # type: ignore[attr-defined]
    return c


def test_backtest_api_enqueues_and_serves_report(api, ready):
    assert api.get("/validation/backtest").status_code == 404
    r = api.post("/validation/backtest", json={"taxon_keys": [TAXON_KEY]})
    assert r.status_code == 202 and r.json()["kind"] == "backtest"
    kind, _, request = api.queue.calls[-1]
    assert kind == "backtest" and request["cutoffs"] == [2005, 2010, 2015, 2020]
    assert request["policies"] == ["static", "fixed", "trigger"]

    assert api.post("/validation/backtest", json={"taxon_keys": [999]}).status_code == 404
    bad = api.post("/validation/backtest", json={"taxon_keys": [TAXON_KEY], "cutoffs": [3000]})
    assert bad.status_code == 422
    bad = api.post("/validation/backtest", json={"taxon_keys": [TAXON_KEY], "policies": ["x"]})
    assert bad.status_code == 422

    # The pipeline and the API share the artifact root: the stored report is served.
    report = bt.run_backtest(
        ready, {"taxon_keys": [TAXON_KEY], "cutoffs": [2005, 2010], "policies": ["static"]}
    )
    got = api.get("/validation/backtest")
    assert got.status_code == 200 and got.json()["backtest_id"] == report["backtest_id"]

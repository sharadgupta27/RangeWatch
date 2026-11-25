"""Multi-GCM ensemble outputs: between-GCM spread, range-change metrics (area, centroid and
elevational shift), GCM × SSP variance partitioning, the elevation layer, API and bulletin.

Small synthetic rasters only; no network."""

from __future__ import annotations

import json

import numpy as np
import pytest
import rasterio
from fastapi.testclient import TestClient
from rasterio.transform import from_origin

from src.api import deps
from src.api.main import create_app
from src.bulletin.generator import BulletinGenerator, climate_change_context
from src.config import Settings
from src.features.bioclim_store import add_elevation
from src.features.raster_sampler import (
    ELEVATION_LAYER,
    METADATA_FILENAME,
    STACK_FILENAME,
    auxiliary_layer_path,
    cell_area_km2,
)
from src.modeling.climate_change import (
    anova_partition,
    area_weighted_centroid,
    balanced_design,
    bearing_label,
    describe_scenario_name,
    gcm_spread,
    geodesic_shift,
    range_change_metrics,
    variance_partition,
)
from src.orchestration.pipeline import Decision
from tests.conftest import (
    BIOCLIM_VERSION,
    TAXON_KEY,
    FakeGbif,
    FakeInat,
    add_synthetic_scenario,
    build_stack,
)
from tests.test_pipeline import confirm_native, initial_records, make_pipeline

ND = -9999.0


def _raster(path, arr, dtype="float32", nodata=ND, origin=(0.0, 10.0), res=1.0):
    profile = dict(
        driver="GTiff",
        width=arr.shape[1],
        height=arr.shape[0],
        count=1,
        dtype=dtype,
        crs="EPSG:4326",
        transform=from_origin(origin[0], origin[1], res, res),
        nodata=nodata,
    )
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr.astype(dtype), 1)
    return path


def _read(path):
    with rasterio.open(path) as src:
        return src.read(1)


# ------------------------------------------------------------------ pure helpers
def test_anova_partition_recovers_additive_effects_and_sums_to_total():
    rng = np.random.default_rng(0)
    n = 50
    g = rng.normal(0, 1.0, (3, 1, n))  # 3 GCMs
    s = rng.normal(0, 2.0, (1, 2, n))  # 2 SSPs
    y = 0.5 + g + s  # purely additive: no interaction
    ss = anova_partition(y, ["gcm", "ssp"])
    assert np.allclose(ss["residual"], 0, atol=1e-10)
    assert np.allclose(ss["gcm"] + ss["ssp"] + ss["residual"], ss["total"])
    # SS_gcm = n_ssp × Σ (g_i − ḡ)², SS_ssp = n_gcm × Σ (s_j − s̄)²
    assert np.allclose(ss["gcm"], 2 * ((g[:, 0] - g[:, 0].mean(axis=0)) ** 2).sum(axis=0))
    assert np.allclose(ss["ssp"], 3 * ((s[0] - s[0].mean(axis=0)) ** 2).sum(axis=0))
    # an interaction ends up in the residual
    y2 = y.copy()
    y2[0, 0] += 1.0
    y2[0, 1] -= 1.0
    ss2 = anova_partition(y2, ["gcm", "ssp"])
    assert (ss2["residual"] > 0.1).all()
    assert np.allclose(ss2["gcm"] + ss2["ssp"] + ss2["residual"], ss2["total"])


def test_anova_partition_supports_a_model_parameter_factor():
    rng = np.random.default_rng(1)
    y = (
        rng.normal(size=(2, 1, 1, 10))
        + rng.normal(size=(1, 3, 1, 10))
        + rng.normal(size=(1, 1, 4, 10))
    )
    ss = anova_partition(y, ["gcm", "ssp", "model"])
    assert np.allclose(ss["residual"], 0, atol=1e-10)
    assert np.allclose(ss["gcm"] + ss["ssp"] + ss["model"], ss["total"])
    with pytest.raises(ValueError):
        anova_partition(y, ["gcm", "ssp"])


def test_balanced_design_picks_the_largest_full_grid():
    combos = [("A", "s1"), ("B", "s1"), ("C", "s1"), ("A", "s2"), ("B", "s2"), ("C", "s3")]
    assert balanced_design(combos) == (["A", "B"], ["s1", "s2"])
    assert balanced_design([("A", "s1"), ("B", "s1")]) is None  # one SSP
    assert balanced_design([("A", "s1"), ("B", "s2")]) is None  # no common GCMs


def test_centroid_is_spherical_and_shift_is_geodesic():
    # Two equal cells either side of the antimeridian: centroid on it, not at 0°.
    lon, lat = area_weighted_centroid(np.array([179.0, -179.0]), np.array([0.0, 0.0]), np.ones(2))
    assert abs(abs(lon) - 180.0) < 1e-6 and abs(lat) < 1e-6
    # Area weights pull the centroid towards the heavier cell.
    lon_w, _ = area_weighted_centroid(np.array([0.0, 10.0]), np.zeros(2), np.array([3.0, 1.0]))
    assert 0 < lon_w < 5
    assert area_weighted_centroid(np.array([]), np.array([]), np.array([])) is None
    km, bearing = geodesic_shift((0.0, 0.0), (0.0, 1.0))
    assert km == pytest.approx(110.57, abs=0.05) and bearing == pytest.approx(0.0, abs=1e-6)
    km, bearing = geodesic_shift((0.0, 0.0), (-1.0, 0.0))
    assert km == pytest.approx(111.32, abs=0.05) and bearing == pytest.approx(270.0)
    assert geodesic_shift((5.0, 5.0), (5.0, 5.0)) == (0.0, None)
    assert [bearing_label(b) for b in (0, 44, 90, 200, 350, None)] == [
        "N",
        "NE",
        "E",
        "S",
        "N",
        None,
    ]


def test_describe_scenario_name():
    assert describe_scenario_name("ACCESS-CM2_ssp245_2041-2060") == (
        "ACCESS-CM2",
        "ssp245",
        "2041-2060",
    )
    assert describe_scenario_name("ensemble_ssp245_2041-2060") is None
    assert describe_scenario_name("custom") is None


# ------------------------------------------------------------------ rasters
def test_gcm_spread_is_the_per_cell_sd_of_members(tmp_path):
    a = np.full((10, 10), 0.2)
    b = np.full((10, 10), 0.6)
    b[0, 0] = ND
    out = gcm_spread(
        [_raster(tmp_path / "a.tif", a), _raster(tmp_path / "b.tif", b)], tmp_path, "ssp1_p"
    )
    assert out.sd.name == "sd_ensemble_ssp1_p.tif"
    sd = _read(out.sd)
    assert sd[0, 0] == ND
    assert sd[5, 5] == pytest.approx(0.4 / np.sqrt(2), abs=1e-6)  # ddof = 1
    assert out.summary["sd_ddof"] == 1
    assert out.summary["sd_land_mean"] == pytest.approx(0.2828, abs=1e-4)
    with pytest.raises(ValueError):
        gcm_spread([tmp_path / "a.tif"], tmp_path, "x")


def _shifted_range(tmp_path):
    """Present: rows 4–6 suitable; future: rows 2–4 (moves 2° north). 10° × 10° grid at 0–10°N."""
    present = np.full((10, 10), 0.1)
    present[4:7, :] = 0.9
    future = np.full((10, 10), 0.1)
    future[2:5, :] = 0.9
    present[9, 9] = ND  # nodata cell ignored
    return _raster(tmp_path / "present.tif", present), _raster(tmp_path / "future.tif", future)


def test_range_change_metrics_areas_centroid_and_elevation(tmp_path):
    p, f = _shifted_range(tmp_path)
    area = cell_area_km2(from_origin(0, 10, 1, 1), np.arange(10)) * 10  # km² per full row
    # elevation increases northwards by 100 m per row, on a larger grid (aligned on read)
    rows = np.arange(20)
    elev = np.repeat((1000 - 100 * (rows - 5))[:, None], 20, axis=1).astype("float32")
    elev_path = _raster(tmp_path / "elev.tif", elev, origin=(-5.0, 15.0))
    rc = range_change_metrics(p, f, 0.5, elev_path)
    present_km2 = area[4:7].sum()
    assert rc["present_suitable_km2"] == pytest.approx(present_km2, abs=0.2)
    assert rc["gain_km2"] == pytest.approx(area[2:4].sum(), abs=0.2)
    assert rc["loss_km2"] == pytest.approx(area[5:7].sum(), abs=0.2)
    assert rc["stable_km2"] == pytest.approx(area[4], abs=0.2)
    assert rc["gain_pct"] == pytest.approx(100 * area[2:4].sum() / present_km2, abs=0.01)
    assert rc["loss_pct"] == pytest.approx(100 * area[5:7].sum() / present_km2, abs=0.01)
    assert rc["net_change_pct"] == pytest.approx(
        100 * (area[2:5].sum() - present_km2) / present_km2, abs=0.01
    )
    # centroid moves ~2° due north
    assert rc["centroid_shift_km"] == pytest.approx(221.0, abs=3.0)
    bearing = rc["centroid_bearing_deg"]
    assert min(bearing, 360.0 - bearing) < 0.5
    assert rc["centroid_bearing_label"] == "N"
    assert rc["centroid_present"]["latitude"] == pytest.approx(4.5, abs=0.05)
    # suitable cells move 2 rows north = +200 m
    assert rc["elevation_status"] == "available"
    assert rc["elevation_shift_m"] == pytest.approx(200.0, abs=5.0)
    assert rc["elevation_future_mean_m"] > rc["elevation_present_mean_m"]


def test_range_change_without_elevation_reports_null_with_reason(tmp_path):
    p, f = _shifted_range(tmp_path)
    rc = range_change_metrics(p, f, 0.5, None, "no elevation layer registered for v1")
    assert rc["elevation_shift_m"] is None and rc["elevation_status"] == "unavailable"
    assert rc["elevation_reason"] == "no elevation layer registered for v1"
    other = _raster(tmp_path / "other.tif", np.zeros((5, 5)))
    with pytest.raises(ValueError):
        range_change_metrics(p, other, 0.5)


def test_variance_partition_rasters_and_global_fractions(tmp_path):
    shape = (6, 6)
    gcm_eff = {"G1": 0.0, "G2": 0.2}
    ssp_eff = {"s1": 0.0, "s2": 0.4}
    members = {}
    for g, ge in gcm_eff.items():
        for s, se in ssp_eff.items():
            suit = np.full(shape, 0.1 + ge + se)
            suit[:, :2] = 0.5  # left columns: every projection agrees
            ext = np.zeros(shape)
            if (g, s) == ("G2", "s2"):
                ext[0, :] = 1
            members[(g, s)] = (
                _raster(tmp_path / f"s_{g}_{s}.tif", suit),
                _raster(tmp_path / f"e_{g}_{s}.tif", ext, "uint8", 255),
            )
    out = variance_partition(members, ("gcm", "ssp"), tmp_path, "2041-2060")
    assert {c: p.name for c, p in out.rasters.items()} == {
        "gcm": "varpart_2041-2060_gcm.tif",
        "ssp": "varpart_2041-2060_ssp.tif",
        "residual": "varpart_2041-2060_residual.tif",
    }
    gcm, ssp, res = (_read(out.rasters[c]) for c in ("gcm", "ssp", "residual"))
    # additive effects: SS_gcm ∝ 0.2², SS_ssp ∝ 0.4² → 20 % / 80 %
    assert gcm[3, 4] == pytest.approx(0.2, abs=1e-5)
    assert ssp[3, 4] == pytest.approx(0.8, abs=1e-5)
    assert res[3, 4] == pytest.approx(0.0, abs=1e-5)
    assert gcm[3, 0] == ND  # no variance to partition
    sm = out.summary
    assert sm["fractions"]["gcm"] == pytest.approx(0.2, abs=1e-3)
    assert sm["fractions"]["ssp"] == pytest.approx(0.8, abs=1e-3)
    assert sum(sm["fractions"].values()) == pytest.approx(1.0, abs=1e-3)
    assert sm["mean_cell_fractions"]["ssp"] == pytest.approx(0.8, abs=1e-3)
    assert sm["levels"] == {"gcm": ["G1", "G2"], "ssp": ["s1", "s2"]}
    assert 0 < sm["land_fraction_with_variance"] < 1
    ext = _read(out.extrapolation)
    assert set(np.unique(ext[0])) == {1} and ext[3, 3] == 0
    assert "model democracy" in sm["method"]
    with pytest.raises(ValueError):  # unbalanced
        variance_partition(
            {k: v for k, v in members.items() if k != ("G2", "s2")}, ("gcm", "ssp"), tmp_path, "x"
        )


def test_add_elevation_registers_an_auxiliary_layer_on_the_grid(tmp_path):
    root = tmp_path / "bioclim"
    vdir = build_stack(root, res=2.0)
    # a finer source raster (1°) in metres, sea included
    w, h = 360, 180
    lat = 90 - (np.arange(h) + 0.5)
    elev = np.repeat((np.abs(lat) * 10)[:, None], w, axis=1).astype("float32")
    src = _raster(tmp_path / "elev_src.tif", elev, nodata=-32768.0, origin=(-180.0, 90.0))
    entry = add_elevation(BIOCLIM_VERSION, root, src=src)
    assert entry["path"] == "auxiliary_layers/elevation.tif" and entry["units"] == "m"
    assert len(entry["sha256"]) == 64
    meta = json.loads((vdir / METADATA_FILENAME).read_text(encoding="utf-8"))
    assert ELEVATION_LAYER in meta["auxiliary_layers"]
    assert ELEVATION_LAYER not in meta.get("static_layers", {})  # never a predictor
    path = auxiliary_layer_path(root, BIOCLIM_VERSION, ELEVATION_LAYER)
    assert path is not None
    with rasterio.open(path) as e, rasterio.open(vdir / STACK_FILENAME) as s:
        assert (e.width, e.height) == (s.width, s.height)
        ev, land = e.read(1), s.read(1) != s.nodata
    assert (ev[~land] == ND).all()  # masked to the version's land cells
    row = 20  # 2° grid: cell centre at 49° N → mean of the 1° cells at 49.5° and 48.5°
    assert ev[row][land[row]].mean() == pytest.approx(490.0, abs=1.0)
    assert auxiliary_layer_path(root, BIOCLIM_VERSION, "nope") is None


# ------------------------------------------------------------------ pipeline, API, bulletin
SCENARIOS = {
    "GCMA_ssp245_2041-2060": 2.0,
    "GCMB_ssp245_2041-2060": 3.0,
    "GCMA_ssp585_2041-2060": 4.0,
    "GCMB_ssp585_2041-2060": 6.0,
}


@pytest.fixture(scope="module")
def assessed(tmp_path_factory):
    root = tmp_path_factory.mktemp("ccdata")
    bioclim = root / "bioclim"
    vdir = build_stack(bioclim)
    (root / "native_range_polygons").mkdir()
    for name, warming in SCENARIOS.items():
        add_synthetic_scenario(bioclim, name, warming)
    with rasterio.open(vdir / STACK_FILENAME) as src:
        lat = src.transform.f + (np.arange(src.height) + 0.5) * src.transform.e
        elev = np.repeat((np.abs(lat) * 20.0)[:, None], src.width, axis=1)
    elev_src = _raster(root / "elev_src.tif", elev, origin=(-180.0, 90.0))
    add_elevation(BIOCLIM_VERSION, bioclim, src=elev_src)
    s = Settings(
        _env_file=None,
        crosscheck_bioclim_version=None,
        database_url="sqlite://",
        data_root=root,
        artifact_root=tmp_path_factory.mktemp("cc") / "artifacts",
        bioclim_version=BIOCLIM_VERSION,
        mlflow_tracking_uri=None,
    )
    p = make_pipeline(s, FakeGbif(initial=initial_records()), FakeInat())
    p.run(TAXON_KEY)
    confirm_native(p)
    assert p.run(TAXON_KEY).decision == Decision.TRAINED
    return p


def _client(p):
    app = create_app()
    app.dependency_overrides[deps.repository_dep] = lambda: p.repo
    app.dependency_overrides[deps.settings_dep] = lambda: p.settings
    app.dependency_overrides[deps.artifacts_dep] = lambda: p.artifacts
    return TestClient(app)


def test_pipeline_persists_spread_range_change_and_variance_partition(assessed):
    p = assessed
    mv = p.repo.get_model_version(TAXON_KEY, 1)
    sc = mv.artifacts["scenarios"]
    for key in ("ssp245_2041-2060", "ssp585_2041-2060"):
        ens = sc[f"ensemble_{key}"]["gcm_ensemble"]
        assert ens["sd"].endswith(f"sd_ensemble_{key}.tif") and ens["sd_ddof"] == 1
        assert p.artifacts.local_path(ens["sd"]).exists()
        assert ens["sd_land_mean"] is not None and ens["sd_land_mean"] >= 0
    for name, entry in sc.items():
        rc = entry["range_change"]
        assert rc["threshold"] == mv.metrics["threshold"], name
        assert rc["elevation_status"] == "available", name
        assert rc["gain_km2"] + rc["stable_km2"] == pytest.approx(
            rc["future_suitable_km2"], abs=1.0
        )
        assert rc["loss_km2"] + rc["stable_km2"] == pytest.approx(
            rc["present_suitable_km2"], abs=1.0
        )
    # matches the existing change map's areas
    ch = sc["ensemble_ssp585_2041-2060"]["change_summary"]
    rc = sc["ensemble_ssp585_2041-2060"]["range_change"]
    assert rc["gain_km2"] == pytest.approx(ch["gain_km2"], abs=1.0)
    assert rc["loss_km2"] == pytest.approx(ch["loss_km2"], abs=1.0)
    vp = mv.artifacts["variance_partition"]["2041-2060"]
    assert vp["status"] == "available"
    assert vp["levels"] == {"gcm": ["GCMA", "GCMB"], "ssp": ["ssp245", "ssp585"]}
    assert sum(vp["fractions"].values()) == pytest.approx(1.0, abs=1e-3)
    assert vp["model_component"]["status"] == "unavailable"
    for uri in (*vp["rasters"].values(), vp["extrapolation"]):
        assert p.artifacts.local_path(uri).exists()
    # occurrences are never mutated by the assessment (append-only store)
    assert len(p.repo.load_occurrences(TAXON_KEY)) > 0


def test_api_serves_sd_layer_range_change_and_variance_partition(assessed):
    layers = _client(assessed).get(f"/species/{TAXON_KEY}/layers").json()
    sc = {s["name"]: s for s in layers["scenarios"]}
    ens = sc["ensemble_ssp245_2041-2060"]
    sd = ens["gcm_ensemble"]["sd"]
    assert sd["id"] == "gcm-sd:ensemble_ssp245_2041-2060"
    assert "/cog/tiles/" in sd["tile_url"] and "colormap=" in sd["tile_url"]
    assert ens["extrapolation"] is not None  # paired mask for every future map
    rc = ens["range_change"]
    assert {"gain_pct", "loss_pct", "net_change_pct", "centroid_shift_km"} <= set(rc)
    assert rc["elevation_shift_m"] is not None
    (vp,) = layers["variance_partition"]
    assert vp["period"] == "2041-2060" and vp["status"] == "available"
    assert [lyr["id"] for lyr in vp["layers"]] == [
        "varpart:2041-2060:gcm",
        "varpart:2041-2060:ssp",
        "varpart:2041-2060:residual",
    ]
    assert vp["extrapolation"]["id"] == "extrapolation:varpart_2041-2060"
    exports = _client(assessed).get(f"/species/{TAXON_KEY}/models/1/exports").json()
    ids = {i["id"] for i in exports["items"]}
    assert "scenario:ensemble_ssp245_2041-2060:gcm_sd" in ids
    assert "variance_partition:2041-2060:ssp" in ids


def test_bulletin_reports_climate_change_table_and_methods(assessed):
    p = assessed
    mv = p.repo.get_model_version(TAXON_KEY, 1)
    ctx = climate_change_context(mv.artifacts)
    # one row per SSP × period: the ensembles, not their members
    assert [r["name"] for r in ctx["rows"]] == [
        "ensemble_ssp245_2041-2060",
        "ensemble_ssp585_2041-2060",
    ]
    html = BulletinGenerator(p.repo, p.artifacts, p.settings).render_html(TAXON_KEY, 1)
    assert "Climate-change outlook" in html
    assert "Sources of projection uncertainty" in html
    assert "model democracy" in html
    assert "MESS &lt; 0" in html
    section = html[html.index("Climate-change outlook") :]
    assert "Transferability caveat" in html and "caveat" in section


def test_reprojection_rebuilds_the_assessment_without_duplicates(assessed):
    p = assessed
    out = p.project_scenarios(TAXON_KEY, only_missing=False)
    assert sorted(out["gcm_ensembles"]) == [
        "ensemble_ssp245_2041-2060",
        "ensemble_ssp585_2041-2060",
    ]
    mv = p.repo.get_model_version(TAXON_KEY, 1)
    assert list(mv.artifacts["variance_partition"]) == ["2041-2060"]
    assert all("range_change" in e for e in mv.artifacts["scenarios"].values())

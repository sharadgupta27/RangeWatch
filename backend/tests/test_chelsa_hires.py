"""Regional 30″ CHELSA stacks (present + CMIP6 futures) for regional (U2) models.

* `add-hires --bbox` on a CHELSA version: windowed reads of the native CHELSA files over the
  bbox only (local `src_dir` or remote COGs over /vsicurl/, mocked here), the version's band
  order, its CHELSA-BIOCLIM+ layers, the version's land mask, provenance in the metadata;
* `add-scenario --resolution 30s`: futures on exactly that regional grid and land mask;
  variables without CHELSA futures stay present-only; sources are never mixed;
* a regional 30″ model trains on the stack and projects onto the 30″ future with its own
  extrapolation mask and consensus; regions outside the stack are refused.
"""

from __future__ import annotations

import json
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from fastapi.testclient import TestClient
from rasterio.transform import from_origin

from src.features import bioclim_store
from src.features.bioclim_store import (
    CHELSA_BASE,
    CHELSA_ROOT,
    add_hires,
    add_scenario,
    build_chelsa,
    sha256_file,
)
from src.features.raster_sampler import (
    METADATA_FILENAME,
    BioclimMetadata,
    BioclimStack,
    PresentOnlyPredictorError,
    hires_region_problem,
)
from tests.conftest import (
    BIOCLIM_VERSION,
    TAXON_KEY,
    FakeGbif,
    build_stack,
    synthetic_bands,
    write_synthetic_chelsa,
    write_synthetic_chelsa_extras,
)
from tests.test_pipeline import confirm_native, initial_records, make_pipeline

CHELSA = "chelsa_hr"
FUTURE = ("MPI-ESM1-2-HR", "ssp585", "2041-2070")
FUTURE_NAME = "MPI-ESM1-2-HR_ssp585_2041-2070"
# Ocean west of -10° (synthetic 'Eurasia' starts there): the stack must keep it masked.
BBOX = (-19.8, 35.0, 40.0, 55.0)
GRID = [-20.0, 35.0, 40.0, 55.0]  # whole 0.5° CHELSA cells covering BBOX


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Files come from the synthetic src_dir (or the mocked remote): no real HTTP."""

    def refuse(*args, **kwargs):
        raise AssertionError(f"test tried to reach the network: {args}")

    monkeypatch.setattr("src.features.bioclim_store._download", refuse)
    monkeypatch.setattr("src.features.bioclim_store.requests.head", refuse)


def chelsa_files(root):
    src = write_synthetic_chelsa(root / "chelsa")
    write_synthetic_chelsa_extras(src, ("hurs_mean", "gdd5"), future=FUTURE)
    return src


@pytest.fixture(scope="module")
def hr_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("chelsa_hr")
    bioclim = root / "bioclim"
    build_stack(bioclim)
    (root / "native_range_polygons").mkdir()
    src = chelsa_files(root)
    build_chelsa(CHELSA, BIOCLIM_VERSION, bioclim, src_dir=src, variables=("hurs_mean", "gdd5"))
    add_scenario(CHELSA, *FUTURE, bioclim, src_dir=src)  # version-grid future
    add_hires(CHELSA, "30s", bioclim, bbox=BBOX, src_dir=src)
    add_scenario(CHELSA, *FUTURE, bioclim, src_dir=src, resolution="30s")
    return root


def meta_of(root, version=CHELSA) -> BioclimMetadata:
    return BioclimMetadata.load(root / "bioclim" / version / METADATA_FILENAME)


# --------------------------------------------------------------------------- present
def test_bbox_window_grid_values_and_land_mask(hr_root):
    meta = meta_of(hr_root)
    region = meta.hires_regions["30s"]
    assert meta.hires["30s"] == region["path"] == "hires/bioclim_30s.tif"
    assert region["bbox"] == list(BBOX) and region["grid_bbox"] == GRID
    assert (region["width"], region["height"]) == (120, 40) and region["cell_deg"] == 0.5
    path = hr_root / "bioclim" / CHELSA / region["path"]
    with rasterio.open(path) as src:
        assert (src.width, src.height, src.count) == (120, 40, 19)
        assert src.transform == from_origin(-20.0, 55.0, 0.5, 0.5)
        assert list(src.descriptions) == list(meta.bands)
    stack = BioclimStack.open_version(hr_root / "bioclim", CHELSA, hires="30s")
    lon, lat = np.array([10.25, 30.75]), np.array([45.25, 36.25])
    df = stack.sample(lon, lat, ["bio1", "bio3", "bio12", "hurs_mean", "gdd5"])
    truth = synthetic_bands(lon, lat)
    # Native cells, not resampled: exact up to float32 packing; BIO3 as a percentage.
    assert df["bio1"].to_numpy() == pytest.approx(truth[0], abs=1e-3)
    assert df["bio12"].to_numpy() == pytest.approx(truth[11], rel=1e-5)
    with rasterio.open(hr_root / "chelsa" / "CHELSA_bio3_1981-2010_V.2.1.tif") as src:
        ratio = np.array([v[0] for v in src.sample(zip(lon, lat, strict=True))]) * 0.1
    assert df["bio3"].to_numpy() == pytest.approx(ratio * 100, rel=1e-5)
    assert df["hurs_mean"].to_numpy() == pytest.approx(
        40 + 0.4 * np.abs(lat) + 0.05 * lon, abs=1e-3
    )
    # CHELSA covers the ocean; the stack keeps the version's land mask.
    assert np.isnan(stack.sample([-15.25], [45.25], ["bio1", "hurs_mean"]).to_numpy()).all()
    assert region["n_land_cells"] == 100 * 40
    # Present climate layers have their own regional 30″ file.
    assert (
        meta.climate_layers["hurs_mean"]["hires"]["30s"]
        == region["climate_layers"]["hurs_mean"]["path"]
    )


def test_metadata_records_sources_and_hashes(hr_root):
    meta = meta_of(hr_root)
    region = meta.hires_regions["30s"]
    vdir = hr_root / "bioclim" / CHELSA
    assert set(region["sources"]) == {*meta.bands, "hurs_mean", "gdd5"}
    assert region["sources"]["bio1"]["url"] == f"{CHELSA_BASE}/CHELSA_bio1_1981-2010_V.2.1.tif"
    assert region["sources"]["bio1"]["local_file"] == "CHELSA_bio1_1981-2010_V.2.1.tif"
    assert region["sha256"] == sha256_file(vdir / region["path"])
    for entry in region["climate_layers"].values():
        assert entry["sha256"] == sha256_file(vdir / entry["path"])
    assert region["bands"] == list(meta.bands) and "CHELSA" in region["source"]
    # The version-grid stack and scenario are untouched.
    assert meta.scenarios == {FUTURE_NAME: f"scenarios/{FUTURE_NAME}.tif"}


def test_band_order_follows_the_version(hr_root, tmp_path):
    bioclim = tmp_path / "bioclim"
    shutil.copytree(hr_root / "bioclim" / BIOCLIM_VERSION, bioclim / BIOCLIM_VERSION)
    shutil.copytree(hr_root / "bioclim" / CHELSA, bioclim / "chelsa_rev")
    raw = json.loads((bioclim / "chelsa_rev" / METADATA_FILENAME).read_text(encoding="utf-8"))
    raw.update(version="chelsa_rev", bands=raw["bands"][::-1], hires={}, hires_regions={})
    (bioclim / "chelsa_rev" / METADATA_FILENAME).write_text(json.dumps(raw), encoding="utf-8")
    shutil.rmtree(bioclim / "chelsa_rev" / "hires")
    add_hires("chelsa_rev", "30s", bioclim, bbox=(0, 40, 10, 50), src_dir=hr_root / "chelsa")
    with rasterio.open(bioclim / "chelsa_rev" / "hires" / "bioclim_30s.tif") as src:
        assert list(src.descriptions) == raw["bands"]
        first = src.read(1)[0, 0]
    ref = BioclimStack.open_version(hr_root / "bioclim", CHELSA, hires="30s")
    assert first == pytest.approx(ref.sample([0.25], [49.75], ["bio19"]).iloc[0, 0], rel=1e-6)


def test_remote_cogs_are_read_over_vsicurl_windows(hr_root, tmp_path, monkeypatch):
    """No src_dir: each file is checked with an HTTP HEAD and opened as /vsicurl/<url>
    (mocked onto the local synthetic COGs); nothing is downloaded."""
    bioclim = tmp_path / "bioclim"
    shutil.copytree(hr_root / "bioclim" / BIOCLIM_VERSION, bioclim / BIOCLIM_VERSION)
    build_chelsa("chelsa_remote", BIOCLIM_VERSION, bioclim, src_dir=hr_root / "chelsa")
    local = hr_root / "chelsa"
    heads: list[str] = []
    opened: list[str] = []

    def head(url):
        heads.append(url)
        name = url.rsplit("/", 1)[-1]
        if not (local / name).exists():
            return None
        return {"etag": f'"md5-{name}"', "content_length": 123, "last_modified": None}

    def vsicurl(url):
        opened.append(f"/vsicurl/{url}")
        return str(local / url.rsplit("/", 1)[-1])

    monkeypatch.setattr(bioclim_store, "_remote_head", head)
    monkeypatch.setattr(bioclim_store, "_vsicurl", vsicurl)
    add_hires("chelsa_remote", "30s", bioclim, bbox=(0, 40, 10, 50))
    assert len(heads) == 19 and all(u.startswith(f"{CHELSA_BASE}/CHELSA_bio") for u in heads)
    assert opened == [f"/vsicurl/{u}" for u in heads]
    meta = meta_of(tmp_path, "chelsa_remote")
    src1 = meta.hires_regions["30s"]["sources"]["bio1"]
    assert src1["etag"] == '"md5-CHELSA_bio1_1981-2010_V.2.1.tif"' and "local_file" not in src1

    heads.clear()
    add_scenario("chelsa_remote", *FUTURE, bioclim, resolution="30s")
    gcm, ssp, period = FUTURE
    assert heads[0] == (
        f"{CHELSA_ROOT}/{period}/{gcm}/{ssp}/bio/CHELSA_bio1_{period}_{gcm.lower()}_{ssp}_V.2.1.tif"
    )
    sc = meta_of(tmp_path, "chelsa_remote").hires_scenarios("30s")[FUTURE_NAME]
    assert sc["sources"]["bio12"]["url"].endswith(
        f"CHELSA_bio12_{period}_{gcm.lower()}_{ssp}_V.2.1.tif"
    )


# --------------------------------------------------------------------------- futures
def test_30s_future_is_on_the_present_grid_with_present_only_layers(hr_root):
    meta = meta_of(hr_root)
    sc = meta.hires_scenarios("30s")[FUTURE_NAME]
    vdir = hr_root / "bioclim" / CHELSA
    assert sc["path"] == f"scenarios/hires_30s/{FUTURE_NAME}.tif"
    assert sc["sha256"] == sha256_file(vdir / sc["path"])
    assert set(sc["climate_layers"]) == {"gdd5"} and sc["present_only"] == ["hurs_mean"]
    with rasterio.open(vdir / sc["path"]) as fut, rasterio.open(vdir / meta.hires["30s"]) as now:
        assert (fut.transform, fut.shape, fut.count) == (now.transform, now.shape, 19)
        assert list(fut.descriptions) == list(meta.bands)
        f1, n1 = fut.read(1, masked=True), now.read(1, masked=True)
    assert (f1.mask == n1.mask).all()  # the same land cells
    assert np.allclose(f1.compressed(), n1.compressed() + 3.0, atol=1e-3)
    assert meta.unavailable_in_scenario(
        FUTURE_NAME, ["bio1", "gdd5", "hurs_mean"], hires="30s"
    ) == ["hurs_mean"]
    fut = BioclimStack.open_version(hr_root / "bioclim", CHELSA, FUTURE_NAME, hires="30s")
    now = BioclimStack.open_version(hr_root / "bioclim", CHELSA, hires="30s")
    pts = ([10.25], [45.25])
    assert fut.sample(*pts, ["gdd5"]).iloc[0, 0] > now.sample(*pts, ["gdd5"]).iloc[0, 0]
    with pytest.raises(PresentOnlyPredictorError):
        fut.sample(*pts, ["hurs_mean"])


def test_sources_are_never_mixed_and_grids_never_resampled(hr_root, tmp_path):
    bioclim = hr_root / "bioclim"
    with pytest.raises(ValueError, match="read from CHELSA"):
        add_hires(BIOCLIM_VERSION, "30s", bioclim, bbox=BBOX, src_dir=hr_root / "chelsa")
    with pytest.raises(ValueError, match="built from CHELSA only"):
        add_scenario(BIOCLIM_VERSION, *FUTURE, bioclim, resolution="30s")
    with pytest.raises(ValueError, match="must come from CHELSA too"):
        add_scenario(CHELSA, *FUTURE, bioclim, source="worldclim", resolution="30s")
    with pytest.raises(FileExistsError):
        add_hires(CHELSA, "30s", bioclim, bbox=BBOX, src_dir=hr_root / "chelsa")
    with pytest.raises(FileExistsError):
        add_scenario(CHELSA, *FUTURE, bioclim, src_dir=hr_root / "chelsa", resolution="30s")

    tmp_bio = tmp_path / "bioclim"
    shutil.copytree(bioclim / BIOCLIM_VERSION, tmp_bio / BIOCLIM_VERSION)
    build_chelsa("chelsa_new", BIOCLIM_VERSION, tmp_bio, src_dir=hr_root / "chelsa")
    with pytest.raises(ValueError, match="pass --bbox"):
        add_hires("chelsa_new", "30s", tmp_bio, src_dir=hr_root / "chelsa")
    with pytest.raises(ValueError, match="run add-hires --bbox first"):
        add_scenario("chelsa_new", *FUTURE, tmp_bio, src_dir=hr_root / "chelsa", resolution="30s")
    with pytest.raises(ValueError, match="raise --max-cells"):
        add_hires(
            "chelsa_new", "30s", tmp_bio, bbox=BBOX, src_dir=hr_root / "chelsa", max_cells=100
        )
    assert meta_of(tmp_path, "chelsa_new").hires == {}

    # A future file on a shifted grid is refused, not resampled; nothing is registered.
    add_hires("chelsa_new", "30s", tmp_bio, bbox=(0, 40, 10, 50), src_dir=hr_root / "chelsa")
    shifted = tmp_path / "shifted"
    shutil.copytree(hr_root / "chelsa", shifted)
    gcm, ssp, period = FUTURE
    name = f"CHELSA_bio7_{period}_{gcm.lower()}_{ssp}_V.2.1.tif"
    with rasterio.open(shifted / name) as src:
        data, profile = src.read(), src.profile
    profile["transform"] = from_origin(-179.75, 84, 0.5, 0.5)
    with rasterio.open(shifted / name, "w", **profile) as dst:
        dst.write(data)
    with pytest.raises(ValueError, match="not aligned"):
        add_scenario("chelsa_new", *FUTURE, tmp_bio, src_dir=shifted, resolution="30s")
    assert meta_of(tmp_path, "chelsa_new").hires_scenarios("30s") == {}
    assert not (tmp_bio / "chelsa_new" / "scenarios" / "hires_30s" / f"{FUTURE_NAME}.tif").exists()


def test_region_coverage_check(hr_root):
    meta = meta_of(hr_root)
    assert hires_region_problem(meta, "30s", [0, 40, 30, 50]) is None
    assert "only covers" in hires_region_problem(meta, "30s", [0, 40, 60, 50])
    assert hires_region_problem(meta, None, [0, 40, 60, 50]) is None


# --------------------------------------------------------------------------- pipeline
REGION = {"bbox": [0.0, 35.0, 40.0, 55.0], "resolution": "30s"}


def regional_pipeline(settings, root, predictors, repo=None):
    s = settings.model_copy(update={"data_root": root})
    p = make_pipeline(s, FakeGbif(initial=initial_records()), repo=repo)
    p.run(TAXON_KEY)
    p.repo.update_species(
        TAXON_KEY,
        climate_version=CHELSA,
        study_region=REGION,
        predictor_config={"mode": "custom", "predictors": predictors, "vif_screen": False},
    )
    confirm_native(p)
    p.run(TAXON_KEY)
    return p


def test_regional_30s_model_projects_onto_the_30s_future(settings, hr_root):
    p = regional_pipeline(settings, hr_root, ["bio1", "bio12", "gdd5"])
    mv = p.repo.get_model_version(TAXON_KEY, 1)
    repro = mv.metrics["reproducibility"]
    assert repro["climate_source"]["resolution"] == "30s"
    assert repro["study_region"]["cell_deg"] == 0.5
    entry = mv.artifacts["scenarios"][FUTURE_NAME]
    assert entry["resolution"] == "30s" and 0 <= entry["extrapolated_land_fraction"] <= 1
    assert set(entry["diagnostics_land_fraction"]) == {"mess", "exdet", "mop", "shape", "aoa"}
    with rasterio.open(p.artifacts.local_path(mv.artifacts["suitability"])) as cur:
        grid = (cur.transform, cur.shape)
    assert grid == (from_origin(0.0, 55.0, 0.5, 0.5), (40, 80))
    for key in ("suitability", "extrapolation", "consensus", "change"):
        with rasterio.open(p.artifacts.local_path(entry[key])) as src:
            assert (src.transform, src.shape) == grid  # its own 30″ masks, same grid
    assert "change_summary" in entry
    # Nothing left to project: the version-grid future of the same name is the 30″ one here.
    assert p.project_scenarios(TAXON_KEY)["projected"] == []


def test_present_only_predictor_blocks_the_30s_future(settings, hr_root):
    p = regional_pipeline(settings, hr_root, ["bio1", "bio12", "hurs_mean"])
    mv = p.repo.get_model_version(TAXON_KEY, 1)
    assert FUTURE_NAME not in mv.artifacts["scenarios"]
    assert "hurs_mean" in mv.artifacts["scenarios_unavailable"][FUTURE_NAME]


def test_study_region_outside_the_30s_stack_is_refused(settings, hr_root):
    p = make_pipeline(settings.model_copy(update={"data_root": hr_root}), FakeGbif(initial=[]))
    sp = SimpleNamespace(
        climate_version=CHELSA,
        study_region={"bbox": [30.0, 35.0, 60.0, 55.0], "resolution": "30s"},
    )
    with pytest.raises(ValueError, match="only covers"):
        p.training_stack(sp)


# --------------------------------------------------------------------------- API
@pytest.fixture
def api(settings, hr_root):
    from src.api import deps
    from src.api.main import create_app
    from src.persistence.repository import InMemoryRepository
    from tests.test_api import RecordingQueue

    s = settings.model_copy(update={"data_root": hr_root})
    repo, queue = InMemoryRepository(), RecordingQueue()
    app = create_app()
    app.dependency_overrides[deps.settings_dep] = lambda: s
    app.dependency_overrides[deps.repository_dep] = lambda: repo
    app.dependency_overrides[deps.queue_dep] = lambda: queue
    regional_pipeline(settings, hr_root, ["bio1", "bio12", "gdd5"], repo=repo)
    with TestClient(app) as client:
        yield client


def test_api_exposes_regional_30s_stacks_and_futures(api):
    versions = {v["version"]: v for v in api.get("/bioclim/versions").json()}
    chelsa = versions[CHELSA]
    assert chelsa["hires_resolutions"] == ["30s"]
    (region,) = chelsa["hires_regions"]
    assert region["resolution"] == "30s" and region["bbox"] == GRID
    assert region["scenarios"] == [FUTURE_NAME] and region["source"].startswith("CHELSA")
    assert versions[BIOCLIM_VERSION]["hires_regions"] == []
    layers = api.get(f"/species/{TAXON_KEY}/layers").json()
    assert FUTURE_NAME in layers["scenarios_available"]
    sc = next(s for s in layers["scenarios"] if s["name"] == FUTURE_NAME)
    assert sc["resolution"] == "30s" and sc["consensus"] is not None


def test_api_refuses_regions_outside_the_30s_stack(api):
    url = f"/species/{TAXON_KEY}/study-region"
    r = api.put(url, json={"bbox": [30, 35, 60, 55], "resolution": "30s"})
    assert r.status_code == 422 and "only covers" in r.json()["detail"]
    r = api.put(url, json={"bbox": [5, 40, 30, 50], "resolution": "30s"})
    assert r.status_code == 200, r.text
    r = api.post(f"/species/{TAXON_KEY}/hires", json={"bbox": [30, 35, 60, 55]})
    assert r.status_code == 422 and "only covers" in r.json()["detail"]

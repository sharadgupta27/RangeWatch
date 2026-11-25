"""BAM "M" accessibility + establishment likelihood (modeling/accessibility.py).

Synthetic grids only; no network. The API / bulletin checks reuse the module-scoped trained
species of test_api.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from src.bulletin.generator import BulletinGenerator
from src.domain import BAM_EXPLANATION
from src.features.bioclim_store import add_bias_layer
from src.modeling.accessibility import (
    ACCESSIBILITY_RASTER,
    ESTABLISHMENT_RASTER,
    AccessibilityConfig,
    NearestSource,
    accessibility_maps,
    combine,
    dispersal_kernel,
    established_sources,
)
from src.modeling.severity_index import COMPONENTS, SeverityInputs
from tests.conftest import BIOCLIM_VERSION, NODATA, TAXON_KEY, build_stack, is_land
from tests.test_api import trained  # noqa: F401  (module-scoped trained-species fixture)
from tests.test_api_p23 import make_client

R = 6_371.0088


def haversine_km(lon1, lat1, lon2, lat2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def write_suitability(path: Path, res: float = 1.0, value: float = 0.8) -> Path:
    """Constant suitability on the synthetic continents (nodata at sea), global grid."""
    w, h = int(360 / res), int(180 / res)
    lon, lat = np.meshgrid(-180 + (np.arange(w) + 0.5) * res, 90 - (np.arange(h) + 0.5) * res)
    arr = np.where(is_land(lon, lat), value, -9999.0).astype("float32")
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=w,
        height=h,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(-180, 90, res, res),
        nodata=-9999.0,
    ) as dst:
        dst.write(arr, 1)
    return path


def read(path: Path) -> tuple[np.ndarray, rasterio.Affine]:
    with rasterio.open(path) as src:
        return src.read(1), src.transform


def value_at(arr: np.ndarray, t, lon: float, lat: float) -> float:
    row, col = rasterio.transform.rowcol(t, lon, lat)
    return float(arr[row, col])


# ------------------------------------------------------------------ geometry
def test_great_circle_distances_match_haversine_and_cross_the_antimeridian():
    src = NearestSource([179.5, 10.0], [0.0, 60.0])
    lon = np.array([-179.5, 12.0, 10.0])
    lat = np.array([0.0, 60.0, 61.0])
    d = src.distance_km(lon, lat)
    assert d[0] == pytest.approx(haversine_km(179.5, 0, -179.5, 0), rel=1e-6)  # ~111 km
    assert d[0] < 112
    assert d[1] == pytest.approx(haversine_km(10, 60, 12, 60), rel=1e-6)
    assert d[2] == pytest.approx(haversine_km(10, 60, 10, 61), rel=1e-6)
    # beyond the search bound the distance is infinite (kernel 0)
    assert np.isinf(src.distance_km(np.array([100.0]), np.array([0.0]), max_km=500)[0])


def test_negative_exponential_kernel_and_union_rule():
    d = dispersal_kernel(np.array([0.0, 100.0, 300.0, np.inf, 5000.0]), 100.0)
    assert d[0] == 1.0
    assert d[1] == pytest.approx(math.exp(-1))
    assert d[2] == pytest.approx(math.exp(-3))
    assert d[3] == 0.0 and d[4] == 0.0  # below the 1e-4 floor
    m = combine(np.array([0.0, 0.5, 1.0]), np.array([1.0, 1.0, 0.0]), 0.5)
    np.testing.assert_allclose(m, [0.5, 0.75, 1.0])
    assert combine(np.array([0.3]), None, 0.5)[0] == pytest.approx(0.3)
    with pytest.raises(ValueError):
        AccessibilityConfig(kernel_km=0)
    with pytest.raises(ValueError):
        AccessibilityConfig(human_weight=1.5)


def test_established_sources_keep_native_and_introduced_only():
    lon, lat, counts = established_sources(
        [10.0, 10.001, 20.0, 30.0],
        [50.0, 50.001, 40.0, 0.0],
        ["native", "native", "introduced", "unknown"],
    )
    assert counts == {"native": 2, "introduced": 1, "n_unique_sites": 2}
    assert sorted(lon.tolist()) == [10.0, 20.0]


# ------------------------------------------------------------------ rasters
def test_dispersal_only_maps_and_establishment_product(tmp_path):
    suit = write_suitability(tmp_path / "suitability.tif", value=0.8)
    out = accessibility_maps(
        suit,
        None,
        [20.0, -90.0],
        [45.0, 40.0],
        ["native", "introduced"],
        tmp_path,
        AccessibilityConfig(kernel_km=100.0),
        bioclim_root=tmp_path / "no_bioclim",
        bioclim_version="missing",
    )
    acc, t = read(out.accessibility)
    est, _ = read(out.establishment)
    assert out.accessibility.name == ACCESSIBILITY_RASTER
    assert out.establishment.name == ESTABLISHMENT_RASTER
    land = acc != NODATA
    assert ((acc[land] >= 0) & (acc[land] <= 1)).all()
    assert (est[~land] == NODATA).all()
    # near a source ~ 1, decays with distance, ~0 far away
    near = value_at(acc, t, 20.5, 45.5)
    assert near > 0.45  # cell centre ~68 km from the record
    d_cell = haversine_km(20, 45, 20.5, 45.5)
    assert near == pytest.approx(math.exp(-d_cell / 100.0), rel=1e-3)
    assert value_at(acc, t, 25.5, 45.5) < near
    assert value_at(acc, t, 120.5, 10.5) == 0.0
    # the introduced population is a source too
    assert value_at(acc, t, -90.5, 40.5) > 0.45
    # establishment = suitability × accessibility
    np.testing.assert_allclose(est[land], 0.8 * acc[land], rtol=1e-5)
    info = out.info
    assert info["components"] == ["dispersal"]
    assert info["human_mediated"]["used"] is False
    assert "no human-mediated layer" in info["human_mediated"]["reason"]
    assert info["dispersal"]["kernel_km"] == 100.0
    assert info["affects_severity"] is False
    assert 0 < info["summary"]["land_mean_accessibility"] < 1


def test_human_mediated_layers_raise_accessibility_by_the_union_rule(tmp_path):
    root = tmp_path / "bioclim"
    build_stack(root)
    # synthetic population density: high in a box far from any population, 0 elsewhere
    res = 0.5
    w, h = int(360 / res), int(180 / res)
    lon, lat = np.meshgrid(-180 + (np.arange(w) + 0.5) * res, 90 - (np.arange(h) + 0.5) * res)
    pop = np.where((lon > 100) & (lon < 120) & (lat > 20) & (lat < 40), 5000.0, 1.0)
    src = tmp_path / "pop.tif"
    with rasterio.open(
        src,
        "w",
        driver="GTiff",
        width=w,
        height=h,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(-180, 90, res, res),
    ) as dst:
        dst.write(pop.astype("float32"), 1)
    add_bias_layer(BIOCLIM_VERSION, "population_density", src, root)
    suit = write_suitability(tmp_path / "suitability.tif", value=0.5)
    cfg = AccessibilityConfig(kernel_km=100.0, human_weight=0.5)
    out = accessibility_maps(
        suit, None, [20.0], [45.0], ["native"], tmp_path / "v", cfg, root, BIOCLIM_VERSION
    )
    acc, t = read(out.accessibility)
    assert out.info["components"] == ["dispersal", "human_mediated"]
    layer = out.info["human_mediated"]["layers"][0]
    assert layer["name"] == "population_density" and layer["direction"] == "increasing"
    assert layer["transform"] == "log1p"
    # far from the source, inside the dense box: d = 0, h = 1 → M = w
    assert value_at(acc, t, 110.5, 30.5) == pytest.approx(0.5, abs=1e-6)
    # far from both: M = 0
    assert value_at(acc, t, -60.5, -10.5) == pytest.approx(0.0, abs=1e-6)
    # near the source the union rule never lowers dispersal accessibility
    d_only = accessibility_maps(
        suit,
        None,
        [20.0],
        [45.0],
        ["native"],
        tmp_path / "d",
        AccessibilityConfig(kernel_km=100.0, human_layers=[]),
        root,
        BIOCLIM_VERSION,
    )
    acc_d, _ = read(d_only.accessibility)
    land = acc != NODATA
    assert (acc[land] >= acc_d[land] - 1e-6).all()
    assert d_only.info["human_mediated"]["reason"].startswith("disabled")
    # a requested but unregistered layer is skipped with its reason
    missing = accessibility_maps(
        suit,
        None,
        [20.0],
        [45.0],
        ["native"],
        tmp_path / "m",
        AccessibilityConfig(human_layers=["travel_time"]),
        root,
        BIOCLIM_VERSION,
    )
    assert missing.info["human_mediated"]["skipped"][0]["name"] == "travel_time"
    assert missing.info["components"] == ["dispersal"]


def test_regional_projection_grid_is_supported(tmp_path):
    """A regional (study-region) suitability raster at another resolution: the human layer is
    warped onto it and distances still use the sphere."""
    root = tmp_path / "bioclim"
    build_stack(root)
    res = 0.25
    w, h = int(40 / res), int(20 / res)
    path = tmp_path / "suitability.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=w,
        height=h,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(0, 60, res, res),
        nodata=-9999.0,
    ) as dst:
        dst.write(np.full((h, w), 0.6, dtype="float32"), 1)
    out = accessibility_maps(
        path,
        None,
        [20.0],
        [50.0],
        ["native"],
        tmp_path / "v",
        AccessibilityConfig(kernel_km=50.0),
        root,
        BIOCLIM_VERSION,
    )
    acc, t = read(out.accessibility)
    assert acc.shape == (h, w)
    assert value_at(acc, t, 20.1, 50.1) > 0.6
    assert value_at(acc, t, 39.9, 40.1) < 0.01


# ------------------------------------------------------------------ pipeline / API / bulletin
def test_trained_version_has_separate_bam_products_and_lineage(trained):  # noqa: F811
    settings, repo, artifacts = trained
    mv = repo.get_model_version(TAXON_KEY, 1)
    assert {"accessibility", "establishment"} <= set(mv.artifacts)
    info = mv.metrics["accessibility"]
    assert info["status"] == "available" and info["components"] == ["dispersal"]
    assert info["dispersal"]["n_source_records"]["introduced"] > 0
    assert info["dispersal"]["kernel_km"] == settings.access_kernel_km
    lineage = mv.metrics["reproducibility"]["accessibility"]
    assert lineage["dispersal"]["kernel_km"] == settings.access_kernel_km
    assert "summary" not in lineage
    # severity is unchanged: the documented four components only, no accessibility input
    assert set(mv.severity["components"]) == set(COMPONENTS)
    assert not any("access" in f or "establish" in f for f in SeverityInputs.__dataclass_fields__)
    est, _ = read(artifacts.local_path(mv.artifacts["establishment"]))
    suit, _ = read(artifacts.local_path(mv.artifacts["suitability"]))
    acc, _ = read(artifacts.local_path(mv.artifacts["accessibility"]))
    land = suit != -9999
    np.testing.assert_allclose(est[land], np.clip(suit[land], 0, 1) * acc[land], atol=1e-5)


def test_layers_api_labels_suitability_as_a_and_serves_bam_layers(trained):  # noqa: F811
    c = make_client(trained)
    layers = c.get(f"/species/{TAXON_KEY}/layers").json()
    assert layers["suitability"]["label"] == "Climatic suitability (A)"
    assert layers["accessibility"]["label"] == "Accessibility (M)"
    assert layers["establishment"]["label"] == "Establishment likelihood"
    assert "accessibility.tif" in layers["accessibility"]["tile_url"]
    assert "establishment.tif" in layers["establishment"]["tile_url"]
    assert "not used by the severity index" in layers["establishment"]["description"]
    # MESS / extrapolation layer and the transferability caveat stay alongside
    assert layers["extrapolation"] is not None and layers["mess"] is not None
    assert layers["caveats"]["transferability_caveat"]
    assert layers["caveats"]["bam_explanation"] == BAM_EXPLANATION
    detail = c.get(f"/species/{TAXON_KEY}/models/1").json()
    assert detail["accessibility"]["status"] == "available"
    assert detail["reproducibility"]["accessibility"]["components"] == ["dispersal"]


def test_bulletin_has_establishment_map_and_methods_footnote(trained):  # noqa: F811
    settings, repo, artifacts = trained
    html = BulletinGenerator(repo, artifacts, settings).render_html(TAXON_KEY, 1)
    assert "Establishment likelihood (A × M)" in html
    assert "climatic suitability (a)" in html.lower()
    assert "Accessibility and establishment (BAM)" in html
    assert "not an invasion-risk map" in " ".join(html.split())
    assert "Transferability caveat" in html

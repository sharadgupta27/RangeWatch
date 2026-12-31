"""Spatial CV blocks (ADR 0005): balanced presence-anchored blocks and the no-usable-folds rule."""

from __future__ import annotations

from dataclasses import replace

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

from src.modeling.algorithms import BalancedPresenceBlocks
from src.modeling.maxent_trainer import (
    NoUsableFoldsError,
    TrainingConfig,
    TrainingData,
    balanced_blocks,
    cv_fold_ids,
    presence_blocks,
    spatial_fold_ids,
    train_maxent,
    train_model,
)

GEOGRAPHIC = TrainingConfig(
    tune=False, feature_classes="LQ", importance_repeats=1, min_presences=10, n_folds=4
)
BALANCED = replace(GEOGRAPHIC, cv_blocks="presence_balanced")


def _climate(lon: np.ndarray, lat: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "bio1": 30 - 0.5 * lat + rng.normal(0, 0.5, len(lat)),
            "bio12": 800 + 10 * lon + rng.normal(0, 30, len(lon)),
        }
    )


def clustered(n: int = 300, n_bg: int = 1500, seed: int = 0) -> TrainingData:
    """All presences within about 1° of one point; the background spans 60° × 40°."""
    rng = np.random.default_rng(seed)
    plon, plat = rng.normal(12, 0.3, n), rng.normal(47, 0.3, n)
    blon, blat = rng.uniform(-20, 40, n_bg), rng.uniform(30, 70, n_bg)
    return TrainingData(
        predictors=["bio1", "bio12"],
        presence_lon=plon,
        presence_lat=plat,
        presence_x=_climate(plon, plat, rng),
        background_lon=blon,
        background_lat=blat,
        background_x=_climate(blon, blat, rng),
        background_method="test",
    )


def test_clustered_presences_fail_on_geographic_folds_and_train_on_balanced_blocks():
    data = clustered()
    with pytest.raises(NoUsableFoldsError, match="SDM_CV_BLOCKS=presence_balanced"):
        train_maxent(data, "A", GEOGRAPHIC)

    result = train_maxent(data, "A", BALANCED)
    assert len(result.folds) == 4
    assert np.isfinite([result.cv_summary["auc_mean"], result.cv_summary["cbi_mean"]]).all()
    assert result.cv_method == (
        "spatial block CV (balanced contiguous blocks of the presences, k=4)"
    )
    assert result.extrapolation_reference.n_folds == 4


def test_tuning_works_on_balanced_blocks():
    cfg = replace(BALANCED, tune=True, tuning_grid=(("L", 1.0), ("LQ", 1.0)))
    result = train_maxent(clustered(), "A", cfg)
    assert [t["n_folds"] for t in result.tuning] == [4, 4]


@pytest.mark.parametrize("cfg", [GEOGRAPHIC, BALANCED])
def test_folds_are_deterministic_for_a_seed(cfg):
    a, label = cv_fold_ids(clustered(), cfg)
    b, _ = cv_fold_ids(clustered(), cfg)
    assert (a == b).all() and a.size == 1800 and "random" not in label


def test_balanced_blocks_have_equal_presences_and_are_contiguous():
    data = clustered(n=302)
    blocks = balanced_blocks(data, BALANCED)
    ids = blocks.assign(data.presence_lon, data.presence_lat)
    assert np.ptp(np.bincount(ids)) <= 1  # equal counts, as far as 302 / 4 allows
    # Spatial, not random: the nearest other presence is nearly always in the same block.
    xy = np.column_stack([data.presence_lon, data.presence_lat])
    d = ((xy[:, None] - xy[None]) ** 2).sum(axis=2)
    np.fill_diagonal(d, np.inf)
    assert (ids[d.argmin(axis=1)] == ids).mean() > 0.85  # random folds would give 0.25
    # A point's block depends on its position only, not on the batch it is assigned in.
    assert (blocks.assign(data.presence_lon[:7], data.presence_lat[:7]) == ids[:7]).all()


def test_balanced_blocks_ignore_the_dateline():
    rng = np.random.default_rng(1)
    lon, lat = rng.normal(180, 2, 200), rng.normal(-17, 0.5, 200)
    wrapped = np.where(lon > 180, lon - 360, lon)
    ids = BalancedPresenceBlocks.fit(wrapped, lat, 4).assign(wrapped, lat)
    assert np.bincount(ids).tolist() == [50] * 4
    for b in range(4):
        assert np.ptp(lon[ids == b]) < 8  # not split into two ends of the map


def test_presences_at_one_location_share_a_block():
    lon = np.repeat([10.0, 10.5, 11.0, 14.0], [40, 5, 5, 10])
    lat = np.full(60, 45.0)
    ids = BalancedPresenceBlocks.fit(lon, lat, 4).assign(lon, lat)
    for site in np.unique(lon):
        assert np.unique(ids[lon == site]).size == 1


def test_fewer_blocks_are_used_before_giving_up():
    data = clustered(n=60)
    # Three localities: four spatial blocks are impossible, fewer are fine.
    data.presence_lon = np.repeat([10.0, 12.0, 14.0], 20)
    data.presence_lat = np.repeat([45.0, 46.0, 47.0], 20)
    result = train_maxent(data, "A", BALANCED)
    assert 2 <= len(result.folds) <= 3
    assert "4 requested" in result.cv_method


def test_training_stops_when_no_spatial_folds_exist():
    data = clustered(n=60)
    data.presence_lon, data.presence_lat = np.full(60, 12.0), np.full(60, 47.0)
    with pytest.raises(NoUsableFoldsError, match="60 presences at 1 locations"):
        train_maxent(data, "A", BALANCED)


def test_every_algorithm_shares_the_balanced_blocks():
    data = clustered()
    rng = np.random.default_rng(5)
    lon, lat = rng.uniform(-20, 40, 200), rng.uniform(30, 70, 200)
    data.absence_lon, data.absence_lat, data.absence_x = lon, lat, _climate(lon, lat, rng)
    shared = presence_blocks(data, BALANCED)
    ids, _ = cv_fold_ids(data, BALANCED)
    expected = np.r_[
        shared.assign(data.presence_lon, data.presence_lat),
        shared.assign(data.background_lon, data.background_lat),
    ]
    assert (ids == expected).all()
    for cfg in (
        replace(BALANCED, algorithm="ppm"),
        replace(BALANCED, algorithm="ensemble", ensemble_members=("maxent", "glm")),
    ):
        result = train_model(data, "A", cfg)
        assert len(result.folds) == 4 and "balanced contiguous blocks" in result.cv_method


def test_geographic_stays_the_default_with_unchanged_folds():
    assert TrainingConfig().cv_blocks == "geographic"
    assert TrainingConfig().as_dict()["cv_blocks"] == "geographic"
    with pytest.raises(ValueError, match="cv_blocks"):
        TrainingConfig(cv_blocks="random")
    data = clustered()
    pts = gpd.GeoSeries(
        gpd.points_from_xy(
            np.r_[data.presence_lon, data.background_lon],
            np.r_[data.presence_lat, data.background_lat],
        )
    )
    ids, label = cv_fold_ids(data, GEOGRAPHIC)
    assert (ids == spatial_fold_ids(pts, 4, 42)).all() and "GeographicKFold" in label

"""Climate-change assessment of scenario projections: GCM spread, range-change metrics and
variance partitioning (completes the multi-GCM ensemble outputs of `projection.gcm_ensemble`).

Rasters (all on the projection grid, float32, nodata -9999 unless noted):
    sd_ensemble_<ssp>_<period>.tif        per-cell between-GCM standard deviation (ddof = 1)
                                          of the member suitabilities;
    varpart_<period>_<component>.tif      share (0–1) of the per-cell variance of projected
                                          suitability across GCM × SSP explained by each
                                          component (gcm, ssp, residual), nodata where the
                                          members agree exactly (no variance to partition);
    extrapolation_varpart_<period>.tif    (uint8, nodata 255) MESS < 0 under *any* member —
                                          the extrapolation mask paired with the varpart maps.

Range-change metrics (per scenario, present → future, same model and threshold):
    gain / loss / stable / net area in km² (latitude-weighted cell areas) and in % of the
    present suitable area; the shift of the area-weighted centroid of suitable cells (geodesic
    distance on the WGS84 ellipsoid and initial bearing); and the elevational shift (mean
    elevation of suitable cells, future minus present) when the bioclim version carries an
    elevation layer (`bioclim_store add-elevation`), else null with the reason.

Variance partitioning: per cell, a main-effects ANOVA sum-of-squares decomposition of the
full factorial of projections (GCM × SSP, one projection per combination, so the GCM × SSP
interaction cannot be separated from noise and forms the residual). An optional extra factor
(e.g. model parameters: CV-fold or regularisation members) is supported by
`anova_partition`; the pipeline projects one fitted model per scenario, so it reports the
model-parameter component as unavailable. GCMs are unweighted (model democracy).
"""

from __future__ import annotations

import itertools
import tempfile
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from pyproj import Geod

from src.features.raster_sampler import cell_area_km2, open_aligned, with_read_retries
from src.modeling.projection import (
    FLOAT_NODATA,
    GCM_ENSEMBLE_PREFIX,
    ZONE_NODATA,
    _to_cog,
    _write_like,
    same_grid,
)

SD_DDOF = 1
_GEOD = Geod(ellps="WGS84")
# Cells whose members (nearly) agree carry no variance to partition.
_MIN_SS = 1e-12

RANGE_CHANGE_METHOD = (
    "Present and future suitability binarised at the model threshold; areas from "
    "latitude-weighted cell areas (km²); percentages relative to the present suitable area; "
    "centroids are area-weighted means of the suitable cells' unit vectors on the sphere, the "
    "shift is the geodesic distance (WGS84) and initial bearing from present to future "
    "centroid; elevational shift = area-weighted mean elevation of future suitable cells minus "
    "that of present suitable cells."
)
VARPART_METHOD = (
    "Per cell, the variance of projected suitability across the GCM × SSP projections of one "
    "period is split by a two-way ANOVA sum-of-squares decomposition without replication: "
    "GCM and SSP main effects, residual = GCM × SSP interaction. Fractions are per-cell "
    "SS_component / SS_total; the global summary pools sums of squares over land, weighted "
    "by cell area. GCMs are unweighted (model democracy)."
)
MODEL_COMPONENT_UNAVAILABLE = (
    "model-parameter uncertainty (CV-fold / regularisation members) is not partitioned: each "
    "scenario is projected with the single fitted model, so per-member projections do not "
    "exist; the residual is the GCM × SSP interaction only"
)


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested without rasters)
# ---------------------------------------------------------------------------
def _unit_vectors(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    lo, la = np.deg2rad(lon), np.deg2rad(lat)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def _vector_to_lonlat(v: np.ndarray) -> tuple[float, float] | None:
    norm = float(np.linalg.norm(v))
    if norm < 1e-12:
        return None  # e.g. suitable cells spread evenly around the globe: no centroid
    x, y, z = v / norm
    return float(np.rad2deg(np.arctan2(y, x))), float(np.rad2deg(np.arcsin(np.clip(z, -1, 1))))


def area_weighted_centroid(
    lon: np.ndarray, lat: np.ndarray, weight: np.ndarray
) -> tuple[float, float] | None:
    """(lon, lat) of the area-weighted centroid on the sphere: the normalised weighted mean of
    the cells' unit vectors (correct across the antimeridian, unlike averaging degrees)."""
    w = np.asarray(weight, dtype="float64")
    if w.size == 0 or w.sum() <= 0:
        return None
    return _vector_to_lonlat((_unit_vectors(np.asarray(lon), np.asarray(lat)) * w).sum(axis=1))


def geodesic_shift(
    start: tuple[float, float], end: tuple[float, float]
) -> tuple[float, float | None]:
    """Geodesic distance (km, WGS84) and initial bearing (degrees clockwise from north,
    0–360; None for no movement) from `start` to `end`, both (lon, lat)."""
    az, _, dist = _GEOD.inv(start[0], start[1], end[0], end[1])
    km = float(dist) / 1000.0
    return km, (None if km < 1e-9 else float(az) % 360.0)


def bearing_label(deg: float | None) -> str | None:
    if deg is None:
        return None
    names = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
    return names[int(((deg % 360) + 22.5) // 45) % 8]


def anova_partition(y: np.ndarray, factors: Sequence[str]) -> dict[str, np.ndarray]:
    """Main-effects sum-of-squares decomposition of a full factorial without replication.

    `y` has shape (*levels, n_cells): one value per factor-level combination and cell. Returns
    per-cell SS for each factor's main effect, `residual` (all interactions, which cannot be
    separated from noise with one value per combination) and `total`; mains + residual =
    total."""
    k = len(factors)
    if y.ndim != k + 1:
        raise ValueError(f"y must have {k} factor axes plus a cell axis, got shape {y.shape}")
    axes = tuple(range(k))
    n = int(np.prod(y.shape[:k]))
    grand = y.mean(axis=axes)
    total = ((y - grand) ** 2).sum(axis=axes)
    out: dict[str, np.ndarray] = {}
    for i, name in enumerate(factors):
        marginal = y.mean(axis=tuple(j for j in axes if j != i))  # (levels_i, n_cells)
        out[name] = (n / y.shape[i]) * ((marginal - grand) ** 2).sum(axis=0)
    out["residual"] = np.maximum(total - sum(out[f] for f in factors), 0.0)
    out["total"] = total
    return out


def balanced_design(
    combos: Sequence[tuple[str, str]],
) -> tuple[list[str], list[str]] | None:
    """Largest balanced (GCM, SSP) grid among the available projections: the subset of SSPs
    whose common GCMs give the most projections, with at least 2 GCMs and 2 SSPs; None when
    no such grid exists."""
    by_ssp: dict[str, set[str]] = {}
    for gcm, ssp in combos:
        by_ssp.setdefault(ssp, set()).add(gcm)
    ssps = sorted(by_ssp)
    best: tuple[int, list[str], list[str]] | None = None
    for r in range(len(ssps), 1, -1):
        for subset in itertools.combinations(ssps, r):
            gcms = sorted(set.intersection(*(by_ssp[s] for s in subset)))
            if len(gcms) < 2:
                continue
            size = len(gcms) * r
            if best is None or size > best[0]:
                best = (size, gcms, list(subset))
    return None if best is None else (best[1], best[2])


# ---------------------------------------------------------------------------
# Between-GCM spread
# ---------------------------------------------------------------------------
@dataclass
class SpreadOutputs:
    sd: Path
    summary: dict[str, Any]


def gcm_spread(members: Sequence[Path], out_dir: Path, key: str) -> SpreadOutputs:
    """Per-cell standard deviation (ddof = 1) of the GCM members' suitabilities for one
    SSP × period (`sd_ensemble_<key>.tif`), plus its land-area-weighted mean and maximum."""
    if len(members) < 2:
        raise ValueError("the between-GCM spread needs at least two GCMs")
    for m in members[1:]:
        if not same_grid(members[0], m):
            raise ValueError(f"{m.name} is not on the grid of {members[0].name}")
    path = out_dir / f"sd_{GCM_ENSEMBLE_PREFIX}{key}.tif"
    land = weighted = 0.0
    sd_max = 0.0
    srcs = [rasterio.open(m) for m in members]
    try:
        ref = srcs[0]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp) / path.name
            with _write_like(ref, tmp_path, "float32", FLOAT_NODATA, "average") as dst:
                for _, win in ref.block_windows(1):
                    suit = np.stack([s.read(1, window=win) for s in srcs]).astype("float64")
                    valid = (suit != FLOAT_NODATA).all(axis=0)
                    out = np.full(valid.shape, FLOAT_NODATA, dtype="float32")
                    if valid.any():
                        sd = suit.std(axis=0, ddof=SD_DDOF)
                        out[valid] = sd[valid]
                        rows = np.arange(win.row_off, win.row_off + win.height)
                        area = np.broadcast_to(
                            cell_area_km2(ref.transform, rows)[:, None], valid.shape
                        )
                        land += float(area[valid].sum())
                        weighted += float((area * np.where(valid, sd, 0.0)).sum())
                        sd_max = max(sd_max, float(sd[valid].max()))
                    dst.write(out, 1, window=win)
            _to_cog(tmp_path, path, "average")
    finally:
        for s in srcs:
            s.close()
    return SpreadOutputs(
        path,
        {
            "sd_land_mean": round(weighted / land, 4) if land else None,
            "sd_max": round(sd_max, 4),
            "sd_ddof": SD_DDOF,
        },
    )


# ---------------------------------------------------------------------------
# Range-change metrics (present → future)
# ---------------------------------------------------------------------------
def _pct(value: float, base: float) -> float | None:
    return round(100.0 * value / base, 2) if base > 0 else None


def range_change_metrics(
    present: Path,
    future: Path,
    threshold: float,
    elevation: Path | None = None,
    elevation_unavailable_reason: str | None = None,
) -> dict[str, Any]:
    """Range change between two suitability rasters on the same grid at one threshold:
    % gain / loss / net change, stable area, centroid shift and elevational shift (see the
    module docstring). `elevation` is a version-grid elevation raster (read aligned to the
    projection grid); without one, the elevational fields are null with the reason."""
    if not same_grid(present, future):
        raise ValueError(f"{future.name} is not on the grid of {present.name}")
    areas = {"present": 0.0, "future": 0.0, "gain": 0.0, "loss": 0.0, "stable": 0.0}
    vec = {"present": np.zeros(3), "future": np.zeros(3)}
    elev_sum = {"present": 0.0, "future": 0.0}
    elev_area = {"present": 0.0, "future": 0.0}
    with ExitStack() as stack:
        rp = stack.enter_context(rasterio.open(present))
        rf = stack.enter_context(rasterio.open(future))
        ed = stack.enter_context(open_aligned(elevation, future)) if elevation else None
        t = rf.transform
        for _, win in rf.block_windows(1):
            p = rp.read(1, window=win)
            f = rf.read(1, window=win)
            valid = (p != rp.nodata) & (f != rf.nodata)
            if not valid.any():
                continue
            pres = valid & (p >= threshold)
            fut = valid & (f >= threshold)
            rows = np.arange(win.row_off, win.row_off + win.height)
            cols = np.arange(win.col_off, win.col_off + win.width)
            area = np.broadcast_to(cell_area_km2(t, rows)[:, None], valid.shape)
            areas["present"] += float(area[pres].sum())
            areas["future"] += float(area[fut].sum())
            areas["gain"] += float(area[fut & ~pres].sum())
            areas["loss"] += float(area[pres & ~fut].sum())
            areas["stable"] += float(area[pres & fut].sum())
            lon2, lat2 = np.meshgrid(t.c + (cols + 0.5) * t.a, t.f + (rows + 0.5) * t.e)
            elev = elev_ok = None
            if ed is not None:
                elev = with_read_retries(lambda win=win: ed.read(1, window=win)).astype("float64")
                elev_ok = np.isfinite(elev)
                if ed.nodata is not None:
                    elev_ok &= elev != ed.nodata
            for k, mask in (("present", pres), ("future", fut)):
                if not mask.any():
                    continue
                vec[k] += (_unit_vectors(lon2[mask], lat2[mask]) * area[mask]).sum(axis=1)
                if elev is not None and elev_ok is not None:
                    m = mask & elev_ok
                    elev_sum[k] += float((elev[m] * area[m]).sum())
                    elev_area[k] += float(area[m].sum())

    c_present = _vector_to_lonlat(vec["present"]) if areas["present"] > 0 else None
    c_future = _vector_to_lonlat(vec["future"]) if areas["future"] > 0 else None
    shift_km = bearing = None
    if c_present is not None and c_future is not None:
        shift_km, bearing = geodesic_shift(c_present, c_future)

    elev_reason = None
    e_present = e_future = e_shift = None
    if elevation is None:
        elev_reason = elevation_unavailable_reason or "no elevation layer"
    elif elev_area["present"] <= 0 or elev_area["future"] <= 0:
        elev_reason = "no suitable cells with elevation data in the present or the future"
    else:
        e_present = elev_sum["present"] / elev_area["present"]
        e_future = elev_sum["future"] / elev_area["future"]
        e_shift = round(e_future - e_present, 1)
        e_present, e_future = round(e_present, 1), round(e_future, 1)

    a = areas
    return {
        "threshold": threshold,
        "present_suitable_km2": round(a["present"], 1),
        "future_suitable_km2": round(a["future"], 1),
        "gain_km2": round(a["gain"], 1),
        "loss_km2": round(a["loss"], 1),
        "stable_km2": round(a["stable"], 1),
        "net_change_km2": round(a["future"] - a["present"], 1),
        "gain_pct": _pct(a["gain"], a["present"]),
        "loss_pct": _pct(a["loss"], a["present"]),
        "net_change_pct": _pct(a["future"] - a["present"], a["present"]),
        "stable_pct": _pct(a["stable"], a["present"]),
        "centroid_present": (
            {"longitude": round(c_present[0], 4), "latitude": round(c_present[1], 4)}
            if c_present
            else None
        ),
        "centroid_future": (
            {"longitude": round(c_future[0], 4), "latitude": round(c_future[1], 4)}
            if c_future
            else None
        ),
        "centroid_shift_km": round(shift_km, 1) if shift_km is not None else None,
        "centroid_bearing_deg": round(bearing, 1) if bearing is not None else None,
        "centroid_bearing_label": bearing_label(bearing),
        "elevation_present_mean_m": e_present,
        "elevation_future_mean_m": e_future,
        "elevation_shift_m": e_shift,
        "elevation_status": "available" if e_shift is not None else "unavailable",
        "elevation_reason": elev_reason,
        "method": RANGE_CHANGE_METHOD,
    }


# ---------------------------------------------------------------------------
# Variance partitioning (GCM × SSP [× model] per period)
# ---------------------------------------------------------------------------
@dataclass
class VariancePartitionOutputs:
    rasters: dict[str, Path]  # component → fraction raster
    extrapolation: Path
    summary: dict[str, Any]


def variance_partition(
    members: Mapping[tuple[str, ...], tuple[Path, Path]],
    factors: Sequence[str],
    out_dir: Path,
    period: str,
) -> VariancePartitionOutputs:
    """Per-cell variance partitioning of projected suitability over a full factorial of
    projections. `members` maps a level tuple (one level per factor, e.g. (gcm, ssp)) →
    (suitability, extrapolation) rasters on one grid; every combination must be present.
    Writes one fraction raster per factor plus `residual`, and the any-member extrapolation
    mask; the summary holds land-area-weighted global fractions."""
    factors = list(factors)
    levels = [sorted({k[i] for k in members}) for i in range(len(factors))]
    combos = list(itertools.product(*levels))
    missing = [c for c in combos if c not in members]
    if missing:
        raise ValueError(f"unbalanced design: missing {missing[:3]}")
    if any(len(lv) < 2 for lv in levels):
        raise ValueError("every factor needs at least two levels")
    first = members[combos[0]][0]
    for c in combos[1:]:
        if not same_grid(first, members[c][0]):
            raise ValueError(f"projection {c} is not on the grid of {combos[0]}")
    components = [*factors, "residual"]
    paths = {c: out_dir / f"varpart_{period}_{c}.tif" for c in components}
    extra_path = out_dir / f"extrapolation_varpart_{period}.tif"
    shape = tuple(len(lv) for lv in levels)
    pooled = dict.fromkeys([*components, "total"], 0.0)
    frac_sum = dict.fromkeys(components, 0.0)
    frac_area = land = extrapolated = 0.0
    srcs = [(rasterio.open(members[c][0]), rasterio.open(members[c][1])) for c in combos]
    try:
        ref = srcs[0][0]
        with tempfile.TemporaryDirectory() as tmp:
            tmps = {c: Path(tmp) / p.name for c, p in paths.items()}
            writers = {
                c: _write_like(ref, tmps[c], "float32", FLOAT_NODATA, "average") for c in components
            }
            tmp_extra = Path(tmp) / extra_path.name
            w_extra = _write_like(ref, tmp_extra, "uint8", ZONE_NODATA, "mode")
            try:
                for _, win in ref.block_windows(1):
                    suit = np.stack([s.read(1, window=win) for s, _ in srcs]).astype("float64")
                    extra = np.stack([e.read(1, window=win) for _, e in srcs])
                    valid = (suit != FLOAT_NODATA).all(axis=0) & (extra != ZONE_NODATA).all(axis=0)
                    h, w = valid.shape
                    rows = np.arange(win.row_off, win.row_off + h)
                    area = np.broadcast_to(cell_area_km2(ref.transform, rows)[:, None], (h, w))
                    ext = np.full((h, w), ZONE_NODATA, dtype="uint8")
                    ext[valid] = (extra == 1).any(axis=0)[valid].astype("uint8")
                    w_extra.write(ext, 1, window=win)
                    out = {c: np.full((h, w), FLOAT_NODATA, dtype="float32") for c in components}
                    if valid.any():
                        y = suit[:, valid].reshape(*shape, -1)
                        ss = anova_partition(y, factors)
                        a = area[valid]
                        land += float(a.sum())
                        extrapolated += float(a[ext[valid] == 1].sum())
                        pooled["total"] += float((ss["total"] * a).sum())
                        has_var = ss["total"] > _MIN_SS
                        frac_area += float(a[has_var].sum())
                        for c in components:
                            pooled[c] += float((ss[c] * a).sum())
                            fr = np.full(ss["total"].shape, FLOAT_NODATA, dtype="float64")
                            fr[has_var] = ss[c][has_var] / ss["total"][has_var]
                            frac_sum[c] += float((fr[has_var] * a[has_var]).sum())
                            out[c][valid] = fr.astype("float32")
                    for c in components:
                        writers[c].write(out[c], 1, window=win)
            finally:
                for wr in writers.values():
                    wr.close()
                w_extra.close()
            for c in components:
                _to_cog(tmps[c], paths[c], "average")
            _to_cog(tmp_extra, extra_path, "mode")
    finally:
        for s, e in srcs:
            s.close()
            e.close()

    n = len(combos)
    summary: dict[str, Any] = {
        "period": period,
        "factors": factors,
        "levels": {f: lv for f, lv in zip(factors, levels, strict=True)},
        "n_projections": n,
        "components": components,
        "fractions": {
            c: (round(pooled[c] / pooled["total"], 4) if pooled["total"] > 0 else None)
            for c in components
        },
        "mean_cell_fractions": {
            c: (round(frac_sum[c] / frac_area, 4) if frac_area > 0 else None) for c in components
        },
        # Population variance across the n projections, area-weighted mean over land.
        "mean_variance": round(pooled["total"] / n / land, 6) if land else None,
        "land_fraction_with_variance": round(frac_area / land, 4) if land else None,
        "extrapolated_any_projection_land_fraction": (
            round(extrapolated / land, 4) if land else 0.0
        ),
        "method": VARPART_METHOD,
    }
    return VariancePartitionOutputs(paths, extra_path, summary)


def describe_scenario_name(name: str) -> tuple[str, str, str] | None:
    """(gcm, ssp, period) of a `<gcm>_<ssp>_<period>` scenario name (None otherwise)."""
    if name.startswith(GCM_ENSEMBLE_PREFIX):
        return None
    parts = name.rsplit("_", 2)
    if len(parts) != 3 or not all(parts):
        return None
    return parts[0], parts[1], parts[2]

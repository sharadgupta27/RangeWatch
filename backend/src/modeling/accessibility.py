"""BAM "M" (movement / accessibility) layer and establishment likelihood.

The BAM framework (Soberón & Peterson 2005; Soberón 2007) separates three conditions for a
species to occur in a place: suitable **A**biotic conditions, suitable **B**iotic conditions
and **M**ovement — the place must be reachable from existing populations. A climate-only
SDM estimates A alone. This module adds an explicit, documented M and keeps three products
apart:

    suitability.tif    A — climatic suitability (the model's projection; unchanged)
    accessibility.tif  M — how reachable each cell is, 0–1 (this module)
    establishment.tif  A × M — climatically suitable *and* reachable, 0–1 (this module)

None of them is invasion risk, and the severity index is **not** changed by them: it remains
the documented weighted composite of suitability, climate analogy, spread rate and impact
prior (CLAUDE.md constraint 7). How M could enter severity is proposed, not implemented, in
docs/adr/0004-accessibility-and-severity.md.

Accessibility (float32, nodata −9999, on the projection grid of the model version):

* **Dispersal** d = exp(−D / s): D is the great-circle distance (km) from the cell centre to
  the nearest established population — the version's quality-filtered occurrence records with
  an effective range label of native or introduced (the same records the training used, after
  data-quality and annotation exclusions) — and s = SDM_ACCESS_KERNEL_KM is the mean
  dispersal distance of a negative-exponential kernel (default 100 km: d = 0.37 at 100 km,
  0.05 at 300 km, 0.01 at 460 km). Distances are computed on the sphere: cell centres and
  records become 3-D unit vectors, the nearest record is found with a KD-tree (chord
  distance, monotone in great-circle distance) and converted back with D = 2R·asin(c/2).
  Cells farther than s·ln(10⁴) (d < 10⁻⁴) are set to 0 without an exact search, which keeps
  10′ and 2.5′ global grids fast.
* **Human-mediated** h (optional): registered static bias layers (`bioclim_store
  add-bias-layer`: travel time to cities, road distance, population density / human
  footprint). Each layer, after its registered transform, is rescaled to [0, 1] between its
  2nd and 98th percentiles over land (clipped; its minimum and maximum when those two
  coincide, i.e. a mostly constant layer), and inverted for layers whose larger values
  mean *less* human presence (direction "decreasing", e.g. travel time). h is the mean of the
  available layers; cells where a layer has no data use the remaining layers (h = 0 if none).
* **Combination**: M = 1 − (1 − d)(1 − w·h), the probability that at least one of two
  independent pathways reaches the cell, with w = SDM_ACCESS_HUMAN_WEIGHT (default 0.5) the
  largest probability human transport alone can confer. Without human layers M = d, and the
  reason is logged with the version.

Establishment likelihood E = suitability × M (both 0–1). It is a separate map, never a
replacement of the suitability map, and the extrapolation (MESS) caveats of suitability
apply to it unchanged.
"""

from __future__ import annotations

import logging
import math
import tempfile
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.windows import Window
from scipy.spatial import cKDTree

from src.domain import BAM_EXPLANATION  # noqa: F401  (re-exported)
from src.features.raster_sampler import (
    bias_layer_on_grid,
    bias_layer_quantiles,
    cell_area_km2,
    registered_bias_layers,
)
from src.modeling.projection import FLOAT_NODATA, _to_cog, _write_like

log = logging.getLogger(__name__)

EARTH_RADIUS_KM = 6_371.0088
ACCESSIBILITY_RASTER = "accessibility.tif"
ESTABLISHMENT_RASTER = "establishment.tif"
# Kernel values below this are treated as 0 (no exact nearest-record search beyond it).
KERNEL_FLOOR = 1e-4
# Robust range used to rescale a human-mediated layer to [0, 1].
HUMAN_RESCALE_QUANTILES = (0.02, 0.98)
# Cells per processing block (~1M: 120 global rows at 2.5′, all 1080 rows at 10′).
_BLOCK_CELLS = 1_048_576
ESTABLISHED_LABELS = ("native", "introduced")
# Accessibility at or above this counts as "accessible" in the summaries (d = 0.5 ⇔ D ≈ 0.69 s).
ACCESSIBLE_MIN = 0.5

ACCESSIBILITY_FORMULA = (
    "M = 1 − (1 − d)(1 − w·h); d = exp(−D / s) with D the great-circle distance to the nearest "
    "established population record and s the kernel scale; h = mean of the rescaled human-"
    "mediated layers (0 when none); w = human weight"
)
ESTABLISHMENT_FORMULA = "E = suitability (A) × accessibility (M)"


@dataclass
class AccessibilityConfig:
    kernel_km: float = 100.0
    # None = every registered bias layer; [] = dispersal only.
    human_layers: list[str] | None = None
    human_weight: float = 0.5

    def __post_init__(self) -> None:
        if not self.kernel_km > 0:
            raise ValueError("access kernel scale must be > 0 km")
        if not 0.0 <= self.human_weight <= 1.0:
            raise ValueError("access human weight must lie in [0, 1]")

    @property
    def cutoff_km(self) -> float:
        return self.kernel_km * math.log(1.0 / KERNEL_FLOOR)


@dataclass
class HumanLayer:
    name: str
    direction: str
    transform: str
    lo: float
    hi: float
    citation: str | None = None
    sha256: str | None = None
    quantiles: tuple[float, float] = HUMAN_RESCALE_QUANTILES

    def scale(self, values: np.ndarray) -> np.ndarray:
        span = self.hi - self.lo
        r = (
            np.clip((values - self.lo) / span, 0.0, 1.0)
            if span > 0
            else np.where(np.isnan(values), np.nan, 0.0)
        )
        return r if self.direction == "increasing" else 1.0 - r

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "direction": self.direction,
            "transform": self.transform,
            "rescale_quantiles": list(self.quantiles),
            "rescale_range": [round(self.lo, 6), round(self.hi, 6)],
            "citation": self.citation,
            "sha256": self.sha256,
        }


@dataclass
class AccessibilityOutputs:
    accessibility: Path
    establishment: Path
    info: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def unit_vectors(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Points on the unit sphere (n, 3) for degrees lon/lat."""
    lo = np.deg2rad(np.asarray(lon, dtype="float64"))
    la = np.deg2rad(np.asarray(lat, dtype="float64"))
    cl = np.cos(la)
    return np.column_stack([cl * np.cos(lo), cl * np.sin(lo), np.sin(la)])


def chord_to_km(chord: np.ndarray) -> np.ndarray:
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))


def km_to_chord(km: float) -> float:
    return 2.0 * math.sin(min(km / EARTH_RADIUS_KM, math.pi) / 2.0)


def dispersal_kernel(distance_km: np.ndarray, kernel_km: float) -> np.ndarray:
    """Negative-exponential kernel exp(−D / s); 0 where the distance is infinite."""
    d = np.exp(-np.asarray(distance_km, dtype="float64") / kernel_km)
    d[d < KERNEL_FLOOR] = 0.0
    return d


class NearestSource:
    """Great-circle distance from arbitrary points to the nearest source point."""

    def __init__(self, lon: Sequence[float], lat: Sequence[float]):
        self.tree = cKDTree(unit_vectors(np.asarray(lon), np.asarray(lat)))

    def distance_km(
        self, lon: np.ndarray, lat: np.ndarray, max_km: float | None = None
    ) -> np.ndarray:
        """Distance (km) to the nearest source; inf beyond `max_km`."""
        bound = km_to_chord(max_km) * (1 + 1e-9) if max_km is not None else np.inf
        chord, _ = self.tree.query(
            unit_vectors(lon, lat), k=1, distance_upper_bound=bound, workers=-1
        )
        out = np.full(len(chord), np.inf)
        ok = np.isfinite(chord)
        out[ok] = chord_to_km(chord[ok])
        return out


def established_sources(
    lon: Sequence[float], lat: Sequence[float], labels: Sequence[str]
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Established-population records (effective label native or introduced), de-duplicated
    to ~1 km (0.01°) so dense clusters do not inflate the search tree."""
    lon_a = np.asarray(lon, dtype="float64")
    lat_a = np.asarray(lat, dtype="float64")
    lab = np.asarray(labels, dtype=str)
    keep = np.isin(lab, ESTABLISHED_LABELS) & np.isfinite(lon_a) & np.isfinite(lat_a)
    counts = {k: int((lab[keep] == k).sum()) for k in ESTABLISHED_LABELS}
    if not keep.any():
        return np.zeros(0), np.zeros(0), {**counts, "n_unique_sites": 0}
    pts = np.unique(np.round(np.column_stack([lon_a[keep], lat_a[keep]]), 2), axis=0)
    return pts[:, 0], pts[:, 1], {**counts, "n_unique_sites": int(len(pts))}


# ---------------------------------------------------------------------------
# Human-mediated layers
# ---------------------------------------------------------------------------
def human_layers(
    bioclim_root: Path, version: str, requested: list[str] | None
) -> tuple[list[HumanLayer], list[dict[str, Any]]]:
    """The human-mediated layers to use, and a record of the ones that were skipped."""
    registered = registered_bias_layers(bioclim_root, version)
    names = list(registered) if requested is None else list(requested)
    used: list[HumanLayer] = []
    skipped: list[dict[str, Any]] = []
    for name in names:
        entry = registered.get(name)
        if entry is None:
            skipped.append({"name": name, "reason": f"not registered for {version}"})
            continue
        if entry.get("direction") not in ("increasing", "decreasing"):
            skipped.append({"name": name, "reason": "registered without a valid direction"})
            continue
        try:
            lo, hi, vmin, vmax = bias_layer_quantiles(
                bioclim_root, version, name, (*HUMAN_RESCALE_QUANTILES, 0.0, 1.0)
            )
        except (OSError, KeyError, ValueError) as exc:
            skipped.append({"name": name, "reason": f"{type(exc).__name__}: {exc}"})
            continue
        if not (np.isfinite(lo) and np.isfinite(hi)):
            skipped.append({"name": name, "reason": "no data over land"})
            continue
        quantiles = HUMAN_RESCALE_QUANTILES
        if hi <= lo:  # mostly constant layer (e.g. few populated cells): use its full range
            lo, hi, quantiles = vmin, vmax, (0.0, 1.0)
        used.append(
            HumanLayer(
                name=name,
                direction=entry["direction"],
                transform=entry.get("transform", "none"),
                lo=lo,
                hi=hi,
                citation=entry.get("citation"),
                sha256=entry.get("sha256"),
                quantiles=quantiles,
            )
        )
    return used, skipped


def combine(d: np.ndarray, h: np.ndarray | None, weight: float) -> np.ndarray:
    """M = 1 − (1 − d)(1 − w·h): either pathway can make a cell accessible."""
    if h is None:
        return d
    return 1.0 - (1.0 - d) * (1.0 - weight * np.nan_to_num(h, nan=0.0))


# ---------------------------------------------------------------------------
# Rasters
# ---------------------------------------------------------------------------
def accessibility_maps(
    suitability: Path,
    zones: Path | None,
    source_lon: Sequence[float],
    source_lat: Sequence[float],
    source_labels: Sequence[str],
    out_dir: Path,
    cfg: AccessibilityConfig,
    bioclim_root: Path | None = None,
    bioclim_version: str | None = None,
) -> AccessibilityOutputs:
    """accessibility.tif and establishment.tif on the grid of `suitability` (the version's
    projection grid), plus the lineage record: parameters, components used, summaries."""
    src_lon, src_lat, src_counts = established_sources(source_lon, source_lat, source_labels)
    if not len(src_lon):
        raise ValueError(
            "no established-population records (native or introduced) to disperse from"
        )
    nearest = NearestSource(src_lon, src_lat)
    layers: list[HumanLayer] = []
    skipped: list[dict[str, Any]] = []
    if bioclim_root is not None and bioclim_version is not None:
        layers, skipped = human_layers(bioclim_root, bioclim_version, cfg.human_layers)
    if cfg.human_layers == []:
        human_reason = "disabled (SDM_ACCESS_HUMAN_LAYERS is empty)"
    elif not layers:
        human_reason = (
            "no human-mediated layer registered for the climate version "
            "(`bioclim_store add-bias-layer`)"
            if not skipped
            else "none of the requested human-mediated layers is usable"
        )
    else:
        human_reason = None
    if human_reason:
        log.info("Accessibility: dispersal only — %s", human_reason)
    else:
        log.info(
            "Accessibility: dispersal + human-mediated (%s)", ", ".join(x.name for x in layers)
        )

    acc_path = out_dir / ACCESSIBILITY_RASTER
    est_path = out_dir / ESTABLISHMENT_RASTER
    area_land = area_acc = acc_sum = est_sum = 0.0
    cand_area = cand_acc_sum = cand_est_sum = cand_accessible = 0.0
    suit_sum = 0.0
    with rasterio.open(suitability) as src, tempfile.TemporaryDirectory() as tmp:
        zsrc = rasterio.open(zones) if zones is not None else None
        t = src.transform
        rows_per = max(1, _BLOCK_CELLS // max(src.width, 1))
        cols = np.arange(src.width)
        lon_row = t.c + (cols + 0.5) * t.a
        try:
            with (
                _write_like(
                    src, Path(tmp) / acc_path.name, "float32", FLOAT_NODATA, "average"
                ) as w_acc,
                _write_like(
                    src, Path(tmp) / est_path.name, "float32", FLOAT_NODATA, "average"
                ) as w_est,
                _HumanReaders(bioclim_root, bioclim_version, layers, src) as human,
            ):
                for row_off in range(0, src.height, rows_per):
                    h_rows = min(rows_per, src.height - row_off)
                    win = Window(0, row_off, src.width, h_rows)
                    suit = src.read(1, window=win).astype("float64")
                    valid = suit != src.nodata
                    rows = np.arange(row_off, row_off + h_rows)
                    acc = np.full(suit.shape, FLOAT_NODATA, dtype="float32")
                    est = np.full(suit.shape, FLOAT_NODATA, dtype="float32")
                    if valid.any():
                        r_i, c_i = np.nonzero(valid)
                        lat = t.f + (rows[r_i] + 0.5) * t.e
                        dist = nearest.distance_km(lon_row[c_i], lat, cfg.cutoff_km)
                        d = dispersal_kernel(dist, cfg.kernel_km)
                        hv = human.read(win, valid)
                        m = np.clip(combine(d, hv, cfg.human_weight), 0.0, 1.0)
                        s = np.clip(suit[valid], 0.0, 1.0)
                        e = s * m
                        acc[valid] = m
                        est[valid] = e
                        area = cell_area_km2(t, rows)[r_i]
                        area_land += float(area.sum())
                        acc_sum += float((area * m).sum())
                        est_sum += float((area * e).sum())
                        suit_sum += float((area * s).sum())
                        area_acc += float(area[m >= ACCESSIBLE_MIN].sum())
                        if zsrc is not None:
                            z = zsrc.read(1, window=win)[valid]
                            cand = z == 3
                            cand_area += float(area[cand].sum())
                            cand_acc_sum += float((area[cand] * m[cand]).sum())
                            cand_est_sum += float((area[cand] * e[cand]).sum())
                            cand_accessible += float(area[cand & (m >= ACCESSIBLE_MIN)].sum())
                    w_acc.write(acc, 1, window=win)
                    w_est.write(est, 1, window=win)
        finally:
            if zsrc is not None:
                zsrc.close()
        _to_cog(Path(tmp) / acc_path.name, acc_path, "average")
        _to_cog(Path(tmp) / est_path.name, est_path, "average")

    def ratio(a: float, b: float) -> float | None:
        return round(a / b, 4) if b > 0 else None

    components = ["dispersal", *(["human_mediated"] if layers else [])]
    info: dict[str, Any] = {
        "status": "available",
        "framework": "BAM (Soberón & Peterson 2005): suitability = A, accessibility = M",
        "formula": ACCESSIBILITY_FORMULA,
        "establishment_formula": ESTABLISHMENT_FORMULA,
        "components": components,
        "dispersal": {
            "kernel": "negative_exponential",
            "kernel_km": cfg.kernel_km,
            "cutoff_km": round(cfg.cutoff_km, 1),
            "distance": "great-circle (haversine via 3-D KD-tree on unit vectors)",
            "sources": "quality-filtered records with effective range label native or introduced",
            "n_source_records": {k: src_counts[k] for k in ESTABLISHED_LABELS},
            "n_source_sites": src_counts["n_unique_sites"],
        },
        "human_mediated": {
            "used": bool(layers),
            "weight": cfg.human_weight,
            "combination": "mean of rescaled layers",
            "layers": [x.describe() for x in layers],
            "skipped": skipped,
            **({"reason": human_reason} if human_reason else {}),
        },
        "accessible_min": ACCESSIBLE_MIN,
        "summary": {
            "land_mean_accessibility": ratio(acc_sum, area_land),
            "land_accessible_fraction": ratio(area_acc, area_land),
            "land_mean_suitability": ratio(suit_sum, area_land),
            "land_mean_establishment": ratio(est_sum, area_land),
            "candidate_mean_accessibility": ratio(cand_acc_sum, cand_area),
            "candidate_accessible_fraction": ratio(cand_accessible, cand_area),
            "candidate_mean_establishment": ratio(cand_est_sum, cand_area),
        },
        "affects_severity": False,
        "note": "Separate products: the severity index does not use accessibility or "
        "establishment (see docs/adr/0004-accessibility-and-severity.md).",
    }
    return AccessibilityOutputs(acc_path, est_path, info)


class _HumanReaders:
    """Context manager holding every human-mediated layer open on the projection grid;
    `read(window, valid)` returns h (mean of the rescaled layers) at the valid cells, or None
    when no layer is used."""

    def __init__(self, root: Path | None, version: str | None, layers: list[HumanLayer], src: Any):
        self.root, self.version, self.layers, self.src = root, version, layers, src
        self._readers: list[Any] = []
        self._stack = ExitStack()

    def __enter__(self) -> _HumanReaders:
        if self.layers and self.root is not None and self.version is not None:
            with ExitStack() as es:
                for layer in self.layers:
                    self._readers.append(
                        es.enter_context(
                            bias_layer_on_grid(
                                self.root,
                                self.version,
                                layer.name,
                                self.src.transform,
                                self.src.width,
                                self.src.height,
                                self.src.crs,
                            )
                        )
                    )
                self._stack = es.pop_all()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stack.close()

    def read(self, win: Window, valid: np.ndarray) -> np.ndarray | None:
        if not self._readers:
            return None
        total = np.zeros(int(valid.sum()))
        n = np.zeros(int(valid.sum()))
        for layer, read in zip(self.layers, self._readers, strict=True):
            r = layer.scale(read(win)[valid])
            ok = np.isfinite(r)
            total[ok] += r[ok]
            n[ok] += 1
        return np.where(n > 0, total / np.maximum(n, 1), 0.0)

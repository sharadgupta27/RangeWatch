"""Map-layer descriptors: tile URL templates for titiler (rasters) and pg_tileserv (vectors).

The browser loads tiles straight from the tile servers; this endpoint only tells it where
they are, how to style them and which caveats must accompany them. A MESS layer is always
returned together with any suitability projection; models trained with the advanced
diagnostics also get exDet, MOP, Shape, AOA and consensus views plus a consensus overlay.
"""

from __future__ import annotations

import json
from typing import Annotated, Any
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, status

from src.api.deps import artifacts_dep, repository_dep, settings_dep
from src.api.schemas import (
    HiresLayer,
    LayerCaveats,
    LayerSet,
    LegendEntry,
    RasterLayer,
    ScenarioLayer,
    VariancePartitionOut,
    VectorLayer,
)
from src.config import Settings
from src.domain import CHANGE_LABELS, PREDICTOR_DESCRIPTIONS, ZONE_LABELS
from src.features.raster_sampler import METADATA_FILENAME, BioclimMetadata
from src.persistence.artifact_store import ArtifactStore
from src.persistence.repository import Repository

router = APIRouter(prefix="/species/{taxon_key}/layers", tags=["layers"])
RepoDep = Annotated[Repository, Depends(repository_dep)]

ZONE_RGBA = {0: (0, 0, 0, 0), 1: (42, 157, 143, 200), 2: (244, 162, 97, 220), 3: (214, 40, 40, 230)}
SUITABILITY_RAMP = [
    (0.0, "#440154"),
    (0.25, "#3b528b"),
    (0.5, "#21918c"),
    (0.75, "#5ec962"),
    (1.0, "#fde725"),
]
MESS_RAMP = [
    (-50.0, "#b2182b"),
    (-10.0, "#ef8a62"),
    (0.0, "#f7f7f7"),
    (25.0, "#67a9cf"),
    (50.0, "#2166ac"),
]
# effort.tif holds log10(records + 1); the ramp spans 1 to 10,000 records per pixel.
EFFORT_LOG_MAX = 4.0
EFFORT_RAMP = [
    (0.0, "#000004"),
    (1.0, "#51127c"),
    (2.0, "#b73779"),
    (3.0, "#fc8961"),
    (4.0, "#fcfdbf"),
]
_BIG = 1e30  # open interval bound for titiler interval colormaps (JSON has no infinity)
EXDET_BINS = [
    (-_BIG, -1.0, "#67001f", "NT1 < −1 · strong univariate novelty"),
    (-1.0, 0.0, "#d6604d", "NT1 < 0 · predictor outside training range"),
    (0.0, 0.5, "#2166ac", "NT2 < 0.5 · analogous"),
    (0.5, 1.0, "#92c5de", "NT2 0.5–1 · analogous"),
    (1.0, 2.0, "#fdb863", "NT2 1–2 · novel combination"),
    (2.0, _BIG, "#e66101", "NT2 > 2 · strongly novel combination"),
]
CONSENSUS_COLORS = ["#4393c3", "#fee5d9", "#fcae91", "#fb6a4a", "#de2d26", "#a50f15"]
# Categorical palette for the limiting-factor map (Okabe–Ito + extensions), "none" in grey.
LIMITING_COLORS = [
    "#e69f00",
    "#56b4e9",
    "#009e73",
    "#f0e442",
    "#0072b2",
    "#d55e00",
    "#cc79a7",
    "#999933",
    "#882255",
    "#44aa99",
    "#117733",
    "#332288",
    "#aa4499",
    "#88ccee",
    "#ddcc77",
    "#661100",
    "#6699cc",
    "#aa4466",
    "#4477aa",
]
LIMITING_NONE_COLOR = "#bdbdbd"
CHANGE_COLORS = {0: "#00000000", 1: "#1a9850", 2: "#d73027", 3: "#91bfdb"}
# GCM agreement (U7): 0 GCMs transparent, then a purple ramp up to "all GCMs".
GCM_AGREEMENT_RAMP = ["#dadaeb", "#bcbddc", "#9e9ac8", "#807dba", "#6a51a3", "#54278f", "#3f007d"]
BINARY_COLORS = {0: "#00000000", 1: "#2a9d8f"}
# Haze in the colour of the MESS overlay, denser the more diagnostics agree on extrapolation.
CONSENSUS_HAZE_ALPHA = [0, 50, 85, 120, 155, 190]
HAZE_RGB = (226, 232, 240)


def _rgba(hex_color: str, alpha: int = 255) -> list[int]:
    return [int(hex_color[i : i + 2], 16) for i in (1, 3, 5)] + [alpha]


def _threshold_bins(t: float) -> list[tuple[float, float, str, str]]:
    """Classes relative to a diagnostic's threshold: blue within it, red beyond it."""
    return [
        (-_BIG, 0.5 * t, "#2166ac", f"< {0.5 * t:.3g}"),
        (0.5 * t, t, "#92c5de", f"{0.5 * t:.3g}–{t:.3g} · within threshold"),
        (t, 1.5 * t, "#f4a582", f"{t:.3g}–{1.5 * t:.3g} · beyond threshold"),
        (1.5 * t, 2 * t, "#d6604d", f"{1.5 * t:.3g}–{2 * t:.3g}"),
        (2 * t, _BIG, "#67001f", f"> {2 * t:.3g} · over 2× threshold"),
    ]


def _cog_tiles(settings: Settings, artifacts: ArtifactStore, uri: str, params: str) -> str:
    return (
        f"{settings.titiler_public_url}/cog/tiles/WebMercatorQuad/{{z}}/{{x}}/{{y}}.png"
        f"?url={artifacts.titiler_url(uri)}&{params}"
    )


def _suitability_layer(
    settings: Settings, artifacts: ArtifactStore, uri: str, lid: str, label: str, description: str
) -> RasterLayer:
    return RasterLayer(
        id=lid,
        label=label,
        kind="continuous",
        tile_url=_cog_tiles(
            settings,
            artifacts,
            uri,
            "rescale=0,1&colormap_name=viridis&nodata=-9999&resampling=nearest",
        ),
        legend=[LegendEntry(value=v, color=c, label=f"{v:.2f}") for v, c in SUITABILITY_RAMP],
        description=description,
    )


def _interval_layer(
    settings: Settings,
    artifacts: ArtifactStore,
    uri: str,
    lid: str,
    label: str,
    bins: list[tuple[float, float, str, str]],
    description: str,
) -> RasterLayer:
    """A continuous diagnostic rendered in classes through a titiler interval colormap."""
    cmap = quote(json.dumps([[[lo, hi], _rgba(c)] for lo, hi, c, _ in bins]), safe="")
    return RasterLayer(
        id=lid,
        label=label,
        kind="categorical",
        tile_url=_cog_tiles(
            settings, artifacts, uri, f"colormap={cmap}&nodata=-9999&resampling=nearest"
        ),
        legend=[LegendEntry(value=i, color=c, label=t) for i, (_, _, c, t) in enumerate(bins)],
        description=description,
    )


def _consensus_overlay(
    settings: Settings, artifacts: ArtifactStore, uri: str, lid: str, label: str
) -> RasterLayer:
    cmap = {str(n): [*HAZE_RGB, a] for n, a in enumerate(CONSENSUS_HAZE_ALPHA)}
    return RasterLayer(
        id=lid,
        label=label,
        kind="categorical",
        tile_url=_cog_tiles(
            settings,
            artifacts,
            uri,
            f"colormap={quote(json.dumps(cmap), safe='')}&nodata=255&resampling=nearest",
        ),
        legend=[
            LegendEntry(
                value=n,
                color="#{:02x}{:02x}{:02x}{:02x}".format(*HAZE_RGB, CONSENSUS_HAZE_ALPHA[n]),
                label=f"{n} of 5 diagnostics flag extrapolation",
            )
            for n in range(1, 6)
        ],
        description="Haze grows with the number of extrapolation diagnostics (MESS, exDet, "
        "MOP, Shape, AOA) that flag the cell: the denser it is, the less the suitability "
        "underneath can be trusted.",
    )


def _diagnostic_layers(
    settings: Settings, artifacts: ArtifactStore, a: dict[str, Any], ext: dict[str, Any]
) -> list[RasterLayer]:
    """exDet / MOP / Shape / AOA / consensus map views of one model version."""
    thr = {d["id"]: d["threshold"] for d in ext.get("diagnostics", [])}
    out: list[RasterLayer] = []
    if "exdet" in a:
        out.append(
            _interval_layer(
                settings,
                artifacts,
                a["exdet"],
                "exdet",
                "exDet novelty",
                EXDET_BINS,
                "Extrapolation Detection (Mesgaran et al. 2014). NT1 < 0: a predictor lies "
                "outside its training range (univariate novelty — the cells MESS flags). "
                "NT2 > 1: every predictor is in range but their combination was never seen "
                "in training (novel correlation structure), which MESS cannot detect.",
            )
        )
    specs = {
        "mop": (
            "MOP distance",
            "Mobility-Oriented Parity (Owens et al. 2013; Cobos et al. 2024): mean "
            f"standardised distance to the closest {ext.get('mop_percentage', 1):g}% of "
            "training conditions.",
        ),
        "shape": (
            "Shape extrapolation",
            "Shape (Velazco et al. 2024): Mahalanobis distance to the nearest training point "
            "relative to the training data's mean distance to its centroid (× 100).",
        ),
        "aoa": (
            "AOA dissimilarity index",
            "Area of Applicability (Meyer & Pebesma 2021): distance to the nearest training "
            "point in the importance-weighted predictor space, relative to the mean distance "
            "between training points. Beyond the threshold the cell is outside the AOA, where "
            "the model's cross-validated performance does not carry over.",
        ),
    }
    for key, (label, text) in specs.items():
        t = thr.get(key)
        if key not in a or not t or t <= 0:
            continue
        out.append(
            _interval_layer(
                settings,
                artifacts,
                a[key],
                key,
                label,
                _threshold_bins(t),
                f"{text} Threshold {t:.3g}: outlier-trimmed maximum of the training points' "
                "values against the other spatial CV folds.",
            )
        )
    if "consensus" in a:
        cmap = quote(
            json.dumps({str(n): _rgba(c, 220) for n, c in enumerate(CONSENSUS_COLORS)}), safe=""
        )
        out.append(
            RasterLayer(
                id="consensus",
                label="Extrapolation consensus",
                kind="categorical",
                tile_url=_cog_tiles(
                    settings,
                    artifacts,
                    a["consensus"],
                    f"colormap={cmap}&nodata=255" "&resampling=nearest",
                ),
                legend=[
                    LegendEntry(
                        value=n,
                        color=c,
                        label="no diagnostic flags extrapolation" if n == 0 else f"{n} of 5",
                    )
                    for n, c in enumerate(CONSENSUS_COLORS)
                ],
                description="How many of the five diagnostics (MESS, exDet, MOP, Shape, AOA) "
                "flag the cell as extrapolation. They test different things — range, "
                "combinations, distance to analogous conditions, distance in the model's "
                "weighted space — so agreement is stronger evidence than any one of them.",
            )
        )
    return out


def _categorical(
    settings: Settings,
    artifacts: ArtifactStore,
    uri: str,
    lid: str,
    label: str,
    classes: dict[int, tuple[str, str]],
    description: str,
) -> RasterLayer:
    """uint8 raster with a fixed class → colour map (nodata 255)."""
    cmap = {
        str(k): _rgba(c[:7], int(c[7:9], 16) if len(c) > 7 else 220)
        for k, (c, _) in classes.items()
    }
    return RasterLayer(
        id=lid,
        label=label,
        kind="categorical",
        tile_url=_cog_tiles(
            settings,
            artifacts,
            uri,
            f"colormap={quote(json.dumps(cmap), safe='')}&nodata=255&resampling=nearest",
        ),
        legend=[
            LegendEntry(value=k, color=c[:7], label=t)
            for k, (c, t) in classes.items()
            if not c.endswith("00") or len(c) == 7
        ],
        description=description,
    )


def _gcm_agreement_layer(
    settings: Settings, artifacts: ArtifactStore, name: str, label: str, ens: dict[str, Any]
) -> RasterLayer:
    n = int(ens["n_gcms"])
    ramp = GCM_AGREEMENT_RAMP
    classes = {0: ("#00000000", "no GCM")}
    for v in range(1, n + 1):
        color = ramp[round((v - 1) * (len(ramp) - 1) / max(n - 1, 1))]
        classes[v] = (color, f"{v} of {n} GCMs" + (" (all)" if v == n else ""))
    return _categorical(
        settings,
        artifacts,
        ens["agreement"],
        f"gcm-agreement:{name}",
        f"GCM agreement — {label}",
        classes,
        f"How many of the {n} GCMs ({', '.join(ens['gcms'])}) call the cell suitable at the "
        "model threshold. Low agreement = the projection depends on the climate model; check "
        "the ensemble's extrapolation mask too.",
    )


# ------------------------------------------------------------------ GCM spread, variance partition
# Between-GCM standard deviation of suitability (0–1 scale; two GCMs at 0 and 1 give 0.71).
GCM_SD_BINS = [
    (-_BIG, 0.025, "#ffffcc", "SD < 0.025 · GCMs agree"),
    (0.025, 0.05, "#ffeda0", "0.025–0.05"),
    (0.05, 0.1, "#fed976", "0.05–0.1"),
    (0.1, 0.15, "#feb24c", "0.1–0.15"),
    (0.15, 0.2, "#fd8d3c", "0.15–0.2"),
    (0.2, 0.3, "#f03b20", "0.2–0.3"),
    (0.3, _BIG, "#bd0026", "SD > 0.3 · GCMs disagree strongly"),
]
VARPART_BINS = [
    (-_BIG, 0.2, "#f2f0f7", "< 20%"),
    (0.2, 0.4, "#cbc9e2", "20–40%"),
    (0.4, 0.6, "#9e9ac8", "40–60%"),
    (0.6, 0.8, "#756bb1", "60–80%"),
    (0.8, _BIG, "#54278f", "> 80%"),
]
VARPART_LABELS = {
    "gcm": "GCM (climate model)",
    "ssp": "SSP (emission scenario)",
    "residual": "GCM × SSP interaction (residual)",
    "model": "model parameters",
}


def _gcm_sd_layer(
    settings: Settings, artifacts: ArtifactStore, name: str, label: str, ens: dict[str, Any]
) -> RasterLayer:
    return _interval_layer(
        settings,
        artifacts,
        ens["sd"],
        f"gcm-sd:{name}",
        f"GCM spread (SD) — {label}",
        GCM_SD_BINS,
        f"Per-cell standard deviation of suitability across the {ens['n_gcms']} GCMs "
        f"({', '.join(ens['gcms'])}; unweighted, model democracy). High spread = the "
        "projection depends on the climate model. Read with the ensemble's extrapolation mask.",
    )


def _variance_partition_out(
    settings: Settings, artifacts: ArtifactStore, period: str, entry: dict[str, Any]
) -> VariancePartitionOut:
    layers = [
        _interval_layer(
            settings,
            artifacts,
            uri,
            f"varpart:{period}:{comp}",
            f"Variance share — {VARPART_LABELS.get(comp, comp)}, {period}",
            VARPART_BINS,
            f"Per cell, the share of the variance of projected suitability across the "
            f"GCM × SSP projections of {period} explained by "
            f"{VARPART_LABELS.get(comp, comp)}. Transparent where all projections agree. "
            "Read with the extrapolation mask (MESS < 0 under any projection).",
        )
        for comp, uri in (entry.get("rasters") or {}).items()
    ]
    extra = entry.get("extrapolation")
    return VariancePartitionOut(
        **{k: v for k, v in entry.items() if k not in ("rasters", "extrapolation", "period")},
        period=entry.get("period", period),
        layers=layers,
        extrapolation=(
            RasterLayer(
                id=f"extrapolation:varpart_{period}",
                label=f"Extrapolation (MESS < 0, any projection) — {period}",
                kind="categorical",
                tile_url=_cog_tiles(
                    settings,
                    artifacts,
                    extra,
                    f"colormap={_EXTRA_CMAP}&nodata=255&resampling=nearest",
                ),
                legend=[LegendEntry(value=1, color="#e2e8f0", label="MESS < 0 — extrapolation")],
                description="Cells extrapolated under at least one GCM × SSP projection of this "
                "period: variance shares there rest on extrapolated suitability.",
            )
            if extra
            else None
        ),
    )


# The same light haze as the other MESS < 0 overlays.
_EXTRA_CMAP = quote(json.dumps({"0": [0, 0, 0, 0], "1": [226, 232, 240, 165]}), safe="")


def _product_layers(
    settings: Settings, artifacts: ArtifactStore, mv: Any, threshold: float | None
) -> list[RasterLayer]:
    """Binary maps per threshold rule, limiting factor, ensemble agreement, change since the
    previous version and survey priority."""
    a, m = mv.artifacts, mv.metrics
    out: list[RasterLayer] = []
    rules = dict(m.get("thresholds") or {})
    if threshold is not None:
        rules["custom"] = {"label": "custom threshold", "value": threshold}
    for rule, t in rules.items():
        value = float(t["value"])
        cmap = quote(
            json.dumps(
                [[[-_BIG, value], [0, 0, 0, 0]], [[value, _BIG], _rgba(BINARY_COLORS[1], 210)]]
            ),
            safe="",
        )
        out.append(
            RasterLayer(
                id=f"binary:{rule}",
                label=f"Binary — {t['label']}",
                kind="categorical",
                tile_url=_cog_tiles(
                    settings,
                    artifacts,
                    a["suitability"],
                    f"colormap={cmap}&nodata=-9999&resampling=nearest",
                ),
                legend=[
                    LegendEntry(value=1, color=BINARY_COLORS[1], label=f"suitable (≥ {value:.3g})")
                ],
                description=f"Suitable / unsuitable at the {t['label']} threshold ({value:.4g})."
                + (
                    f" Training sensitivity {t['sensitivity']:.0%}."
                    if t.get("sensitivity") is not None
                    else ""
                )
                + " A binary map hides the gradient and the extrapolation layers still apply.",
            )
        )
    if "limiting" in a:
        preds = list(m.get("predictors") or [])
        classes = {
            i: (
                LIMITING_COLORS[i % len(LIMITING_COLORS)],
                f"{p} · {PREDICTOR_DESCRIPTIONS.get(p, p)}",
            )
            for i, p in enumerate(preds)
        }
        classes[254] = (LIMITING_NONE_COLOR, "none (no single predictor raises suitability)")
        out.append(
            _categorical(
                settings,
                artifacts,
                a["limiting"],
                "limiting",
                "Limiting factor",
                classes,
                "The predictor whose change to its mean over the training presences would "
                "raise suitability most at each cell (Elith et al. 2010): which climate "
                "variable limits the species there.",
            )
        )
    if "agreement" in a:
        out.append(
            RasterLayer(
                id="agreement",
                label="Ensemble agreement",
                kind="continuous",
                tile_url=_cog_tiles(
                    settings,
                    artifacts,
                    a["agreement"],
                    "rescale=0.5,1&colormap_name=rdylbu&nodata=-9999&resampling=nearest",
                ),
                legend=[
                    LegendEntry(value=0.5, color="#d73027", label="≤ 50% · members disagree"),
                    LegendEntry(value=0.75, color="#ffffbf", label="75%"),
                    LegendEntry(value=1.0, color="#4575b4", label="100% · unanimous"),
                ],
                description="Weighted share of ensemble members whose own suitable / "
                "unsuitable call agrees with the ensemble. Low agreement = algorithm-dependent "
                "prediction: treat as uncertain, like extrapolation.",
            )
        )
    if "change_previous" in a:
        ch = m.get("change_previous") or {}
        out.append(
            _categorical(
                settings,
                artifacts,
                a["change_previous"],
                "change_previous",
                f"Change since v{ch.get('from_version', '?')}",
                {k: (CHANGE_COLORS[k], CHANGE_LABELS[k]) for k in (1, 2, 3)},
                f"What retraining changed: cells that became suitable (gain) or unsuitable "
                f"(loss) since v{ch.get('from_version', '?')}, each version at its own threshold.",
            )
        )
    if "priority" in a:
        out.append(
            RasterLayer(
                id="priority",
                label="Survey priority",
                kind="continuous",
                tile_url=_cog_tiles(
                    settings,
                    artifacts,
                    a["priority"],
                    "rescale=0,0.6&colormap_name=inferno&nodata=-9999&resampling=nearest",
                ),
                legend=[
                    LegendEntry(value=0.0, color="#000004", label="low"),
                    LegendEntry(value=0.3, color="#bc3754", label="medium"),
                    LegendEntry(value=0.6, color="#fcffa4", label="high"),
                ],
                description=(m.get("survey_priority") or {}).get(
                    "formula", "Suitable, little-surveyed, uncertain cells score highest."
                )
                + ". Where to look next: high suitability where target-group observers have "
                "rarely recorded.",
            )
        )
    return out


@router.get("", response_model=LayerSet, operation_id="getLayers")
def get_layers(
    taxon_key: int,
    repo: RepoDep,
    model_version: int | None = None,
    threshold: float | None = None,
    settings: Settings = Depends(settings_dep),
    artifacts: ArtifactStore = Depends(artifacts_dep),
) -> LayerSet:
    sp = repo.get_species(taxon_key)
    if sp is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Species {taxon_key} not in registry")
    tileserv = settings.tileserv_public_url
    layers = LayerSet(
        taxon_key=taxon_key,
        model_version=None,
        occurrences=VectorLayer(
            id="occurrences",
            label="Occurrences",
            source_layer="occurrences",
            tile_url=f"{tileserv}/public.occurrence_tiles/{{z}}/{{x}}/{{y}}.pbf"
            f"?taxon_key={taxon_key}",
        ),
        native_range=VectorLayer(
            id="native_range",
            label="Native range",
            source_layer="native_range",
            tile_url=f"{tileserv}/public.native_range_tiles/{{z}}/{{x}}/{{y}}.pbf"
            f"?taxon_key={taxon_key}",
        ),
        reference=(
            VectorLayer(
                id="reference",
                label="Independent records",
                source_layer="reference",
                tile_url=f"{tileserv}/public.reference_tiles/{{z}}/{{x}}/{{y}}.pbf"
                f"?taxon_key={taxon_key}",
            )
            if repo.list_reference_datasets(taxon_key)
            else None
        ),
    )
    version = model_version or sp.model_version
    if not version:
        return layers
    mv = repo.get_model_version(taxon_key, version)
    if mv is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Model version not found")

    a = mv.artifacts
    layers.model_version = version
    layers.suitability = _suitability_layer(
        settings,
        artifacts,
        a["suitability"],
        "suitability",
        "Climatic suitability (A)",
        "MaxEnt cloglog climatic suitability (current climate), 0–1 — the A of BAM: where the "
        "climate fits, not where the species will arrive or establish. Interpret together "
        "with the MESS layer.",
    )
    layers.mess = RasterLayer(
        id="mess",
        label="MESS extrapolation",
        kind="continuous",
        tile_url=_cog_tiles(
            settings, artifacts, a["mess"], "rescale=-50,50&colormap_name=rdbu&nodata=-9999"
        ),
        legend=[LegendEntry(value=v, color=c, label=f"{v:+.0f}") for v, c in MESS_RAMP],
        description="Multivariate Environmental Similarity Surface. Negative values = climate "
        "outside the training range; suitability there is an extrapolation.",
    )
    cmap = quote(json.dumps({str(k): list(v) for k, v in ZONE_RGBA.items()}), safe="")
    layers.zones = RasterLayer(
        id="zones",
        label="Range zones",
        kind="categorical",
        tile_url=_cog_tiles(
            settings, artifacts, a["zones"], f"colormap={cmap}&nodata=255&resampling=nearest"
        ),
        legend=[
            LegendEntry(
                value=k, color="#{:02x}{:02x}{:02x}".format(*ZONE_RGBA[k][:3]), label=ZONE_LABELS[k]
            )
            for k in (1, 2, 3)
        ],
        description="Suitable cells classified by position relative to the confirmed native "
        "range and known occurrences (threshold: "
        f"{mv.metrics.get('threshold_rule', '10th percentile training presence')}).",
    )
    # Light "uncertainty haze" that stays visible over the suitability ramp on either basemap.
    extra_cmap = quote(json.dumps({"0": [0, 0, 0, 0], "1": [226, 232, 240, 165]}), safe="")
    layers.extrapolation = RasterLayer(
        id="extrapolation",
        label="Extrapolation (MESS < 0)",
        kind="categorical",
        tile_url=_cog_tiles(
            settings,
            artifacts,
            a["extrapolation"],
            f"colormap={extra_cmap}&nodata=255&resampling=nearest",
        ),
        legend=[LegendEntry(value=1, color="#e2e8f0", label="MESS < 0 — extrapolation")],
        description="Cells where at least one predictor lies outside the training range. "
        "Suitability shown underneath is an extrapolation: treat as low confidence.",
    )

    if "effort" in a:
        effort = mv.metrics.get("sampling_effort") or {}
        group = effort.get("target_group") or {}
        layers.effort = RasterLayer(
            id="effort",
            label="Sampling effort",
            kind="continuous",
            tile_url=_cog_tiles(
                settings,
                artifacts,
                a["effort"],
                f"rescale=0,{EFFORT_LOG_MAX:g}&colormap_name=magma&nodata=-9999"
                "&resampling=nearest",
            ),
            legend=[
                LegendEntry(
                    value=v,
                    color=c,
                    label=("≥ " if v == EFFORT_LOG_MAX else "") + f"{10 ** v:,.0f} records",
                )
                for v, c in EFFORT_RAMP
            ],
            description=(
                f"GBIF records of the target group ({group.get('rank', 'order')} "
                f"{group.get('name', '')}) per map pixel, log scale — the observer effort the "
                "background was drawn from. Transparent: no records at all, so missing "
                "presences there say nothing about suitability."
            ),
        )

    layers.accessibility, layers.establishment = _bam_layers(settings, artifacts, mv)

    ext = mv.metrics.get("projection", {}).get("extrapolation") or {}
    layers.diagnostics = _diagnostic_layers(settings, artifacts, a, ext)
    if "consensus" in a:
        layers.consensus_overlay = _consensus_overlay(
            settings, artifacts, a["consensus"], "consensus-overlay", "Extrapolation consensus"
        )

    def consensus_overlay(entry: Any, lid: str, label: str) -> RasterLayer | None:
        uri = entry.get("consensus") if isinstance(entry, dict) else None
        return _consensus_overlay(settings, artifacts, uri, lid, label) if uri else None

    def extrapolation_layer(uri: str, lid: str, label: str) -> RasterLayer:
        return RasterLayer(
            id=lid,
            label=label,
            kind="categorical",
            tile_url=_cog_tiles(
                settings, artifacts, uri, f"colormap={extra_cmap}&nodata=255&resampling=nearest"
            ),
            legend=[LegendEntry(value=1, color="#e2e8f0", label="MESS < 0 — extrapolation")],
            description="Cells where at least one predictor lies outside the training range "
            "under this climate. Suitability underneath is an extrapolation.",
        )

    scenario_layers: list[ScenarioLayer] = []
    for name, entry in a.get("scenarios", {}).items():
        # Legacy entries were a bare suitability path without a paired extrapolation mask.
        suit_uri = entry["suitability"] if isinstance(entry, dict) else entry
        extra_uri = entry.get("extrapolation") if isinstance(entry, dict) else None
        ens = entry.get("gcm_ensemble") if isinstance(entry, dict) else None
        label = (
            f"GCM ensemble {ens['ssp']} {ens['period']} ({ens['n_gcms']} GCMs)"
            if ens
            else name.replace("_", " ")
        )
        scenario_layers.append(
            ScenarioLayer(
                id=f"scenario:{name}",
                name=name,
                label=label,
                suitability=_suitability_layer(
                    settings,
                    artifacts,
                    suit_uri,
                    f"scenario:{name}",
                    f"Suitability — {label}",
                    (
                        f"Mean suitability of the same model projected onto {ens['n_gcms']} "
                        "CMIP6 GCMs (no retraining). See the GCM agreement map; the "
                        "extrapolation mask flags cells extrapolated under any GCM."
                        if ens
                        else "Same model projected onto a CMIP6 future climate (no "
                        "retraining). Extrapolation risk is typically higher than for "
                        "current climate."
                    ),
                ),
                extrapolation=(
                    extrapolation_layer(
                        extra_uri, f"extrapolation:{name}", f"Extrapolation (MESS < 0) — {label}"
                    )
                    if extra_uri
                    else None
                ),
                extrapolated_land_fraction=(
                    entry.get("extrapolated_land_fraction") if isinstance(entry, dict) else None
                ),
                consensus=consensus_overlay(
                    entry, f"consensus:{name}", f"Extrapolation consensus — {label}"
                ),
                diagnostics_land_fraction=(
                    entry.get("diagnostics_land_fraction") if isinstance(entry, dict) else None
                ),
                change=(
                    _categorical(
                        settings,
                        artifacts,
                        entry["change"],
                        f"change:{name}",
                        f"Change — current → {label}",
                        {k: (CHANGE_COLORS[k], CHANGE_LABELS[k]) for k in (1, 2, 3)},
                        "Cells gained or lost as suitable between current climate and this "
                        "scenario (same model and threshold). Check this scenario's own "
                        "extrapolation mask: change in extrapolated cells is unreliable.",
                    )
                    if isinstance(entry, dict) and entry.get("change")
                    else None
                ),
                change_summary=(entry.get("change_summary") if isinstance(entry, dict) else None),
                gcm_ensemble=(
                    {
                        **ens,
                        "agreement": _gcm_agreement_layer(settings, artifacts, name, label, ens),
                        "sd": (
                            _gcm_sd_layer(settings, artifacts, name, label, ens)
                            if ens.get("sd")
                            else None
                        ),
                    }
                    if ens
                    else None
                ),
                range_change=(entry.get("range_change") if isinstance(entry, dict) else None),
                resolution=entry.get("resolution") if isinstance(entry, dict) else None,
            )
        )
    layers.scenarios = scenario_layers
    layers.variance_partition = [
        _variance_partition_out(settings, artifacts, period, entry)
        for period, entry in sorted((a.get("variance_partition") or {}).items())
        if isinstance(entry, dict)
    ]
    layers.products = _product_layers(settings, artifacts, mv, threshold)
    hires = a.get("hires")
    if hires:
        res_label = hires["resolution"].replace("s", "″").replace("m", "′")
        layers.hires = HiresLayer(
            resolution=hires["resolution"],
            bbox=hires["bbox"],
            suitability=_suitability_layer(
                settings,
                artifacts,
                hires["suitability"],
                "hires",
                f"Suitability — {res_label} detail",
                "Same model projected at high resolution inside the selected region (no "
                "retraining). Interpret together with this region's extrapolation mask.",
            ),
            extrapolation=extrapolation_layer(
                hires["extrapolation"], "extrapolation:hires", f"Extrapolation — {res_label}"
            ),
            extrapolated_land_fraction=hires.get("extrapolated_land_fraction"),
            consensus=consensus_overlay(
                hires, "consensus:hires", f"Extrapolation consensus — {res_label}"
            ),
            diagnostics_land_fraction=hires.get("diagnostics_land_fraction"),
            created_ts=hires["created_ts"],
        )
    bioclim_version = mv.metrics.get("reproducibility", {}).get("bioclim_version_used")
    meta_path = settings.bioclim_root / str(bioclim_version) / METADATA_FILENAME
    if bioclim_version and meta_path.exists():
        meta = BioclimMetadata.load(meta_path)
        # A regional high-resolution model (e.g. 30″ CHELSA) also offers the futures
        # registered on its regional grid.
        region = mv.metrics.get("reproducibility", {}).get("study_region") or {}
        region_res = region.get("resolution")
        hires_names = list(meta.hires_scenarios(region_res)) if region_res else []
        layers.scenarios_available = list(dict.fromkeys([*meta.scenarios, *hires_names]))
        # Futures this model cannot be projected onto (present-only predictors, e.g. CHELSA
        # relative humidity or wind), with the reason.
        predictors = list(mv.metrics.get("predictors") or [])
        unavailable = dict(mv.artifacts.get("scenarios_unavailable") or {})
        for name in layers.scenarios_available:
            missing = meta.unavailable_in_scenario(
                name, predictors, hires=region_res if name in hires_names else None
            )
            if missing and name not in unavailable:
                unavailable[name] = (
                    f"uses {', '.join(missing)}, which the climate source does not provide "
                    "for this future (present-climate only)"
                )
        layers.scenarios_unavailable = unavailable
        layers.hires_available = meta.finest_hires()
        if layers.hires_available:
            layers.hires_max_cells = settings.hires_max_cells
    layers.caveats = LayerCaveats(
        model_type=mv.model_type,
        confidence_label=mv.metrics["confidence_label"],
        transferability_caveat=mv.metrics["transferability_caveat"],
    )
    return layers


# ---------------------------------------------------------------------------
# BAM accessibility (M) and establishment likelihood (modeling/accessibility.py)
# ---------------------------------------------------------------------------
ACCESSIBILITY_RAMP = [
    (0.0, "#f7fcf5"),
    (0.25, "#c7e9c0"),
    (0.5, "#74c476"),
    (0.75, "#238b45"),
    (1.0, "#00441b"),
]
ESTABLISHMENT_RAMP = [
    (0.0, "#000004"),
    (0.25, "#57106e"),
    (0.5, "#bc3754"),
    (0.75, "#f98e09"),
    (1.0, "#fcffa4"),
]


def _bam_layers(
    settings: Settings, artifacts: ArtifactStore, mv: Any
) -> tuple[RasterLayer | None, RasterLayer | None]:
    """Accessibility (M) and establishment likelihood (A × M) map layers, when produced."""
    a = mv.artifacts
    info = mv.metrics.get("accessibility") or {}
    disp = info.get("dispersal") or {}
    human = info.get("human_mediated") or {}
    kernel = disp.get("kernel_km")
    human_txt = (
        "plus human-mediated transport ("
        + ", ".join(x["name"].replace("_", " ") for x in human.get("layers", []))
        + f", weight {human.get('weight')})"
        if human.get("used")
        else "dispersal only (no human-mediated layer)"
    )
    acc = (
        RasterLayer(
            id="accessibility",
            label="Accessibility (M)",
            kind="continuous",
            tile_url=_cog_tiles(
                settings,
                artifacts,
                a["accessibility"],
                "rescale=0,1&colormap_name=greens&nodata=-9999&resampling=nearest",
            ),
            legend=[LegendEntry(value=v, color=c, label=f"{v:.2f}") for v, c in ACCESSIBILITY_RAMP],
            description=(
                "The M of BAM: how reachable each cell is from established populations, 0–1 — "
                f"negative-exponential dispersal kernel (mean {kernel:g} km) from the nearest "
                f"native or introduced record, {human_txt}. Not climate-dependent."
                if kernel is not None
                else "The M of BAM: how reachable each cell is from established populations."
            ),
        )
        if "accessibility" in a
        else None
    )
    est = (
        RasterLayer(
            id="establishment",
            label="Establishment likelihood",
            kind="continuous",
            tile_url=_cog_tiles(
                settings,
                artifacts,
                a["establishment"],
                "rescale=0,1&colormap_name=inferno&nodata=-9999&resampling=nearest",
            ),
            legend=[LegendEntry(value=v, color=c, label=f"{v:.2f}") for v, c in ESTABLISHMENT_RAMP],
            description="Climatic suitability (A) × accessibility (M), 0–1: suitable and "
            "reachable. Not invasion risk (biotic resistance, propagule pressure and impact "
            "are not modelled) and not used by the severity index. The extrapolation (MESS) "
            "caveats of suitability apply unchanged.",
        )
        if "establishment" in a
        else None
    )
    return acc, est

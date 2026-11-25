# ADR 0004 — Accessibility (BAM "M") and the severity index

- **Status:** Proposed — the accessibility and establishment layers are implemented as
  **separate products**; they do **not** enter the severity index. This ADR proposes how they
  could, for review.
- **Date:** 2026-11-25
- **Touches:** CLAUDE.md constraint 7 ("the severity index is a documented weighted composite
  (suitability, climate analogy, spread rate, ecological impact prior) — weights configurable,
  explained in the bulletin"). Any change to the composite is a documented, reviewed decision.

## Context

The suitability map is the A (abiotic) of the BAM framework (Soberón & Peterson 2005). It says
where the climate fits, not where the species can arrive. Users read the candidate invasion
zone as a forecast, although most of it may be thousands of kilometres from any population.

`modeling/accessibility.py` now produces, per model version and on its projection grid:

- `accessibility.tif` — M in [0, 1]: a negative-exponential dispersal kernel
  d = exp(−D / s) from the nearest established (native or introduced, quality-filtered) record,
  s = `SDM_ACCESS_KERNEL_KM` (default 100 km), optionally combined with human-mediated layers
  registered via `bioclim_store add-bias-layer` as M = 1 − (1 − d)(1 − w·h)
  (`SDM_ACCESS_HUMAN_WEIGHT`, default 0.5);
- `establishment.tif` — E = suitability × M.

Both are logged in the version lineage (`metrics.accessibility`,
`reproducibility.accessibility`, MLflow params `access_*`), served by the layers API and shown
as separate map layers and a separate bulletin panel. The severity score is unchanged.

## Options for a future change

| Option | Formula | Pros | Cons |
|---|---|---|---|
| 0. Status quo (implemented) | unchanged | No silent change; M stays inspectable | Severity ignores reachability |
| 1. Fifth component | add S_accessibility = area-weighted mean M over the candidate zone, own weight (default 0 → opt-in) | Transparent, configurable like the others, fits constraint 7 | M partly overlaps S_spread_rate (both reward nearby spread) |
| 2. Accessibility-weighted suitability | S_suitability computed on E instead of suitability | One fewer knob | Changes the meaning of an existing component; harder to explain |
| 3. Confidence/outlook only | report M summaries next to the score, not in it | Zero score change | Does not answer "how likely soon?" |

**Proposed:** option 1 with a default weight of 0 (existing scores unchanged unless a user
opts in through the severity-weight form), documented in the methods footnote, plus the
candidate-zone M summaries (already computed: `candidate_mean_accessibility`,
`candidate_accessible_fraction`, `candidate_mean_establishment`) shown beside the gauge.

## Consequences if accepted

- `SeverityInputs` gains the candidate-zone accessibility summary; `DEFAULT_WEIGHTS` gains
  `accessibility: 0.0`; the frontend weight form and bulletin footnote list it.
- Rescoring old versions needs their accessibility layer (absent before this change → the
  component would be reported as unavailable, weight renormalised over the others).

## Review questions

1. Is a single kernel scale acceptable, or should s come from a per-taxon-group table
   (e.g. wind-dispersed plants vs. flightless invertebrates)?
2. Is the 2–98 % land-percentile rescaling of travel time / population layers adequate, and is
   w = 0.5 a reasonable cap for human-mediated introduction?
3. Should accessibility use only *recent* records (e.g. last 20 years), so historical
   herbarium records do not count as current propagule sources?
4. Option 1 vs. 2: is double counting with S_spread_rate a concern?

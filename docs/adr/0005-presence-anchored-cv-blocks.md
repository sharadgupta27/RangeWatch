# ADR 0005 — Presence-anchored, balanced spatial CV blocks

- **Status:** Proposed — implemented behind `SDM_CV_BLOCKS`, which stays at `geographic` (the
  previous behaviour) until this ADR is reviewed.
- **Date:** 2026-12-31
- **Touches:** CLAUDE.md constraint 4 ("Use spatial block cross-validation, not random CV").
  Both settings are spatial. Changing the default changes the fold assignment, the selected
  settings and the reported metrics of future model versions, so it is a reviewed decision.

## Context

MaxEnt tuning used `elapid.GeographicKFold` on presences and background together. When a
species occupies a small part of the background region, all its presences fall into one
cluster. Every fold then lacks either test or training presences, and training stopped with
"Spatial cross-validation produced no usable folds", however many presences there were.

The same split causes two quieter problems:

- **Unequal folds.** The background determines the clusters, so a fold may test on one or two
  presences and still count as much as the others in the mean CBI that selects the settings.
- **Two fold definitions in one model version.** The ensemble, integrated and ppm models are
  tested on k-means blocks of the presences (`spatial_block_ids`), but their MOP / Shape / AOA
  thresholds, and the tuning of the ensemble's MaxEnt member, use the `GeographicKFold` split.

## What is implemented

| `SDM_CV_BLOCKS` | Behaviour |
|---|---|
| `geographic` (default) | Unchanged folds, settings and metrics for every algorithm. |
| `presence_balanced` (proposed) | One set of blocks, drawn from the presences, for every algorithm and use. |

**Balanced blocks** (`algorithms.BalancedPresenceBlocks`). The presences are split recursively
at a quantile of their principal axis until there are k contiguous blocks with equal presence
counts (± 1). Coordinates are on the unit sphere, so the dateline is no edge. The cuts are
planes, so they also divide the surroundings: each background point, pseudo-absence or survey
site joins the block on its side of every cut. Records at one location always share a block,
which can make blocks unequal. No random numbers are used, so the folds are the same for any
seed; the seed still drives thinning, background sampling and the model fits.

**When no usable folds exist.** A block is usable with ≥ 1 test presence, ≥ 1 background point
(and ≥ 1 pseudo-absence, if the model has them), and ≥ 5 presences outside it for training.

1. With `presence_balanced`, all blocks must be usable. If they are not, fewer blocks are tried,
   from `n_folds` down to 2. The number used is logged ("k=2; 4 requested").
2. If two blocks are not possible, or `geographic` yields no usable fold, training stops with
   `NoUsableFoldsError`. It states the counts and what to do.
3. No model version is published. The previous version stays in service, the species is marked
   `FAILED` and keeps `retrain_needed`.

There is **no fallback to random folds**, and no publishing without spatial CV metrics. The
`geographic` setting does not switch to balanced blocks by itself: that would mix two CV
methods across species without a decision.

**Callers checked**

| Caller | `geographic` | `presence_balanced` |
|---|---|---|
| MaxEnt tuning (`train_maxent`), also in the ensemble, predictor-set comparison and backtest | `spatial_fold_ids` | balanced |
| MOP / Shape / AOA thresholds (`_finalize`, all algorithms): the only other user of `spatial_fold_ids` | `spatial_fold_ids` | balanced, same as the CV |
| Ensemble, integrated and ppm CV | `spatial_block_ids` (k-means) | balanced |
| Climate cross-check | the checked version's own setting | the checked version's own setting |

The second row means the inconsistency described above remains under `geographic`. Fixing it
there would change existing behaviour, so it is resolved only by the new setting.

## Evidence

NCEAS presence-only benchmark (Elith et al. 2020): 226 species, tuned MaxEnt, four folds,
default tuning grid. The independent presence–absence surveys were used only for scoring. No
thinning was applied and the platform's 15-presence minimum was lowered to 2.

| | Target-group background | Random background |
|---|---|---|
| Species without usable folds, `geographic` | 12 (5 with ≥ 15 presences) | 18 (12 with ≥ 15 presences) |
| Species without usable folds, `presence_balanced` | 6 (all with ≤ 6 presences) | 6 (all with ≤ 6 presences) |
| Species trained with both settings | 212 | 205 |
| … with fewer than 4 usable folds, `geographic` → balanced | 69 → 0 | 71 → 0 |
| … share of presences in the smallest block (median) | 0.04 → 0.25 | 0.03 → 0.25 |
| … whose selected settings change | 183 (86 %) | 163 (80 %) |
| … whose feature classes change | 150 (71 %) | 135 (66 %) |
| … mean AUC on the surveys | 0.747 → 0.748 (p = 0.85) | 0.697 → 0.698 (p = 0.96) |
| … mean CV AUC | 0.670 → 0.667 | 0.737 → 0.736 |
| … mean CV CBI | 0.522 → 0.533 | 0.602 → 0.600 |
| … mean SD of CBI between folds | 0.197 → 0.211 | 0.171 → 0.204 |

(p: paired Wilcoxon test.) The species with 740 presences (can02, random background) now trains
on four blocks.

What this supports:

- The change **fixes the failure**; it does **not** make the models better on average.
- Selected settings change for most species, with no average gain or loss. CV scores do not
  separate the candidate settings well under either method.
- Folds are equal, but CBI does not vary less between them.

## Effect on existing versions

- **Nothing is recomputed.** Stored models, maps, thresholds, metrics and bulletins keep their
  values, and `cv_method` states how each version was evaluated.
- With the default setting, new versions are identical to before (folds, tuning, metrics and
  predictions compared for all four algorithms on synthetic data). Two additions are logged:
  `cv_blocks` in `training_config` and in the MLflow parameters. Versions without it are
  `geographic`.
- If the default changes, the next retrain of each species uses the new blocks. **CV metrics are
  then not comparable with the previous version.** For a single species the change can be large:
  in the benchmark (target-group background) one species in ten moved by more than 0.11 in CV
  AUC and 0.26 in CV CBI. Settings will often change too, so part of the change map between
  the two versions comes from the method, not from new records.
- MOP / Shape / AOA thresholds, and therefore the extrapolation consensus and the displayed
  confidence, can also change. The size of this effect was not measured.
- The climate cross-check refits with the version's own CV blocks, so its metrics stay
  comparable for old versions.

## Limitations

- **Optimistic scores for clustered species.** Neighbouring blocks touch, and most background
  lies far from the presences and is easy to reject. The five rescued CAN species (random
  background) had CV AUC 0.59–0.96 but survey AUC 0.53–0.89; can02 had 0.96 against 0.71.
- **Weaker test of transfer.** Equal counts mean that a small introduced population of a Model B
  species may share a block with native records instead of being held out alone. The
  transferability caveat applies unchanged.
- A cut can pass through a continuous population, and a few new records can move the cuts.

## Alternatives

| Option | Why not proposed |
|---|---|
| k-means blocks of the presences (`spatial_block_ids`) for tuning | Also avoids the single-cluster failure, but does not control block size, so tiny test folds can remain (not benchmarked) |
| Balanced blocks only when `geographic` fails | Smallest change, but CV metrics would mean different things for different species |
| Publish without CV, or use random folds | Violates constraint 4 |

## Proposal and review questions

Make `presence_balanced` the default for all algorithms.

1. Is the change of default accepted, given that CV metrics are not comparable across it?
2. Should all species be retrained once at the switch, or each at its next regular retrain?
3. Should introduced ranges of Model B species be held out as a block of their own?
4. Should blocks be separated by a buffer, to reduce the optimism for clustered species?

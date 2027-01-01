# RangeWatch reference

Details behind the [README](../README.md): a tour of the app, results, how the pipeline works,
every option, data layers, deployment and known limitations. Decisions are recorded in
[adr/](adr/).

## Contents

- [Screenshots](#screenshots)
- [Results](#results)
- [How the lifecycle works](#how-the-lifecycle-works)
  - [Background (pseudo-absence) sampling](#background-pseudo-absence-sampling)
  - [Data quality](#data-quality)
  - [Independent data and training uploads](#independent-data-and-training-uploads)
  - [Sampling-bias options](#sampling-bias-options)
  - [Algorithms, thresholds and model products](#algorithms-thresholds-and-model-products)
  - [Extrapolation diagnostics](#extrapolation-diagnostics)
  - [Accessibility and establishment (BAM)](#accessibility-and-establishment-bam)
  - [Climate-change assessment (U7)](#climate-change-assessment-u7)
  - [Model cards (U13)](#model-cards-u13)
  - [Species lists and batch runs (U9)](#species-lists-and-batch-runs-u9)
  - [More sampling-bias methods](#more-sampling-bias-methods)
  - [Regional models](#regional-models)
  - [Expert review](#expert-review)
  - [Early-detection alerts](#early-detection-alerts)
  - [Downloads and standards](#downloads-and-standards)
  - [Accounts, users and roles](#accounts-users-and-roles)
  - [Bias benchmark](#bias-benchmark)
  - [Sampling effort](#sampling-effort)
  - [Storage growth](#storage-growth)
- [Data layers, projections and validation](#data-layers-projections-and-validation)
  - [Frontend dev server](#frontend-dev-server)
  - [Global static layer (versioned, immutable)](#global-static-layer-versioned-immutable)
  - [Data versioning (DVC + per-model training snapshots)](#data-versioning-dvc--per-model-training-snapshots)
  - [Climate scenarios ("what-if")](#climate-scenarios-what-if)
  - [High-resolution regions (30″)](#high-resolution-regions-30)
  - [Soil predictors (SoilGrids 2.0)](#soil-predictors-soilgrids-20)
  - [Choosing the climate data and predictors per species](#choosing-the-climate-data-and-predictors-per-species)
  - [Climate-data cross-check (CHELSA)](#climate-data-cross-check-chelsa)
  - [Validation suite (workplan phase 11)](#validation-suite-workplan-phase-11)
  - [As-of backtest of update policies (RQ1)](#as-of-backtest-of-update-policies-rq1)
  - [Re-sync](#re-sync)
- [Gateway](#gateway)
- [Deployment on Kubernetes](#deployment-on-kubernetes)
- [Troubleshooting](#troubleshooting)
- [Where the scientific constraints live](#where-the-scientific-constraints-live)
- [Design decisions beyond the workplan](#design-decisions-beyond-the-workplan)
- [Known limitations / next steps](#known-limitations--next-steps)

## Screenshots

Captured from the local Docker stack (WorldClim v2.1 at 10′, `bioclim_v2`) on 3 Oct 2026.

**Species registry.** Every tracked species with its live pipeline status, severity, record count
and current model version. Rows update as jobs run.

![Species registry](images/01-registry.webp)

**Species page: observed vs. projected.** *Linepithema humile* (Argentine ant). Left: GBIF +
iNaturalist occurrences coloured by range label, aggregated at low zoom, with a year slider and the
confirmed native-range polygon. Right: MaxEnt suitability with the MESS extrapolation overlay on by
default. The transferability caveat and model type (A/B) are always shown with the map.

![Species page with dual maps](images/02-species-maps.webp)

**Model diagnostics.** Spatial-block-CV CBI/AUC/TSS, candidate invasion area, the share of that area
inside the training climate, the documented severity composite, permutation importance, the invasion
timeline and per-fold CV scores.

![Model diagnostics](images/03-diagnostics.webp)

**Projection layers.** The right-hand map switches between suitability, range zones and the raw MESS
surface, plus any future-climate scenarios. Top: range zones for *Lantana camara* (native range /
established elsewhere / candidate expansion). Bottom: the MESS surface for *Vespa velutina*. Red
cells lie outside the climate the model was trained on.

![Range zones for Lantana camara](images/04-lantana-zones.webp)
![MESS extrapolation surface for Vespa velutina](images/04-vespa-mess.webp)

**Native-range review.** A draft polygon is proposed heuristically, but nothing is trained until a
user edits and confirms it (select and delete polygons, vertex editing, move, multi-part areas).

![Native-range editor](images/05-native-range-editor.webp)

**Severity settings.** The severity index is a documented weighted composite. Weights and priors
are editable and re-score the current model immediately.

![Severity settings](images/06-severity-settings.webp)

**Model lineage.** Every version with its retrain trigger, CV metrics and full reproducibility
record (bioclim version + SHA-256, GBIF citation/DOI, package versions, seeds, MLflow run). The
table scrolls horizontally to show every field.

![Model lineage](images/07-model-lineage.webp)

**Validation suite.** Six reference invaders checked against documented invaded and control
regions, plus the independent native-only → invaded transferability test.

![Validation suite](images/08-validation.webp)

**PDF bulletin.** Server-rendered for every model version (Jinja2 → WeasyPrint): executive summary,
transferability caveat, maps with MESS hatching, severity breakdown and methods/reproducibility
pages. Shown here: the first two pages for *Lantana camara*.

<p>
  <img src="images/bulletin-lantana-p1.webp" alt="Lantana camara bulletin, page 1" width="49%">
  <img src="images/bulletin-lantana-p2.webp" alt="Lantana camara bulletin, page 2" width="49%">
</p>

## Results

Current model of each tracked species, from the same 10′ run (4 Oct 2026, the first with the
advanced extrapolation diagnostics). All models are **Model B** (native + invaded records),
since every species has documented introduced occurrences. Metrics are spatial-block-CV means
(k = 4). *Candidate zone* means climatically suitable land outside the native range that is not
yet known to be occupied. *MESS ≥ 0* is the share of that zone inside the training ranges;
*≥ 3 of 5* is the share flagged as extrapolation by at least three of the five diagnostics. The
consensus sets the confidence label but never changes the severity score.

| Species | Ver. | Records | CBI | AUC | TSS | Severity | Candidate zone | MESS ≥ 0 | ≥ 3 of 5 | Confidence |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| *Lantana camara* (common lantana) | v3 | 118,825 | 0.953 | 0.758 | 0.406 | **57** high | 42.2 M km² (30.3 %) | 48.4 % | 54.3 % | **low** |
| *Linepithema humile* (Argentine ant) | v7 | 22,054 | 0.870 | 0.795 | 0.499 | **49** moderate | 15.2 M km² (10.1 %) | 100.0 % | 0.3 % | high |
| *Carpobrotus edulis* (sea fig) | v4 | 42,440 | 0.949 | 0.771 | 0.454 | **48** moderate | 34.9 M km² (22.7 %) | 84.6 % | 14.1 % | **moderate** |
| *Ailanthus altissima* (tree-of-heaven) | v3 | 152,870 | 0.986 | 0.746 | 0.381 | **42** moderate | 6.0 M km² (4.0 %) | 99.9 % | 0.2 % | high |
| *Heterotheca subaxillaris* (camphorweed) | v3 | 23,607 | -0.022 | 0.640 | 0.435 | **41** moderate | 59.1 M km² (39.3 %) | 70.2 % | 9.8 % | high |
| *Vespa velutina* (yellow-legged hornet) | v3 | 156,048 | 0.460 | 0.718 | 0.402 | **40** moderate | 7.6 M km² (5.2 %) | 98.5 % | 0.6 % | high |
| *Pueraria montana* (kudzu) | v3 | 32,499 | 0.597 | 0.700 | 0.365 | **36** moderate | 5.2 M km² (3.5 %) | 99.6 % | 0.1 % | high |
| *Acacia saligna* (golden wreath wattle) | v3 | 29,608 | 0.969 | 0.854 | 0.606 | **34** moderate | 4.0 M km² (2.6 %) | 99.9 % | 0.0 % | high |

Percentages in *Candidate zone* are of non-native land. Higher versions were retrained by the
incremental pipeline (new records outside the suitability envelope, or a manual retrain). This
run was also the first with target-group background for every species except *Linepithema
humile*, which changed several candidate zones substantially (e.g. *Lantana camara* 22.6 → 42.2 M
km²). The zone maps below come from the earlier uniform-background run.

**Global range zones** (from the generated bulletins). Teal: suitable within the confirmed native
range (dashed). Orange: suitable and already occupied outside it. Red: candidate
invasion/expansion zone. Hatched: MESS < 0 (extrapolation).

| | |
|---|---|
| ![Lantana camara global zones](images/zones-lantana-camara.webp) *Lantana camara*: the widest candidate zone in the registry, across sub-Saharan Africa, South/Southeast Asia and eastern Australia. | ![Linepithema humile global zones](images/zones-linepithema-humile.webp) *Linepithema humile*: Mediterranean-climate belts on every continent, consistent with its known supercolonies. |
| ![Ailanthus altissima global zones](images/zones-ailanthus-altissima.webp) *Ailanthus altissima*: already occupies most of its suitable temperate range in Europe and the eastern USA (orange). | ![Acacia saligna global zones](images/zones-acacia-saligna.webp) *Acacia saligna*: a narrow Mediterranean-climate niche, with the Mediterranean basin, South Africa and Chile/California as candidate zones. |
| ![Vespa velutina global zones](images/zones-vespa-velutina.webp) *Vespa velutina*: the Greenland "candidate zone" lies under MESS hatching. It is an extrapolation artefact, not a forecast. | ![Heterotheca subaxillaris global zones](images/zones-heterotheca-subaxillaris.webp) *Heterotheca subaxillaris* (earlier run): most of the candidate zone (Siberia, Canada) was MESS-extrapolated. |

What the run shows:

- **Strong fits** (CBI > 0.9): *Acacia saligna, Ailanthus altissima, Lantana camara* and
  *Carpobrotus edulis*. Presences are concentrated where the model predicts high suitability.
- **Weak fits are visible, not hidden.** *Vespa velutina* (CBI 0.46) is still spreading fast in
  Europe and is far from climatic equilibrium. *Heterotheca subaxillaris* has a CBI of −0.02: the
  model does no better than random at ranking its presences, whatever the confidence label says.
- **Extrapolation drives confidence.** *Lantana camara*'s candidate zone is now 54 % robustly
  extrapolated (≥ 3 of 5 diagnostics), so it is labelled **low** confidence; *Carpobrotus edulis*
  (14 %) is **moderate**. Severity scores are unchanged by this, as CLAUDE.md constraint 2
  requires. *Heterotheca subaxillaris* shows where the methods disagree: 30 % of its candidate
  zone has MESS < 0, but the distance-based diagnostics (MOP, Shape, AOA) flag only 3–12 %,
  so just 9.8 % reaches the ≥ 3-of-5 consensus and the label is high.
- **Transferability matches the literature.** In the validation suite, native-only models scored
  on introduced records averaged AUC **0.690** (0.565–0.843 per species) against the published
  mean of ≈ 0.7. That is why every projection carries the transferability caveat. Five of six
  reference invaders pass the known-range check; see [Validation suite](#validation-suite-workplan-phase-11).

## How the lifecycle works

`backend/src/orchestration/pipeline.py` implements the CLAUDE.md contract verbatim:

1. **New species** → full ingest (download or sliced search + iNat, de-duplicated via the iNat
   id carried by GBIF's iNat dataset) → a **draft** native-range polygon → status
   `awaiting_native_range_review`. Nothing is trained until a user confirms the polygon.
2. **Known species** → incremental GBIF pull (`lastInterpreted` since the watermark) + iNat
   `updated_since`. No new records → cached results. Otherwise append (occurrences are
   append-only), advance the watermark, and **retrain if new/total > 5 % or any new record falls
   in a cell the current model rates unsuitable**; else flag `minor_update_pending`.
3. **Train & publish** → features → Model B (native + invaded) whenever introduced records exist,
   else Model A (lower confidence) → **target-group background** (below) → Wallace/ENMeval
   feature-class × regularisation grid selected
   by spatially block-cross-validated CBI → global suitability, MESS, extrapolation mask and zone
   COGs → severity → hashed training-data snapshot → MLflow run + `model_versions` row → bulletin.
   Runs are serialised per species (Postgres advisory lock): a second request for the same
   species waits, then sees the first run's result instead of training a duplicate version.

Celery beat runs the nightly refresh of all tracked species, a stale-job reaper and a weekly
storage-growth sweep. A retrain that fails keeps `retrain_needed` set, so the next run retries it
even though its triggering records are already stored. The frontend only follows job/registry
state: a Server-Sent Events stream (`GET /api/jobs/events`) pushes the job list whenever a
worker reports progress. If the stream drops, it falls back to polling. It never duplicates this
decision logic.

A run cannot survive a worker restart (including `docker compose up --build`). The reaper runs
when a worker starts and every 15 minutes, and marks a running job whose worker is gone as failed,
so it can be started again.

### Background (pseudo-absence) sampling

By default (`SDM_BACKGROUND_METHOD=target_group`),
background points come from raster cells where GBIF holds records of the species' **order**
(`SDM_TARGET_GROUP_RANK`), within the same 500 km buffer around presences. The background then
carries the same observer bias as the presences. Effort comes from GBIF's map API density tiles
(record counts per pixel, at a zoom no coarser than the bioclim cells), not by paging records.
Cells are de-duplicated, so each sampled cell counts once, following the unique-localities
approach of Phillips et al. 2009. The pipeline falls back to the uniform buffered background,
and records why, when the order is unknown, the effort data is unreachable, or fewer than 500
cells have records. The method, target group, effort query and any fallback reason are logged
per version, shown verbatim in the lineage table, and written into the bulletin's methods
section. `SDM_TARGET_GROUP_WEIGHTING=record_count` (or `sqrt_record_count`) instead draws cells
with probability proportional to the group's record count (a bias file), with replacement, so
the full effort gradient is kept; the default `unique_cells` is the behaviour described above.

### Data quality

Before training, every record with climate data goes through the tests in
`features/quality.py`, after CoordinateCleaner (Zizka et al. 2019) where there is a counterpart:

| Test | Effect by default |
| --- | --- |
| Equal coordinates, GBIF headquarters, country capital (within 1 km), country/province centroid (1 km), biodiversity institution (100 m, GBIF GRSciColl), GBIF geospatial issue, coordinates less precise than one grid cell (stated uncertainty, or precision implied by the decimals), duplicate specimen (same collector, number and date: one of each set is kept) | **excluded** from training |
| Near a capital (1–10 km), coordinates corrected by GBIF, fuzzy taxon match, date issue, before the climate baseline (1970), cultivation wording in locality / habitat / remarks ("cult.", "planted", "botanic garden"…), near a botanical garden (1 km, GRSciColl type), weak iNaturalist identification (any disagreement, or a computer-vision ID confirmed by at most one other person), environmental outlier (robust Mahalanobis), spatially isolated (> 1000 km) | flagged for review, kept |

Outliers and isolated records are never removed automatically, because for an invader they are
often the invasion front. CoordinateCleaner's 10 km capital buffer is report-only: on the Israel
Nature and Parks Authority survey data it caught 197 precise *Acacia saligna* records a median
7.5 km from Tel Aviv and Jerusalem. Each record also gets a tier (A: specimen with ≤ 1 km
stated uncertainty; B: other unflagged records; C: flags or no stated uncertainty). The
occurrence store is not modified. Flags are written to `quality_flags.parquet` per version
(SHA-256 in the lineage), summarised in the *Data quality* tab, the lineage table and the
bulletin, and shown per record in the occurrence table. `SDM_QUALITY_EXCLUDE` changes which tests
exclude. The capital/centroid/institution tests need the reference gazetteers
(`python -m src.features.quality_refs build`); without them they are reported as skipped, not
passed. GBIF issue flags and record details (locality, habitat, remarks, collector and number,
iNaturalist identification counts) are stored with each record (`occurrences.issues`,
`occurrences.details`); records ingested earlier get them on the next fetch that returns them
(e.g. *Re-sync all*). Until then the detail tests are reported as skipped.

### Independent data and training uploads

Uploaded and GBIF-absence records live in
`reference_datasets` / `reference_records`, apart from `occurrences`. Each dataset has a role:
*evaluation* (default; never trained on) or, for uploads, *training*:

- *GBIF explicit absences* (`occurrenceStatus = ABSENT`), which used to be discarded, are
  fetched with every check, with their own watermark. They never count towards the retrain
  delta.
- *Uploads* (*Independent data* tab or `POST /api/species/{key}/datasets`): CSV/TSV, GeoJSON,
  GeoPackage or zipped shapefile, with provenance, citation and licence. Columns are detected
  (projected columns such as `ITM - LONG` are rejected as coordinates), rows of other species
  are dropped, and spatial files are reprojected to WGS84.
- *Training uploads* (role `training`): presences join the training set of the next model
  version, after the same data-quality tests; records duplicating a GBIF/iNaturalist record
  are left out so a survey also published to GBIF is not counted twice. Absences are kept but
  not trained on (MaxEnt is presence-background); they still score the model. Adding or
  removing a training upload flags the species for retraining, like a native-range edit; the
  retrain threshold is unchanged. Every version lists the uploads it used (name, file SHA-256,
  counts) in the lineage table and the bulletin.

A job then checks each upload for independence: a record within 100 m and ±1 day of a
GBIF/iNaturalist record is a duplicate and is left out. It then scores **every model version**
on every dataset (`modeling/evaluation.independent_evaluation`): sensitivity at the model
threshold, split into analog and extrapolated cells; CBI against the version's own
background; and, with absences, specificity, AUC and TSS. Each new version is scored
automatically after training. The table shows whether retraining improved predictions on
records the models never saw; that is the test the continuous-updating design has to pass.

### Sampling-bias options

Off by default; logged per version, in the lineage table and the bulletin, and stored in
`training_data.parquet`:

- `SDM_PRESENCE_WEIGHTING` = `quality_tier`, `density` or `quality_tier_density`: presence
  observation weights passed to elapid (`sample_weight`, background weight 1), from the record's
  quality tier (A 1.0, B 0.75, C 0.5) and/or its isolation (mean distance to its 5 nearest
  presences, relative to the median). Rescaled to mean 1; CV test metrics stay unweighted.
- `SDM_BIAS_COVARIATE=target_group_effort`: the target group's GBIF effort (log1p records per
  map pixel) is a model covariate, held at its maximum (`SDM_BIAS_CONDITION=max`, or `p95`) for
  every prediction (Warton et al. 2013; Fithian et al. 2015). The background is then uniform in
  the buffer, because the bias is modelled rather than mirrored. Spatial CV scores the model
  with observed effort; the threshold, maps and projections use the conditioned model. MESS
  and the other extrapolation diagnostics use the climate predictors only. If the effort data
  is unavailable the model is trained without the covariate and the reason is logged.

### Algorithms, thresholds and model products

MaxEnt with the 10th-percentile threshold stays the default. Every choice is logged per version
and shown in the lineage table, the bulletin and the *Model insights* tab:

- `SDM_THRESHOLD_RULE`: every version stores all threshold rules (10th percentile, max TSS,
  sensitivity = specificity, minimum training presence, fixed) with training sensitivity and
  background specificity; the configured rule binarises the zones. Each rule is also a binary
  map layer and a COG download.
- `SDM_CV_BLOCKS` ([ADR 0005](adr/0005-presence-anchored-cv-blocks.md)): `geographic`
  (default) clusters presences and background together, which leaves no usable folds for
  species confined to a small part of the background region; `presence_balanced` cuts the
  presences into contiguous blocks of equal size, shared by every algorithm. If no two spatial
  blocks can be evaluated, training stops with an error; random folds are never used.
- Response curves (partial dependence, any algorithm) and a **limiting-factor** map (Elith et
  al. 2010: the predictor whose change to its presence mean would raise suitability most).
- `SDM_ALGORITHM=ensemble`: MaxEnt plus GLM, GAM (spline logistic), down-sampled random forest
  and boosted trees, all scored on the same spatial blocks against held-out pseudo-absences and
  combined by (CV AUC − 0.5) weights; an **ensemble-agreement** layer marks where members
  disagree. Pseudo-absences (`SDM_PSEUDO_ABSENCE_STRATEGY`): reused background, disk (≥
  `SDM_PA_MIN_DISTANCE_KM` from presences), environmental profiling (outside the presences'
  envelope, elapid `NicheEnvelopeModel`) or **completeness** (inferred absences: native-range
  effort pixels with ≥ `SDM_COMPLETENESS_MIN_RECORDS` target-group records and no presence
  nearby; falls back to disk, logged).
- `SDM_ALGORITHM=integrated` (experimental, [ADR 0002](adr/0002-integrated-sdm.md)):
  presence-only records as a point process and training uploads with absences as
  presence–absence data sharing one climate response; the target-group effort coefficient is
  estimated and dropped for prediction.
- Every version gets an **inferred-absence check** (specificity on well-surveyed native-range
  cells without the species), a **change map** against the previous version and per scenario
  (gain / loss / stable), and a **survey-priority** map (suitability × (1 − effort) × (0.5 +
  0.5 × uncertainty), with the top cells listed: where to look next).

### Extrapolation diagnostics

MESS only asks whether some predictor is outside its training
range. Every model also gets four more diagnostics. **Extrapolation** on the projection map
opens any of them, and the *Model insights* page's *Extrapolation diagnostics* card lists each one's rule,
threshold and how much land and candidate zone it flags:

| Diagnostic | What it detects | Flags a cell when |
| --- | --- | --- |
| MESS (Elith et al. 2010) | a predictor outside its training range | MESS < 0 |
| exDet (Mesgaran et al. 2014) | NT1: range overshoot; NT2: novel *combinations* of in-range values (broken correlations), which MESS misses | NT1 < 0 or NT2 > 1 |
| MOP (Owens et al. 2013; `mop` R package) | mean z-scored distance to the closest 1% of training conditions | distance > threshold |
| Shape (Velazco et al. 2024; `flexsdm`) | Mahalanobis distance to the nearest training point relative to the training spread | value > threshold |
| AOA (Meyer & Pebesma 2021; `CAST`) | distance in the importance-weighted predictor space the model uses | DI > threshold |

All five share the MESS reference set (training presences + background). exDet keeps its
published cut-offs. The MOP and Shape papers publish no fixed threshold, so they use the AOA rule:
score each training point against the other spatial CV folds and take the outlier-trimmed
maximum, min(Q75 + 1.5·IQR, max). The **consensus** layer (`consensus.tif`) counts how many of
the five flag each cell. The map overlay can show that graded haze instead of the MESS < 0 mask.
The consensus also sets the severity **confidence** label (never the score). Defaults:
low for Model A, or when more than 25% of the candidate zone is flagged by at least 3 of the 5
methods; moderate when more than 10% is, or when less than 60% is flagged by none; otherwise
high. All three thresholds can be changed in the Severity settings form. Models trained before
the diagnostics existed fall back to the MESS-extrapolated share with the same thresholds.

### Accessibility and establishment (BAM)

The suitability map is labelled **Climatic
suitability (A)**: the A of the BAM framework (Soberón & Peterson 2005), not where the species
will arrive. Every version also gets `accessibility.tif` (**M**, 0–1: a negative-exponential
dispersal kernel exp(−D / `SDM_ACCESS_KERNEL_KM`, default 100 km) from the nearest
quality-filtered native or introduced record, great-circle distances; optionally combined with
human-mediated layers registered via `bioclim_store add-bias-layer` as 1 − (1 − d)(1 − w·h),
`SDM_ACCESS_HUMAN_LAYERS`, `SDM_ACCESS_HUMAN_WEIGHT`) and `establishment.tif` (suitability ×
M). Both are separate map layers and a separate bulletin panel; parameters and components are
logged in the version lineage. Suitability ≠ establishment ≠ invasion risk, and the severity
index does **not** use them — how it could is proposed in
[ADR 0004](adr/0004-accessibility-and-severity.md).

### Climate-change assessment (U7)

Scenarios registered as `<gcm>_<ssp>_<period>`
(`bioclim_store add-scenario`) are grouped by SSP and period; every group with ≥ 2 GCMs gets a
**GCM ensemble**: mean suitability, a GCM-agreement map (how many GCMs call each cell
suitable), the present → ensemble change map, and an extrapolation mask flagging cells
extrapolated under *any* GCM. Ensembles appear as scenarios on the map and are rebuilt
whenever a member is re-projected.

The ensemble outputs also include the following (code: `modeling/climate_change.py`):

- **Between-GCM spread**: `sd_ensemble_<ssp>_<period>.tif`, the per-cell SD (ddof = 1) of the
  member suitabilities. It is a toggleable map product next to the agreement map.
- **Range-change metrics** per scenario against the present, at the version's threshold: %
  gain, % loss, net change, stable km² (latitude-weighted cell areas), centroid shift of the
  suitable area (area-weighted spherical centroid; WGS84 geodesic km and bearing) and
  elevational shift (mean elevation of suitable cells, future minus present). The elevational
  shift needs `add-elevation`, an auxiliary layer stored in `auxiliary_layers/`. It is
  DVC-tracked with the version and never offered as a predictor. Without it the shift is
  null, with the reason.
- **Variance partitioning** per period: a two-way ANOVA sum-of-squares split of the variance
  across the largest balanced GCM × SSP grid into GCM, SSP and residual (the GCM × SSP
  interaction). It writes `varpart_<period>_{gcm,ssp,residual}.tif` and a paired
  any-projection MESS mask, plus land-area-weighted global fractions. Model-parameter
  uncertainty is not partitioned, because scenarios are projected with the single fitted model.

These summaries are stored in the version's artifacts metadata. The layers API, the
*Climate scenarios* card and the bulletin's *Climate-change outlook* table show them, with
extrapolated shares and the transferability caveat. Older versions get them on the next
scenario projection.

### Model cards (U13)

**Results → Report & downloads** and `GET …/exports/model-card` (JSON or `?format=md`,
also in the zip bundle): the confidence label and the transferability caveat first, then
what the map shows, model quality, where it extrapolates, data and limitations in plain
language — templated from the stored metrics only.

### Species lists and batch runs (U9)

*Species lists* on the registry page (`/lists`): paste
scientific names (matched against the GBIF backbone; fuzzy and unmatched names are shown) or
GBIF keys, filter the registry by list (`GET /species?list_id=`), and run the whole list as
one batch job (`POST /lists/{id}/runs`). New species stop at the native-range review.

### More sampling-bias methods

All off by default, logged per version and shown verbatim in the lineage table:

- `SDM_THIN_METHOD=autocorrelation` (B3): thinning distance from the median variogram range
  of the predictors (blockCV recipe), clamped to `[SDM_THIN_KM, SDM_THIN_MAX_KM]`;
  `environmental` (B4): one record per cell of a grid on the first principal axes of the
  predictors; `SDM_THIN_REPS > 1`: maximal-retention thinning (spThin).
- `SDM_TARGET_GROUP_MATCH_SOURCE` / `_YEARS` (B1): target-group effort restricted to the
  presences' basis of record and 5–95 % year window. *Sensitivity studies → Sampling-bias studies →
  Compare* refits with order / class / phylum target groups (and the matched variant) and
  compares spatial-CV CBI / AUC and independent-data scores; nothing is published.
- `SDM_ALGORITHM=ppm` (B8, experimental): Poisson point process with `log(effort + 1)` as an
  offset (`SDM_PPM_BIAS=offset`), an estimated effort coefficient (`estimated`), or the bias
  coefficients **shared** by every tracked species of the target group (`shared`, B9; estimate
  with *Sampling-bias studies → Estimate* / `POST /species/{key}/shared-bias`). The offset
  assumption is tested by a likelihood ratio and reported.
- Static bias rasters (travel time to cities, distance to roads, population density):
  `python -m src.features.bioclim_store add-bias-layer --name travel_time --src <file.tif>`
  (presets set the direction, transform and citation; the file itself must be supplied),
  then `SDM_BIAS_STATIC_LAYERS=["travel_time"]`. Each layer is a covariate held at its
  most-sampled end for prediction.

### Regional models

*Setup → Climate & region → Study region* (`PUT /species/{key}/study-region`) trains and
projects inside a box, optionally on a registered high-resolution stack (e.g. 30″): records,
background, CV, maps and scenarios are restricted to it. Changing it flags a retrain.

### Expert review

In the occurrence table a curator can mark a record cultivated, exclude it
as suspicious, keep it despite a quality flag, or override its range label. Annotations are
append-only (`record_annotations`), applied at the next training run, snapshotted
(`annotations.parquet`, SHA-256) and summarised per version.

### Early-detection alerts

After each check, new records outside the suitability envelope or
more than `SDM_ALERT_KNOWN_RANGE_KM` from every known record raise an alert (*Monitoring*
tab, `GET /alerts/feed.xml` RSS, webhooks, e-mail via `SDM_SMTP_*`). Each record is classified
by the target group's earlier effort in its cell: likely **expansion** (observers were there
before) or likely **discovery** (first records there). The retrain decision is unchanged;
`SDM_RETRAIN_TRIGGER_MODE=effort_aware` (ignore discoveries) is a proposal pending review,
[ADR 0001](adr/0001-effort-aware-retrain-trigger.md).

### Downloads and standards

`GET /species/{key}/models/{v}/exports` lists COG rasters (every
layer, binary maps per threshold rule, scenarios), the records as GeoPackage, an ODMAP protocol
(JSON / Markdown), a STAC 1.0 item, a citation bundle with the GBIF DOI, and a zip of everything.

### Accounts, users and roles

Viewers read; analysts run pipelines, uploads, projections, settings and subscriptions; curators
also confirm native ranges and annotate records. `SDM_AUTH_MODE` decides who a user is:

- `password` (default): accounts of this service, described below.
- `header`: an identity-aware proxy (oauth2-proxy, Pomerium, …) supplies the user and groups;
  groups map to roles via `SDM_AUTH_ROLE_GROUPS`. The proxy must strip these headers from client
  requests.
- `none`: no login, everyone is a curator. Only for a single user on their own machine.

**Accounts.** Anyone who can reach the dashboard can register (`SDM_AUTH_REGISTRATION_ENABLED=false`
closes this) and gets `SDM_AUTH_DEFAULT_ROLE` (viewer). Other roles are given on the server:

```bash
docker compose exec api python -m src.api.accounts_cli create you@example.org --role curator
docker compose exec api python -m src.api.accounts_cli set-role someone@example.org analyst
docker compose exec api python -m src.api.accounts_cli reset-link someone@example.org
docker compose exec api python -m src.api.accounts_cli disable someone@example.org
docker compose exec api python -m src.api.accounts_cli list
```

`create` and `reset-link` print a one-time link (24 h); send it over a private channel.

**E-mail.** With `SDM_SMTP_*` set, new accounts must confirm their address (link plus the chosen
password) and *Forgot your password?* e-mails a reset link. STARTTLS is used and the mail
server's certificate is verified, for alert e-mails too. Without SMTP, addresses are not
confirmed: accounts work immediately, registration reveals whether an address is taken, and reset
links come from `accounts_cli`. `set-role` therefore refuses unconfirmed accounts unless you add
`--allow-unverified`.

**How it is protected**

| Concern | Measure |
| --- | --- |
| Passwords | argon2id; at least 12 characters, predictable ones refused |
| Sessions | random id in an `HttpOnly`, `SameSite=Lax` cookie (`Secure` and `__Host-` on https), stored as SHA-256; ends after 24 h idle or 7 days, on sign-out, and on any password change |
| Reset links | random, stored as SHA-256, single use, 30 minutes; the token is in the URL fragment, so it does not reach access logs |
| Guessing | per 15 min: 10 sign-ins per account and address, 100 per address; per hour: 100 per account. Shared by all API replicas |
| Finding out who has an account | same replies and same hashing work for known and unknown addresses (needs SMTP) |
| Cross-site requests | `Origin` / `Sec-Fetch-Site` check on every state-changing request |
| Coverage | every API route except `/health` and the sign-in endpoints needs a session; the gateway checks it for raster and vector tiles too |

**Before exposing the server:** terminate TLS in front of the gateway, set `SDM_APP_PUBLIC_URL` to
the `https://` address, and list the TLS proxy in `SDM_TRUSTED_PROXIES` so that rate limits see
the real client. The ports bound to `127.0.0.1` (API, tile servers, MLflow, Prefect, Postgres)
are not behind the login and must stay private. The alert RSS feed also needs a session, so
external feed readers cannot poll it; use webhook or e-mail subscriptions. Users' e-mail addresses
are shown as the author of their annotations and species lists.

### Bias benchmark

*Validation → Virtual-species bias benchmark* simulates a species with a
known niche, samples it with synthetic or real GBIF effort, fits each bias correction and
compares it with the truth next to what spatial CV on the biased data reports.

### Sampling effort

Each version also gets a global effort raster of the target group
(`effort.tif`, log₁₀ records per GBIF map pixel; *Sampling effort* switch on the observed map). It comes
with the share of land, suitable native range, established range and candidate invasion zone
that hold no record of the group at all: there, the absence of presences carries no
information.

### Storage growth

Species with no user request (no job) for `SDM_ARCHIVE_INACTIVE_AFTER_DAYS`
(default 180; `0` disables) have their feature table moved to
`species/<taxon>/archive/features_<taxon>.parquet`, recompressed with zstd. It is a derived
cache that the next training run rewrites; training snapshots are never touched, since their
SHA-256 is part of the lineage. The nightly sweep does not count as a request.

## Data layers, projections and validation

### Frontend dev server

`npm run dev` proxies `/api`, `/tiles/raster` and `/tiles/vector` to the locally published
service ports (see `vite.config.ts`), mirroring the production gateway, so the app only ever
uses same-origin relative URLs.

### Global static layer (versioned, immutable)

```bash
python -m src.features.bioclim_store build --version bioclim_v1 --resolution 2.5m
python -m src.features.bioclim_store derive --from bioclim_v1 --version bioclim_v2 --core bio1,bio12
python -m src.features.bioclim_store add-scenario --version bioclim_v2 --gcm ACCESS-CM2 --ssp ssp245 --period 2041-2060
python -m src.features.bioclim_store add-hires --version bioclim_v2 --resolution 30s   # optional, ≈10 GB download
python -m src.features.bioclim_store build-chelsa --version chelsa_v1 --match bioclim_v2  # optional, ≈5 GB download
python -m src.features.bioclim_store build-chelsa --version chelsa_v2 --match bioclim_v2 --variables default --with-hires  # CHELSA for training: + humidity/VPD/wind/… and 30″
python -m src.features.bioclim_store add-scenario --version chelsa_v2 --gcm MPI-ESM1-2-HR --ssp ssp585 --period 2041-2070  # CHELSA CMIP6 future
python -m src.features.bioclim_store add-soil --from bioclim_v2 --version bioclim_v3_soil  # SoilGrids 2.0, ≈100 MB at 5 km
python -m src.features.bioclim_store add-elevation --version bioclim_v2  # WorldClim wc2.1_<res>_elev (or --src); not a predictor
python -m src.features.quality_refs build --version quality_refs_v1  # data-quality gazetteers, ≈45 s
```

`SDM_BIOCLIM_VERSION` selects the active version. A version is never modified once a model has
used it — change the predictor screening or source by creating a new tag (`derive`), which the
model lineage then records. Scenarios and high-resolution companions (`add-hires`) are the
additive exceptions: they are projection inputs only and never change what a model was trained
on. `build-chelsa` creates a separate version (see *Climate-data cross-check*), and so does
`add-soil` (see *Soil predictors*).

### Data versioning (DVC + per-model training snapshots)

Two kinds of data, versioned by the tool that fits each:

| Data                                                                              | Versioned by                                                                             | Where                                                                                                             |
| --------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| Global static layer (`data/bioclim/<version>/`: stack, metadata, scenario COGs) | **DVC** — `data/bioclim/<version>.dvc` pointers in git, content in an S3 remote | `dvc-remote` service (local) / S3 in production                                                                 |
| Occurrences                                                                       | append-only PostGIS rows with`ingested_ts`                                             | `occurrences`                                                                                                   |
| Exact training set of each model version                                          | **immutable snapshot, SHA-256 in the lineage**                                     | `artifacts/species/<taxon>/v<N>/training_data.parquet` + `occurrence_manifest.parquet`, also logged to MLflow |
| Models and projections                                                            | `model_versions` + MLflow registry                                                     | `artifacts/species/<taxon>/v<N>/`                                                                               |

Per-species data is deliberately **not** in DVC: it is appended nightly by the service, is
independently versioned per species, and PostGIS is its system of record — a git commit per
species per night would duplicate that. What cannot be re-derived from append-only rows (the
labels implied by the native-range polygon at training time, the seeded thinning and background
sample) is what the per-version snapshot captures. Every model's lineage shows
`bioclim_sha256`, `bioclim_dvc_md5` and the two snapshot hashes, so a version can be reproduced
with `dvc pull` + its snapshot. Curated native-range polygons (a few KB of GeoJSON) stay in git,
which diffs them better than DVC would.

One-time setup (DVC as an isolated tool; keys live only in `.env` and `.dvc/config.local`, both
git-ignored):

```bash
uv tool install "dvc[s3]"                       # or: pipx install "dvc[s3]"
# .env: SDM_DVC_ACCESS_KEY / SDM_DVC_SECRET_KEY (random values; see .env.example)
docker compose --profile dvc up -d dvc-remote   # S3 gateway on 127.0.0.1:7070 (versitygw)
dvc remote modify --local storage access_key_id     "$SDM_DVC_ACCESS_KEY"
dvc remote modify --local storage secret_access_key "$SDM_DVC_SECRET_KEY"
dvc pull                                        # restore data/bioclim/* on a new machine
```

After building a new version (or adding a scenario to one):

```bash
dvc add data/bioclim/bioclim_v3 && dvc push
git add data/bioclim/bioclim_v3.dvc && git commit -m "bioclim_v3: <what changed>"
```

For production, point the remote at real object storage (`dvc remote modify storage url s3://<bucket>/sdm-dvc` and drop `endpointurl`), with credentials from the environment.

### Climate scenarios ("what-if")

After `add-scenario`, project existing models without retraining — from the species page
(**Climate scenarios** card), via `POST /api/species/{taxon_key}/scenarios`, or automatically in
the nightly sweep. Every scenario gets its **own** MESS extrapolation mask
(`extrapolation_<scenario>.tif`) and diagnostic consensus (`consensus_<scenario>.tif`); future
climates leave the training range far more often, so the current-climate masks are never reused.

A regional 30″ model on a CHELSA version (see below) is projected onto the futures registered
on its regional 30″ grid (`add-scenario --resolution 30s`), each with its own 30″ MESS mask and
consensus; those scenarios are marked `resolution: "30s"` in the API and as *30″* in the card.
Futures registered only on the version grid are still projected there (coarser).

### High-resolution regions (30″)

`add-hires` attaches a finer stack of the **same** source (WorldClim 30″) to a version; it is
refused for other sources, since predictors would change meaning. The species page's
**High-resolution detail** card then projects the current model inside the area shown on the
projection map (`POST /api/species/{taxon_key}/hires`, at most `SDM_HIRES_MAX_CELLS` cells,
≈ 33° × 33° at 30″). This is regional and on demand, not global: a global 30″ projection is
~0.9 billion cells per raster. The region gets its own suitability and MESS extrapolation COGs
(`*_hires_30s.tif`), drawn over the global layer with an outline and a **30″ detail** toggle. A
new region replaces the previous one. The model is still the one trained at the version's
resolution; only the projection is finer.

**Regional 30″ CHELSA (present and futures).** A CHELSA version gets a 30″ stack for one region,
read straight from CHELSA's native 30″ COGs, without a global download:

```bash
python -m src.features.bioclim_store add-hires --version chelsa_v1 --resolution 30s \
    --bbox -10,35,30,60                     # west,south,east,north
python -m src.features.bioclim_store add-scenario --version chelsa_v1 --resolution 30s \
    --gcm MPI-ESM1-2-HR --ssp ssp370 --period 2041-2070
```

- Reads are windowed (rasterio over `/vsicurl/`, HTTP range requests for the bbox only);
  `--src-dir` uses pre-downloaded files instead. `--max-cells` caps the stack (default 70 M
  cells per band, about 80° × 60°).
- The grid is CHELSA's own (values are not resampled), converted to WorldClim units like the
  base stack. Bands follow the version's band order; each CHELSA-BIOCLIM+ layer of the version
  gets its own 30″ file. The land mask is the version's, nearest-resampled.
- Futures use exactly the present 30″ grid and land mask; a source file on another grid is
  refused. Variables CHELSA has no future for stay present-only, as on the base grid.
- Provenance is in `metadata.json` → `hires_regions.30s`: requested bbox, grid bbox, cell size,
  every source URL with its HTTP ETag/size (or local file), and the SHA-256 of every output.
- Sources are never mixed: `--bbox` and `--resolution 30s` futures are CHELSA-only, CHELSA
  futures need a CHELSA version, and WorldClim futures are refused on CHELSA versions.
  WorldClim `add-hires` is unchanged.
- The stack covers only its bbox: study regions and *High-resolution detail* requests outside
  it are refused with the stack's extent (`GET /api/bioclim/versions` → `hires_regions`). One
  regional stack per resolution and version; for another region, derive a new version.

### Soil predictors (SoilGrids 2.0)

`add-soil` creates a **new version**: the source version's climate stack, scenarios,
high-resolution stacks and bias layers, copied unchanged, plus SoilGrids 2.0 (Poggio et al.
2021, CC BY 4.0) topsoil properties as **static predictor layers**
(`static_layers/soil_<property>.tif`). Train on it by setting
`SDM_BIOCLIM_VERSION=bioclim_v3_soil`.

- **Properties (default):** `phh2o` (pH), `sand`, `clay` (%), `soc` (g/kg), `bdod` (kg/dm³) and
  `awc`, the available water capacity: water content at 33 kPa minus 1500 kPa, in vol %.
  Silt is left out because sand + silt + clay = 100 %. Choose others with `--properties`
  (`silt`, `cfvo`, `cec`, `nitrogen`).
- **Depth:** 0–30 cm, the thickness-weighted mean of the 0–5, 5–15 and 15–30 cm layers, in
  conventional units (ISRIC conversion factors).
- **Source grid:** the ISRIC 5 km product for grids of 5′ and coarser, 1 km otherwise
  (`--source-res`). It is reprojected from Homolosine with average resampling and masked to
  the version's land cells. Pass `--src-dir` to use pre-downloaded files
  (`<prop>_<depth>_mean_<res>.tif`).
- **Predictor screening:** the VIF screen is re-run over climate + soil. `--core` protects
  predictors from it, e.g. `--core bio1,bio12,soil_sand` when substrate is a working
  hypothesis (coastal-sand invaders such as *Acacia saligna*, *Carpobrotus edulis* and
  *Heterotheca subaxillaris*). Whether soil was kept is in `metadata.json` and in each model's
  lineage.
- **Soil is static.** Future scenarios of the version reuse the same soil layers. High-resolution
  views read the version-grid soil with nearest-neighbour resampling, unless `--with-hires`
  built 1 km layers for them.
- **Gaps:** land cells without a SoilGrids prediction (water bodies, glaciers, some urban and
  bare-rock areas) have no soil value. Records there drop out of training, like records off
  the climate grid, and are projected as nodata. Each layer records its `land_coverage`.
- **Reproducibility:** each model version's reproducibility record lists every static layer,
  with its source, citation, SHA-256 and whether the model used it. This shows in the lineage
  table, the bulletin, the model card, ODMAP and the citation bundle. Soil values are sampled
  fresh each run and captured in `training_data.parquet`. The `occurrences` table caches climate
  only.

SoilGrids is itself a model product with its own uncertainty, and the bulletin says so. The
climate-data cross-check (below) swaps only the climate bands and keeps soil at its training
values.
The design, and the plan for CHELSA as a primary climate source (CHELSA CMIP6 futures,
CHELSA-BIOCLIM+ extremes), are in [ADR 0003](adr/0003-chelsa-and-soil-predictors.md).

### Choosing the climate data and predictors per species

The *Climate data & predictors* card (**Setup → Climate & region**) is backed by
`PUT /api/species/{taxon_key}/environment`. It sets two things for each species.

- **Climate data.** Choose from any installed version (`GET /api/bioclim/versions`): WorldClim
  v2.1 (1970–2000) or CHELSA V2.1 (1981–2010), with or without soil. If none is chosen, the
  species uses `SDM_BIOCLIM_VERSION`.
- **Predictors.**
  - *Automatic:* the version's global VIF shortlist.
  - *Choose variables:* pick variables grouped by process: temperature, precipitation,
    humidity & VPD, wind, radiation, water balance, growing season & frost, soil. They are
    VIF-screened on the species' own background unless you switch the screen off.

Changing either flags a retrain. Each version's lineage records the climate family, its baseline
and resolution, and the requested, dropped, used and present-only predictors.

**Which variables matter differs between species.** The *Predictor-set comparison* (**Model → Sensitivity studies**)
(`POST /api/species/{taxon_key}/predictor-comparison`) refits the current version's exact
training points with candidate sets: temperature, precipitation, + humidity/wind, + water
balance, + growing season, + soil, and all. It ranks them by spatial-CV CBI, then AUC, and marks
sets within 0.02 CBI of the best. *Use this set* stores a set as the species' choice. This is a
relative comparison on the same data, so confirm it on independent field records (*Reference
data*).

**Present-only variables.** CHELSA's future files contain BIO1–19 and the growing-season, frost,
snow and NPP variables. They do **not** contain humidity, VPD, wind, PET, moisture index or
radiation, and WorldClim futures are temperature and precipitation only. A model using
present-only variables:

- maps and validates the present distribution;
- shows its futures as *not projectable*, with the reason;
- never has missing future layers filled with present values.

**Resolution.** 30″ (about 1 km) is the finest either source offers. Use it through a regional
study region (`build-chelsa --with-hires` gives CHELSA a 30″ grid resampled onto WorldClim's;
`add-hires --bbox` reads CHELSA's native 30″ over a region, with 30″ futures). A regional 30″
CHELSA model trains, projects and projects its futures at 30″ inside the region. Global models
stay at the version's base grid; 2.5′ is recommended for production.

Design and data facts are in [ADR 0003](adr/0003-chelsa-and-soil-predictors.md).

### Climate-data cross-check (CHELSA)

`build-chelsa` downloads CHELSA V2.1 BIO1–19 (1981–2010), applies each file's declared
scale/offset, converts BIO3 from a ratio to WorldClim's percent, average-resamples onto the
`--match` version's grid and masks it to that version's land cells. Set
`SDM_CROSSCHECK_BIOCLIM_VERSION=chelsa_v1`; **Model → Sensitivity studies** then offers a cross-check
(`POST /api/species/{taxon_key}/crosscheck`). It refits the current version on CHELSA predictors
with the exact training set from its snapshot (same presences, background, feature classes,
regularisation and CV seed), then reports:

- per-predictor agreement, with a units-mismatch flag;
- both sets of spatial-CV AUC/CBI/TSS;
- Spearman ρ between the two suitability predictions;
- κ for the thresholded maps.

It ends with a verdict (`consistent` / `moderate` / `divergent`). The result is stored with the
model version (`crosscheck_<version>.json`) but never changes it. Low agreement is an uncertainty
to report next to MESS, mostly in complex terrain. It is not a reason to switch datasets
automatically.

### Validation suite (workplan phase 11)

```bash
docker compose run --rm worker python -m src.orchestration.validation_suite run   # or the UI: /validation
```

Six reference invaders (*Linepithema humile, Lantana camara, Ailanthus altissima, Vespa velutina,
Pueraria montana, Carpobrotus edulis*) are ingested and trained through the normal pipeline, then:

1. **Known-range check** — land in documented invaded regions should be suitable and control
   regions unsuitable (a plausibility check: Model B trains on invaded records).
2. **Native-only transferability test** — a Model A trained on native records only scores the
   introduced records (independent; compare with the literature's mean AUC ≈ 0.7).

The suite supplies coarse, literature-cited native-range outlines through the curated-polygon
route (`data/native_range_polygons/`); they are shown with their source in the editor and never
replace a polygon a user has edited or confirmed. Reports: `artifacts/validation/*.json`,
`GET /api/validation`, and the **Validation** page.

First run at 10′ (29 Sep 2026): 5/6 pass; mean native-only → invaded AUC 0.690 (per species
0.565–0.843), in line with the literature. *Carpobrotus edulis* is flagged for review: coastal
California scores 24 % suitable against the 25 % bar — the check box spans the Central Valley and
Sierra, while the plant is strictly coastal. The region was left as defined rather than tuned
after seeing the result; a coast-hugging outline would be the principled fix.

### As-of backtest of update policies (RQ1)

```bash
docker compose run --rm worker python -m src.orchestration.backtest run --species 2925303 \
    --cutoffs 2005 2010 2015 2020          # or POST /api/validation/backtest, or the Validation page
```

Does updating a model forecast range expansion better than a static one, and do the
extrapolation diagnostics predict where forecasts fail? For each cutoff year the records with
`event_date` year ≤ cutoff (undated records are excluded and counted) are fitted with the
production training code (quality tests, annotations, range labels, Model A/B, thinning, spatial
block CV). The GBIF target-group background asks the map API for `year=…,cutoff`. If that fails,
the usual uniform-buffer fallback is used and the reason logged. Three policies are replayed over
the cutoffs:
**static** (trained once), **fixed** (retrained at every cutoff) and **trigger** (the production
retrain rule, `delta_retrain_reason`, with the production threshold). Each model is scored on the
records after its cutoff, both up to the next cutoff and for all later years. The scores are
AUC and CBI against one shared buffered background, sensitivity at the model's logged
threshold, and the **new-cell detection rate**: the share of grid cells first occupied after the
cutoff that the model predicted suitable. Omission in those new cells is split by MESS < 0 and
by the majority extrapolation consensus. Each policy's retrain count is reported next to its
skill.

The backtest reads the repository through a read-only view. It never changes `species_registry`,
model versions or occurrences. Reports go to `artifacts/backtests/*.json`
(`GET /api/validation/backtest`) and to the separate MLflow experiment `backtest`, where nothing
is registered. Caveats are shown with the results: the transferability caveat, as-of by
observation date rather than publication date, and range labels and annotations taken from
current knowledge.

### Re-sync

**Re-sync all** on the species page (`full_resync: true`) re-fetches every record rather than
the watermark delta and appends what is missing — use it after an interrupted first ingest or
after the search-API cap changed. With GBIF credentials it is a fresh DOI-backed download (the
workplan's "periodic full refresh"), which also becomes the species' cited download; without
them it uses the capped search API. The retrain decision still only counts records actually new.

## Gateway

The `frontend` Nginx container is the **single public entry point** (`SDM_GATEWAY_PORT`,
default 8080). It serves the SPA and proxies the API (`/api/…`), the raster tiles
(`/tiles/raster/…`, titiler) and the vector tiles (`/tiles/vector/…`, pg_tileserv) on the same
origin; every other service binds to `127.0.0.1` only. The browser therefore sends the session
cookie with tile requests, and the gateway checks it with the API (`auth_request`). Upstreams are re-resolved per request (the
container's own nameserver, or `SDM_DNS_RESOLVER`), so recreating `api`, `titiler` or
`pg_tileserv` never needs a gateway restart; on Kubernetes the upstreams are therefore FQDNs.

## Deployment on Kubernetes

`deploy/k8s/base` (kustomize) contains PostGIS, Redis, MLflow, Prefect, the API, Celery
worker/beat, titiler, pg_tileserv, the gateway + Ingress, an idempotent `db-migrate` Job
(`python -m src.persistence.migrate`) and a suspended `bioclim-build` Job (2.5′).
`deploy/k8s/overlays/kind` is a single-node smoke-test overlay (dev secrets, RWO volumes, 10′
layer). For production add an overlay with registry image tags, an out-of-band `sdm-secrets`
Secret, ReadWriteMany storage for `sdm-data` / `sdm-artifacts`, and the Ingress host/TLS.

```bash
kubectl kustomize deploy/k8s/overlays/kind | kubeconform -strict -summary   # schema check
kind create cluster --name sdm
# `kind load docker-image` fails on Docker Desktop's multi-platform image store
# ("content digest ... not found"); import a single platform instead:
for img in sdm-backend:dev sdm-frontend:dev; do
  docker save --platform linux/amd64 "$img" \
    | docker exec -i sdm-control-plane ctr -n k8s.io images import --snapshotter=overlayfs -
done
kubectl apply -k deploy/k8s/overlays/kind
kubectl -n sdm port-forward svc/gateway 8088:80
```

## Troubleshooting

- **Blank maps.** Browsers cap live WebGL contexts per page; maps release their contexts on
  unmount and show a *Reload map* overlay if the browser still drops one. If a tab has been open
  across a deployment, the banner *A newer version of the dashboard has been deployed* offers a
  reload (the build id is polled from `/version.json`).
- **Basemap missing** (offline / CARTO blocked): data layers keep rendering on a plain
  background and the map says so.

## Where the scientific constraints live

| CLAUDE.md constraint         | Implementation                                                                                                                                                    |
| ---------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Transferability caveat       | `TRANSFERABILITY_CAVEAT` in every model's metrics → UI banner, map badge, bulletin                                                                             |
| MESS alongside projections   | `evaluation.mess` → `mess.tif` + `extrapolation.tif`; layers endpoint always pairs them; MESS overlay on by default; hatched in the bulletin. exDet / MOP / Shape / AOA (`evaluation.ExtrapolationReference`) → `exdet.tif`, `mop.tif`, `shape.tif`, `aoa_di.tif`, `consensus.tif`; map views, consensus overlay, bulletin table + map |
| Prefer Model B               | `maxent_trainer.select_model_type`; Model A labelled lower-confidence in API, UI, bulletin                                                                      |
| Spatial block CV             | `maxent_trainer.spatial_block_cv` on the blocks of `cv_fold_ids` (`SDM_CV_BLOCKS`: `elapid.GeographicKFold` or balanced presence blocks, ADR 0005); never random |
| CBI with AUC/TSS             | `evaluation.continuous_boyce_index`; shown first in the UI                                                                                                      |
| Native range never automated | draft-only heuristics; training gated on confirmation; editable deck.gl layer                                                                                     |
| Severity not a black box     | `severity_index.py` documents each component; weights and confidence thresholds configurable in the UI and printed in the bulletin footnote; the extrapolation consensus (MESS for older models) affects *confidence*, never the score |

## Design decisions beyond the workplan

- **`backend/src/persistence/`** was added for the repository (PostGIS + in-memory for tests),
  artifact store and MLflow registry — the layer is in the architecture but had no folder.
- **GBIF search slicing.** The search API stalls beyond offset ~10 000 (responses trickle
  indefinitely), so the credential-less fallback bisects the query into lat/lon slices of
  ≤ 9 900 records (duplicates on boundaries removed by gbifID). Every GBIF call has a
  `(10 s, 60 s)` timeout and bounded retries. `lastInterpreted` only accepts day precision, so
  incremental windows are day-granular; re-seen records never count towards the 5 % delta.
- **Protected core predictors.** Plain VIF elimination on WorldClim drops every cold-limit
  variable (BIO1/5/6/10/11 are mutually collinear), which produced implausible boreal
  suitability for *Linepithema humile*. `bio1` + `bio12` are now always retained (VIF < 5 still
  holds). On that species spatial-CV AUC rose 0.77 → 0.84 and TSS 0.44 → 0.59, and boreal
  artefacts disappeared.
- **Seeded sampling.** `elapid.sample_geoseries` takes no seed and elapid 1.0.4 has no
  distance thinning, so both are implemented in `background_sampler.py` with logged seeds.
- **Sampling effort from GBIF density tiles.** A higher taxon such as an order has tens of
  millions of records, too many to page through the search API. The map API returns per-pixel
  counts for a region in ≤ 64 tiles. A small decoder (`connectors/mvt.py`) reads them without
  adding a vector-tile dependency. Across the 8 tracked species this adds 9–20 s per training
  run and yields 9 000–9 900 background cells each.
- **Search text in the URL.** The species search keeps its text in `?q=`, a root search
  param, so a search survives reloads, back/forward navigation and shared links.
- **Retrain threshold unchanged** (5 % delta or ≥ 1 new record outside the envelope,
  `SDM_RETRAIN_DELTA_FRACTION` / `SDM_ENVELOPE_MIN_OUTSIDE_POINTS`). Changing it is a
  reviewed decision per CLAUDE.md.

## Known limitations / next steps

- Accounts have no second factor, and roles are managed on the command line, not in the
  dashboard. For single sign-on or 2FA use an identity-aware proxy (`SDM_AUTH_MODE=header`).
- Without GBIF credentials, species above `SDM_GBIF_SEARCH_MAX_RECORDS` are sampled
  proportionally per spatial slice — geographically balanced, but not the complete, DOI-citable
  dataset.
- The retrain trigger fires when ≥ 1 new record falls outside the suitability envelope
  (`SDM_ENVELOPE_MIN_OUTSIDE_POINTS=1`, per the CLAUDE.md contract). For heavily recorded species
  this retrains on most nightly checks; raising it is a reviewed decision.
- The local stack runs the 10′ climate layer; production should build 2.5′ (Kubernetes
  `bioclim-build` Job default).
- Centroid tests (1 km) can still catch genuine records where a small province's centroid lies
  inside a city: on the INPA data, 20 *Acacia saligna* records near the Jerusalem district
  centroid. Review them in the occurrence table; drop `province_centroid` from
  `SDM_QUALITY_EXCLUDE` if they are real.
- Independent evaluation is presence-heavy: few GBIF records are explicit absences, and an
  absence is a surveyed site, not an empty grid cell, so specificity is a lower bound. Quality
  tiers can weight training (`SDM_PRESENCE_WEIGHTING`). The integrated model is experimental:
  no detection sub-model and no spatial random field (ADR 0002).
- Inferred absences use a completeness *proxy* (target-group record counts per GBIF map
  pixel), not species-accumulation curves, which the map API cannot provide.
- Travel-time, road and population rasters are not downloaded automatically: their providers
  have no stable direct URL, so an operator registers the file (`add-bias-layer`).
- GCM ensembles are unweighted (model democracy); no GCM skill weighting.
- The point-process model and the shared bias are experimental (ADR 0002): no presence
  weights, linear + quadratic features only.
- The sampling-effort layer is report-only: it does not change the severity confidence label.
  Folding it into confidence would change a documented rule, so it needs the same review as
  the other confidence thresholds.

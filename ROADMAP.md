# Roadmap: a 25-year catalog of seismic surface events in the Pacific Northwest

This document describes how the repository is organized, what each pipeline stage produces, and the order in which the work will be done. It accompanies the manuscript in preparation for *Seismica* or *JGR: Earth Surface*, whose outline lives in the shared Google Doc [link to be added]. Each phase below lists the manuscript figures and supplementary items it produces.

Items marked **[verify]** are assumptions that have not yet been checked against a primary source or the relevant code release. They should be resolved before the corresponding stage is scaled up.

## Scientific scope

The catalog covers surface events (rockfalls, rock and ice avalanches, debris flows, lahars) recorded by the Pacific Northwest Seismic Network between about 2001 and 2026. Events are detected and classified with QuakeXNet and picked with a PhaseNet model retrained on analyst picks of surface events. Each event is located by three methods that measure different things. The origin, taken as the initiation point, comes from first-arrival picks. The centroid comes from a grid search on whole-event envelopes (env-loc). For events large and long enough, the amplitude-location method (AmpLoc) of Thelen and colleagues is run in sliding time windows, and the migration of its locations gives an estimate of flow path, extent, and velocity. The three locations are then compared for every event where more than one is available. Magnitude is derived from source-corrected envelope amplitudes at the centroid.

Validation is tiered by event size. Every event is checked with seismic data alone. Larger events are also checked with infrasound, and the largest events with satellite imagery. Validation statistics are reported separately for each tier, because the infrasound and satellite samples are biased toward large events and their results cannot be extrapolated to the full catalog. The validated catalog is then interpreted against meteorological conditions.

The region and time window are set in configuration files, so a single-volcano pilot and the full regional run use the same code.

## System overview

The system has three layers.

1. **Processing pipeline.** Python stages run from station metadata to the final catalog under Snakemake, on `cascadia.ess.washington.edu` for development and on Hyak for the full run. Each stage writes versioned outputs, so any stage can be re-run without reprocessing raw waveforms.
2. **Data layer.** Catalog products are CSV files, and event waveforms are packaged as a SeisBench-compatible dataset. Pandas is used for analysis.
3. **Access layer.** A static catalog explorer is hosted on the group's GitHub Pages. A server-backed API is deferred until the catalog is updated operationally.

## Repository layout

The package name `surfcat` is a placeholder.

```
surfcat/
├── pyproject.toml
├── environment.yml
├── README.md
├── ROADMAP.md
├── CITATION.cff
├── LICENSE
├── config/
│   ├── region_pnsn.yaml          # bounding box, time window, networks, channel priorities
│   ├── pilot_rainier_2025.yaml   # small end-to-end configuration for the pilot
│   ├── models.yaml               # QuakeXNet and PhaseNet versions, env-loc and AmpLoc parameters
│   └── ground_truth.yaml         # curated validation events, each with a primary source
├── src/surfcat/
│   ├── inventory/     # station-epoch table, data availability audit
│   ├── io/
│   │   ├── pnwstore.py    # local archive on pnwstore1 (through 2022)
│   │   └── earthscope.py  # ObsPy FDSN client for EarthScope (2023 onward)
│   ├── detect/        # QuakeXNet inference, per-station class probabilities
│   ├── associate/     # network coincidence and event grouping
│   ├── pick/
│   │   ├── training_set.py  # SeisBench dataset from PNSN analyst su picks
│   │   ├── train.py         # PhaseNet retraining for first arrivals
│   │   ├── evaluate.py      # retrained vs. pretrained PhaseNet on held-out su picks
│   │   └── infer.py         # picking on associated event windows, pick QC
│   ├── locate/
│   │   ├── origin.py      # first-arrival picks → initiation point
│   │   ├── centroid.py    # env-loc whole-event envelope centroid
│   │   ├── amploc.py      # sliding-window AmpLoc → trajectory, runout, extent, velocity
│   │   └── compare.py     # consistency between origin, centroid, and trajectory
│   ├── magnitude/     # amplitude correction, magnitude scale, calibration tables
│   ├── uncertainty/   # station bootstrap, parameter-sensitivity ensembles
│   ├── completeness/  # Mc(x, t) from geometry and noise, synthetic injection
│   ├── validate/
│   │   ├── tier1_seismic.py      # all events
│   │   ├── tier2_infrasound.py   # larger events
│   │   ├── tier3_satellite.py    # largest events
│   │   └── ground_truth.py       # documented events with primary sources
│   ├── meteo/         # PRISM, SNOTEL, ERA5 freezing level, atmospheric-river flags
│   ├── stats/         # rate models, superposed epoch analysis
│   ├── catalog/       # CSV schemas, writers, SeisBench dataset export
│   └── provenance.py  # records code, model, and configuration hashes on every output
├── workflow/
│   ├── Snakefile
│   └── profiles/      # cascadia and Hyak execution profiles
├── notebooks/         # one notebook per manuscript figure, numbered to match
├── tests/
│   ├── unit/
│   └── golden/        # end-to-end regression on documented events
├── docs/              # MyST / JupyterBook documentation
└── web/               # static catalog explorer
```

## Pipeline stages

### Stage 0: station inventory and availability audit

This stage builds a station-epoch table recording network, station, location and channel codes, sample rate, instrument type, operating dates, and the fraction of continuous data available per day. The table defines what the 25-year record contains in practice and is a direct input to the completeness model. It runs before any modelling decision, because the early years may be sparse and dominated by short-period, vertical-component stations.

Outputs: `stations.csv`; availability plots by year and by volcano.

**[verify]** Start dates of continuous archiving for PNSN stations, station by station.

### Stage 1: waveform access

Waveforms come from two sources, divided by year.

- **2001–2022:** the local PNSN archive on `pnwstore1`, read directly on the UW systems with no network transfer.
- **2023 onward:** EarthScope FDSN web services through the ObsPy client, cached locally per station-day.

Both readers return the same in-memory product: merged traces, identical channel priorities, instrument response handled the same way, and the same gap policy. To confirm the switch introduces no step in the catalog, one overlap year is processed from both sources, and detection counts, amplitudes, and picks are compared station by station. Raw miniSEED downloaded from EarthScope is retained only for detected event windows and for the pilot region.

**[verify]** The access interface and file layout on `pnwstore1`, whether it holds all networks and channels in the region or only some, and the choice of overlap year (for example 2022, if EarthScope holds the same data).

### Stage 2: detection and classification

QuakeXNet runs on sliding windows at each station and writes class probabilities to working CSV files, one per station and day.

**[verify]** Whether the current QuakeXNet release requires three-component input and which sample rates it supports. Single-component EHZ stations and 40 Hz channels may need a separate input path or a documented exclusion.

### Stage 3: association

A network coincidence rule groups station-level detections into events. The rule uses the surface-event probability, a minimum number of stations, and a moveout window consistent with surface-wave speeds. All thresholds live in `config/` and their effect on catalog size is reported in Supplementary Text S1.

### Stage 4: phase picking

Pretrained PhaseNet models were trained on earthquakes, and surface events have emergent onsets without a clear separation of P and S. PhaseNet is therefore retrained on PNSN analyst picks of surface events (event type su) to predict a single label: the first arriving wave, whether P or S. The retrained model is used only for events classified as surface events.

The training set is built from PNSN su events with analyst picks and packaged as a SeisBench dataset, with the first arrival stored as its own column. It is split by time and by volcano so that test events come from periods and sources the model has not seen, and the split also checks that performance holds across instrument generations. The retrained model is evaluated against pretrained PhaseNet on held-out su picks, using pick residuals, precision, and recall, with results in Supplementary Text S2.

In production, the model picks associated event windows. Quality control records pick probability and the difference between the pick and an envelope-derived onset.

Outputs: model weights with a version hash, the training dataset, the evaluation report, and `picks.csv`.

**[verify]** The number of PNSN su events with analyst picks, how those picks are labeled (P, S, or unlabeled onset), and whether the count supports training from scratch or only finetuning.

### Stage 5: location by three methods

Each method measures a different aspect of the source, so all three are retained and compared.

#### 5a. Origin from first-arrival picks

A grid search over a DEM-constrained surface, using PNSN velocity models and the Stage 4 first-arrival picks, gives the initiation point and origin time. This is computed for every event with enough picks.

#### 5b. Centroid from env-loc

Env-loc performs a grid search on whole-event envelopes: bandpass filtering, envelope computation and smoothing, site-amplification correction, and an amplitude-decay model with geometric spreading, Q, and surface-wave velocity. The result is the amplitude-weighted centroid of the event, which is also the location used for magnitude. This is computed for every event.

#### 5c. Flow dynamics from AmpLoc migration

For events above a duration and signal-to-noise threshold, AmpLoc is run in overlapping time windows to produce a time series of locations with uncertainties. The time series is constrained to physically plausible paths by snapping it to steepest-descent flow paths and the drainage network derived from the DEM. From the constrained trajectory the module estimates:

- flow path and runout length, measured along the path between the first and last well-resolved locations;
- spatial extent, defined as the area swept by the trajectory and its uncertainty;
- front or centroid velocity, from the smoothed derivative of along-path distance, with bootstrap confidence intervals.

Apparent migration can arise without source motion, for example when frequency content changes during an event or when stations drop below the noise level at different times. Every trajectory is therefore tested against a null model: a stationary synthetic source with the observed envelope shape, run through the same station geometry and noise. Only migration that exceeds the null model is reported as flow. Resolution depends on station spacing, which changed over the 25 years, so the minimum resolvable runout is estimated per epoch alongside Mc(x, t).

**[verify]** Window length and overlap that balance time resolution against location stability; duration and SNR thresholds for running AmpLoc.

#### 5d. Comparison of the three locations

For each event, the comparison module computes the origin–centroid offset and its direction relative to the local drainage, the distance from the origin to the start of the AmpLoc trajectory, and the distance from the env-loc centroid to the trajectory. For a moving flow, the origin should lie near the upslope start of the trajectory and the centroid along it. Events where the three disagree beyond their combined uncertainties are flagged for review; these flags also identify misclassified events and failures of individual methods. Summary statistics of the comparison, by event class and network epoch, are the basis of the location-methods figure and Supplementary Text S3.

Each method saves misfit surfaces for a subset of events, used in Figure 5 and the supplementary movies.

Outputs: origin, centroid, and comparison columns in `events.csv`; `trajectories.csv`; `dynamics.csv`.

### Stage 6: magnitude and uncertainty

Magnitude is computed from source-corrected envelope amplitudes. Calibration tables are stored in `config/`, and each catalog version records the calibration it used. Tier 3 events, where satellite imagery gives a mapped deposit area and in some cases a volume, provide the calibration between magnitude and event size. Location and magnitude uncertainties come from a bootstrap over stations and an ensemble over env-loc and AmpLoc parameters, and every location carries an uncertainty ellipse.

**[verify]** The calibration target for the magnitude scale (PNSN magnitudes, events of known volume, or both).

### Stage 7: completeness

Synthetic envelopes of known magnitude are injected into recorded noise at grid points and time epochs. Mc(x, t) is defined as the magnitude detected with a chosen probability and written to `completeness.csv` in long format, one row per grid node and epoch. This product is used to normalize event rates before any temporal or meteorological analysis.

### Stage 8: validation

Validation is organized in three tiers of increasing event size. Each event carries the highest tier it was eligible for and the outcome at each tier, so the catalog records both what was checked and what was confirmed.

**Tier 1, seismic (all events).** Checks use only the seismic data: class probability and agreement across stations, consistency between origin and centroid given their uncertainties, envelope shape and duration, and matching against PNSN analyst-reviewed surface events in time and space.

**Tier 2, infrasound (larger events).** Events above a magnitude threshold and within range of an operating CVO array are checked for an infrasound detection. The array back-azimuth is compared with the direction to the env-loc centroid. For events with a Stage 5c trajectory, the time evolution of back-azimuth is compared with the AmpLoc migration, which gives an independent check on flow direction and timing. Eligibility uses the array operating periods recorded in Stage 0.

**Tier 3, satellite (largest events).** Events above a higher threshold are checked for surface change near the centroid and along the trajectory. Optical imagery (Landsat throughout the period; Sentinel-2 and commercial imagery in later years) is complemented by Sentinel-1 SAR amplitude and coherence change, which is not limited by cloud cover and so matters in the Cascades. Candidate changes are reviewed manually and mapped as source scar and deposit polygons. These polygons validate the source location, runout length, and extent from Stage 5c, together with the origin from Stage 5a, and supply the size estimates used in magnitude calibration.

A curated list of documented events in `config/ground_truth.yaml`, each with a primary source, supplements all three tiers.

Validation metrics (detection rate, location error, runout and extent error) are reported per tier and per network epoch. Tier eligibility thresholds are chosen from the pilot and fixed before the full run.

**[verify]** Magnitude thresholds for Tiers 2 and 3; operating periods and detection ranges of CVO infrasound arrays; start dates of Sentinel-1 and Sentinel-2 coverage over the region and the commercial imagery available to the group.

### Stage 9: meteorological covariates and statistics

Per-event covariates are PRISM daily precipitation and temperature, snow water equivalent and snow depth from the nearest SNOTEL site, freezing-level height from ERA5, and an atmospheric-river flag. Event rates are modelled with a Poisson GLM that includes a completeness offset, and responses to atmospheric rivers and heat waves are examined with superposed epoch analysis.

**[verify]** The ERA5 variable used for freezing level and the atmospheric-river catalog to adopt. Credentials such as the CDS API key are kept out of the repository.

## Data model

All catalog products are plain CSV files, with metadata that follows SeisBench conventions so the event waveforms can be loaded directly as a SeisBench dataset. This keeps the catalog readable without a database, easy to inspect in a spreadsheet or pandas, and reusable for retraining or benchmarking pickers and classifiers.

### SeisBench-compatible waveform dataset

Each catalog version includes a SeisBench dataset of event windows: `metadata.csv` with one row per trace, and the corresponding waveform file. Column names follow the SeisBench prefixes:

- `source_*` for event attributes: identifier, origin time, origin latitude and longitude, magnitude and magnitude type, and event class (rockfall, avalanche, debris flow, lahar);
- `station_*` for network, station, and location codes and station coordinates;
- `trace_*` for trace name, start time, sampling rate, channel, and the first-arrival sample (analyst or retrained PhaseNet);
- `path_*` for source–station distance and back-azimuth.

Attributes specific to this catalog use the same prefixes, for example `source_centroid_latitude_deg`, `source_runout_m`, `source_velocity_m_s`, `source_validation_tier`, and `trace_envelope_amplitude`.

**[verify]** Exact standard column names and waveform file format against the current SeisBench documentation before the first export, and whether any additional columns break SeisBench loaders.

### Catalog tables

The remaining products are CSV files keyed by `event_id` or by station code:

| File | One row per | Contents |
|---|---|---|
| `stations.csv` | station epoch | codes, coordinates, sample rate, instrument type, operating dates, availability fraction |
| `events.csv` | event | origin, centroid, magnitude, class probabilities, uncertainties, location-comparison metrics, highest validation tier reached |
| `picks.csv` | pick | event, station, first-arrival time, probability, envelope onset difference, model version |
| `trajectories.csv` | event × time window | centroid position and uncertainty, along-path distance |
| `dynamics.csv` | event with a trajectory | runout, extent, velocity with confidence intervals, null-test result, resolution flag |
| `validation.csv` | event × tier × source | tier, data source, outcome, reference to image or array |
| `meteo.csv` | event | precipitation, temperature, SWE, snow depth, freezing level, atmospheric-river flag |
| `completeness.csv` | grid node × epoch | longitude, latitude, epoch, Mc, minimum resolvable runout |

Every file carries a `catalog_version` column and a header block recording the git commit and configuration hash, so successive releases coexist and the manuscript cites one frozen version. Station-level class probabilities from Stage 2 are working files: they are kept only as long as needed to re-run association and are summarized in `picks.csv` and `events.csv` for release.

A QuakeML export can be added later if the catalog is contributed to PNSN or ComCat.

## Testing and reproducibility

Unit tests run with pytest on small synthetic waveforms through GitHub Actions. A set of golden events runs end to end in continuous integration, beginning with the 2014 Oso landslide and well-recorded events from the Rainier pilot. Golden events are chosen to span all three validation tiers, and at least one should have a mapped deposit so that runout and velocity are also tested. A code change that moves a golden event's location, magnitude, or runout beyond a set tolerance fails the build.

Every output file records the git commit, the hash of the model weights, and the hash of the configuration. Code releases receive a DOI through the GitHub–Zenodo integration, and each catalog version is deposited separately with its own DOI.

## Catalog explorer

The first version is a static site on the group's GitHub Pages. It reads the release CSV files in the browser and renders maps with MapLibre, with filters for time, magnitude, class, volcano, and validation tier. For events with a trajectory, the explorer draws the flow path and plays back the centroid migration. Because it needs no server, it can be archived with the manuscript. A server-backed service will be considered only if the catalog is maintained operationally after publication.

## Phases

| Phase | Scope | Deliverable | Manuscript items |
|---|---|---|---|
| 0 | Repository skeleton; Stage 0 audit; `pnwstore1` and EarthScope readers with overlap-year comparison | `stations.csv`, availability plots, continuity report | Fig. 1; inputs to Fig. 4 |
| 1 | PhaseNet retraining on su picks; pilot on Mount Rainier, one year, end to end with all three location methods | Retrained model and evaluation, pilot catalog, golden-event tests | Figs. 3, 5; Text S2 |
| 2 | Tiered validation, trajectory null tests, and magnitude calibration on the pilot | Tier thresholds, calibration tables, validation report | Figs. 6, 7, flow-dynamics figure; Texts S2–S4 |
| 3 | Full region and period on Hyak | Catalog v1.0 with trajectories for eligible events | Figs. 8, 9 |
| 4 | Completeness and meteorological analysis | Mc(x, t) grids, rate models | Figs. 4, 10, 11; Texts S5–S6 |
| 5 | Figures, data release, explorer | Zenodo DOIs, explorer site | Supplementary tables and movies |

Phase 2 is also where the trajectory method is either accepted or restricted: if few pilot trajectories exceed the null model, flow dynamics will be reported as case studies for the best-recorded events instead of as a catalog-wide attribute.

Phase 2 is also the decision point for the retrained picker. If it does not improve on pretrained PhaseNet for held-out su picks, or if pilot origins disagree systematically with the AmpLoc trajectories, the origin module will use envelope-derived onset times instead. This change is far cheaper to make before the full run in Phase 3.

## Open items to verify

- Continuous-data availability for PNSN stations before the mid-2000s.
- QuakeXNet input requirements (component count, sample rates) and class definitions in the current release.
- Access interface and coverage of `pnwstore1`, and the overlap year for comparing it with EarthScope.
- Number and labeling of PNSN su analyst picks available for retraining PhaseNet.
- Magnitude calibration target and the events used for calibration.
- Magnitude thresholds for validation Tiers 2 and 3.
- Window length, overlap, and eligibility thresholds for trajectory estimation.
- Satellite archives available for the period (Landsat, Sentinel-1, Sentinel-2, commercial).
- Operating periods of CVO infrasound arrays.
- ERA5 freezing-level variable and atmospheric-river catalog.
- Storage and compute estimates, once Stage 0 is complete.
- SeisBench column names and waveform file format for the dataset export.
- Final package name.

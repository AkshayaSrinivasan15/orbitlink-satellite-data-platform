# OrbitLink — Satellite Data Engineering and Communication Analysis

OrbitLink combines data engineering with satellite communication modelling. The project collects and preserves orbital elements from CelesTrak, validates and versions them, and uses the historical data to predict satellite positions, ground-station contact windows and radio-frequency (RF) quantities. It has a local Python workflow and a Databricks lakehouse implementation.

The research question is whether predictions from older and newer orbital elements disagree enough to matter when planning satellite contacts and frequency correction. The experiment compares two archived snapshots for Hubble, ISS and NOAA-20 using the same time interval and hypothetical ground stations.

**[Read the technical research report (PDF)](docs/OrbitLink_Research_Report.pdf)** · **[Experiment evidence](docs/research/20261224T054610901839Z/)** · **[Databricks setup](docs/DATABRICKS_SETUP.md)**

## Architecture

![OrbitLink architecture: local batch pipeline, Databricks lakehouse and research workflow](docs/architecture.png)

- **Ingestion:** timestamped General Perturbations (GP) CSV snapshots from the [CelesTrak active-satellite feed](https://celestrak.org/NORAD/elements/gp.php?GROUP=active&FORMAT=csv).
- **Data quality:** configuration-driven schema, numeric, integer, uniqueness, orbital range and epoch checks. Invalid rows are quarantined; valid rows with freshness warnings are retained. Batch identifiers, source filenames, ingestion times, processing times and ruleset versions provide lineage.
- **Incremental processing:** the local SQLite control database and cloud Delta control table record batch state and SHA-256 checksums of source files and validation rules. Unchanged successful batches are skipped; changed sources, changed rules, failed or interrupted batches and missing outputs can trigger processing. The cloud implementation also reconciles per-batch output counts.
- **Historical modelling:** SCD Type 2-style orbital versions with hash-based change detection, validity intervals, current-version indicators and latest-snapshot presence. Absence from a snapshot is not treated as proof of satellite decay.
- **Gold:** run-specific local CSV outputs with a manifest and checksums, and managed Gold Delta tables in Databricks. The same science functions are reused in both implementations.
- **Research:** a separate notebook reads archived Silver observations, compares older and newer predictions, validates the results and writes run-specific evidence to a Unity Catalog volume.

The local-to-cloud transfer and notebook execution are manual in this version. The cloud batch workflow updates Bronze and Silver data for affected batches; history refresh and Gold or research execution are separate operations. There is no deployed ADF pipeline, continuously running scheduler or live RF receiver.

**Technology:** Python 3.12, pandas, NumPy, SQLite, PySpark, Databricks Free Edition, Delta Lake, Unity Catalog, Skyfield, SGP4, Matplotlib, pytest and Git.

## Dataset and historical results

The two archived CelesTrak snapshots contain 17 source fields per record, including NORAD catalog ID, epoch, mean motion, eccentricity and inclination.

| Snapshot (UTC) | Records |
|---|---:|
| 26 Oct 2026, 08:45:40 | 16,792 |
| 30 Nov 2026, 14:34:56 | 16,925 |
| **Total observations** | **33,717** |

The local historical pipeline reported 17,036 distinct satellite IDs, 33,717 orbital versions, 16,681 superseded versions, and 17,036 latest-known versions. Of those latest-known IDs, 16,925 were present in the newer snapshot and 111 were absent. Both batches reconciled without quarantined real records; this does not mean every accepted record was warning-free.

The archived Gold run using the newer snapshot and three configured ground stations produced 3 satellite positions, 33 complete passes, 1,370 RF samples and 33 pass summaries. These are results for the fixed case, not general performance benchmarks.

## Satellite communication modelling

The science modules initialise SGP4 satellites from GP/OMM-compatible records using Skyfield and propagate positions in the GCRS reference frame. Ground-station geometry is derived from configurable latitude, longitude, altitude and minimum elevation.

For a complete predicted pass, the analysis calculates acquisition of signal (AOS), loss of signal (LOS), maximum elevation, range, range rate, first-order one-way Doppler shift and free-space path loss (FSPL).

- Doppler shift: `-f × range_rate / c` (negative for recession).
- Free-space path loss: `20 log10(4πdf/c)` dB, with distance and speed of light in consistent units.

Chennai, Ooty and Boston are **hypothetical** stations with a 10° elevation threshold and a 437 MHz reference carrier. This frequency is an experiment setting, not a claim about the actual transmitter on each satellite.

## Orbital element freshness experiment

The experiment uses orbital records from the two batches above, evaluating predictions at **30 November 2026 15:00 UTC to 1 December 2026 15:00 UTC**.

- Three satellites: Hubble (20580), ISS (25544), NOAA-20 (43013).
- Older elements: about 36 days after epoch at the start; newer elements: less than 13 hours after epoch.
- 49 prediction times per satellite per snapshot, sampled every 30 minutes.
- Ground-station predictions for 18 satellite/station/snapshot scenarios.
- RF comparison every 10 seconds within the shared portions of matched contact windows.

### Results

| Satellite | Mean position difference (km) | Mean velocity difference (m/s) | Matched passes | Mean absolute AOS difference (s) | Mean absolute Doppler difference (Hz) |
|---|---:|---:|---:|---:|---:|
| Hubble | 352.86 | 393.62 | 9 | 48.44 | 2,273.41 |
| ISS | 337.27 | 380.12 | 13 | 45.38 | 2,437.82 |
| NOAA-20 | 79.81 | 82.37 | 11 | 10.12 | 308.90 |

The two sets produced 294 successful orbital predictions (147 matched pairs), 66 complete predicted passes (33 matched pairs and no unmatched passes), and 1,182 paired RF samples. The largest sampled Doppler and FSPL differences were 6.19 kHz and 2.73 dB for ISS. Despite equal pass counts and small altitude differences, predicted contact schedules and frequency correction can disagree significantly.

![Orbital element freshness experiment: position, velocity and altitude differences](docs/research/20261224T054610901839Z/orbital_freshness.png)

### ISS case study — Ooty, India

The ISS pass with the highest newer-snapshot peak elevation over Ooty was selected, using the earliest acquisition as a tie-breaker. The older elements placed AOS about 44 seconds later and LOS about 47 seconds later. The curves show the resulting differences in predicted Doppler shift and FSPL over their shared contact window.

![ISS contact timing and communication predictions over Ooty](docs/research/20261224T054610901839Z/ooty_communication_case_study.png)

**Interpretation:** these values are disagreements between two model predictions, not measured orbital errors or observed communication failures. The newer elements are not ground truth. The experiment covers only three satellites, two snapshots and one day; it does not isolate element age from orbital fits, maneuvers or drag. No real antenna, receiver, link budget or propagation-channel measurements are included.

## Reproducibility and evidence

The included [research archive](docs/research/20261224T054610901839Z/) contains 12 CSV datasets (including two empty failure/unmatched tables), two figures, the station configuration, a run manifest and a two-run reproducibility report. Only the six selected research input records are included, not the full original catalog snapshots.

The manifest records each artifact's SHA-256 hash, byte size and CSV row count where applicable. The notebook's reproducibility report records 12 byte-identical CSV datasets across the baseline and repeat runs. The earlier run itself is not bundled, so the archive permits independent integrity checks of the supplied run but not a fresh comparison of both runs.

Verify the supplied evidence using Python's standard library (no network or cloud account required):

```bash
python docs/verify_research.py
```

The [run manifest](docs/research/20261224T054610901839Z/run_manifest.json) specifies the scientific package versions used in Databricks.

## Getting started

### Local workflow

Run from the repository root. Python 3.12 and the dependency versions pinned in [Requirements.txt](Requirements.txt) were used for the local implementation.

```bash
python -m pip install -r Requirements.txt
python -m pytest -q
```

To process current CelesTrak snapshots:

```bash
python -m src.fetch_satellite_data
python -m src.incremental_pipeline
python -m src.build_orbital_history
```

Fetching today will produce a **new** snapshot; it will not recreate the two archived 2026 catalogs. At least two dated snapshots are needed to investigate historical changes. For historical reproduction, place the original CSVs, if available, in `data/bronze/` with their unchanged timestamped filenames.

For the fixed newer-snapshot experiment (requires that archived batch's validated CSV):

```bash
python -m src.run_gold_pipeline --silver-file data/silver/satellites_20261130T143456Z_validated.csv --satellites 25544 20580 43013 --start 2026-11-30T15:00:00Z --hours 24 --interval 10
```

For other snapshots, replace the input filename and prediction period with appropriate values, and select NORAD IDs present in the input. Use a prediction time close to those orbital epochs. Gold output is written to `data/gold/runs/<run_id>/`; SQLite metadata, local CSVs and logs are Git-ignored.

### Databricks workflow

The notebooks use a preconfigured Unity Catalog catalog, managed volume, Delta tables and serverless Python/Spark compute. See the [setup and execution guide](docs/DATABRICKS_SETUP.md) for initial loading, dependency requirements, bootstrap sequencing and rerun cautions. The historical experiment expects the original two snapshots; simply loading a newer live catalog will not satisfy its fixed research assertions.

## Verification and tests

**Local verification: 119 tests passed, 0 failed.** 18 Skyfield/NumPy dependency deprecation warnings were reported.

Local pytest suites cover validation and quarantining, checksum-based batch decisions, interrupted or failed runs, data reconciliation, historical versions and deterministic outputs, orbital geometry, physics equations, pass sampling and Gold integration. Run `python -m pytest -q` to verify the suite in your environment.

Cloud notebook `07_cloud_integration_tests.ipynb` defines eight controlled records (three accepted, five quarantined) to exercise the shared PySpark validation module. The research notebook checks input identity, prediction pairing, contact-window matching, RF equation consistency, sampling intervals and artifact integrity. These checks verify computational behaviour; they are not validation against external precise ephemerides or real RF observations.

## Repository structure

```text
orbitlink-satellite-data-platform/
├── config/
│   ├── validation_rules.json
│   └── ground_stations.json
├── src/
│   ├── fetch_satellite_data.py
│   ├── check_data_freshness.py
│   ├── transform_satellite_data.py
│   ├── batch_control.py
│   ├── incremental_pipeline.py
│   ├── build_orbital_history.py
│   ├── compare_snapshots.py
│   ├── cloud_validation.py
│   ├── propagate_satellite.py
│   ├── predict_satellite_passes.py
│   ├── analyze_satellite_communication.py
│   └── run_gold_pipeline.py
├── tests/                         # Six pytest modules
├── 01_bronze_validation.ipynb
├── 02_silver_transformation.ipynb
├── 03_silver_orbital_history.ipynb
├── 04_cloud_batch_control.ipynb
├── 05_gold_satellite_intelligence.ipynb
├── 06_incremental_ingestion.ipynb
├── 07_cloud_integration_tests.ipynb
├── 08_orbital_freshness_research.ipynb
├── docs/
│   ├── architecture.png
│   ├── OrbitLink_Research_Report.pdf
│   ├── DATABRICKS_SETUP.md
│   ├── verify_research.py
│   └── research/20261224T054610901839Z/
├── Requirements.txt
└── README.md
```

## Next research directions

- Extend the experiment to multiple element ages, more satellites and longer observation periods.
- Compare orbital results with independent precise ephemerides and time-aligned RF observations where available.
- Evaluate sensitivity to sampling interval and elevation threshold.
- Extend ingestion to additional sources and automate orchestration in a future stage.

## References

1. CelesTrak, [GP data formats](https://celestrak.org/NORAD/documentation/gp-data-formats.php).
2. Vallado, D. A. et al. (2006), [Revisiting Spacetrack Report #3](https://celestrak.org/publications/AIAA/2006-6753/), AIAA 2006-6753.
3. Skyfield, [Earth satellites](https://rhodesmill.org/skyfield/earth-satellites.html).
4. ITU-R, [Recommendation P.525-5 — Calculation of free-space attenuation](https://www.itu.int/rec/R-REC-P.525-5-202411-I/en).
5. Databricks, [Medallion lakehouse architecture](https://docs.databricks.com/aws/en/lakehouse/medallion).

**Akshaya Srinivasan**

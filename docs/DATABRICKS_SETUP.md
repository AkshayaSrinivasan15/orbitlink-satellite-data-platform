# Databricks execution guide

OrbitLink uses Databricks Free Edition and Unity Catalog. This is a guide to the manually bootstrapped workspace used for the experiment, not a one-command deployment or an automated job. Use a sandbox catalog and check notebook cells before running them, especially notebook 04's controlled reprocessing and the table replacement operations.

## 1. Prepare the workspace

- Clone/import the repository into a Databricks Git folder. Keep the notebooks at its root so that the `src/` and `config/` paths resolve.
- Attach serverless Python/Spark compute. Install the scientific libraries in the notebook environment (Skyfield 1.55, sgp4 2.27, NumPy, pandas, Matplotlib). The exact research environment is recorded in [run_manifest.json](research/20261224T054610901839Z/run_manifest.json). It differs from the local requirements; do not blindly replace Databricks-managed dependencies with the local pins.
- Use a catalog named `orbitlink` and schemas `bronze`, `silver`, `control`, `gold` and `research`. The Bronze managed volume is `raw_snapshots`. Create these if they do not exist and you have workspace permissions.

In the SQL editor, the setup objects are:

```sql
CREATE CATALOG IF NOT EXISTS orbitlink;
CREATE SCHEMA IF NOT EXISTS orbitlink.bronze;
CREATE SCHEMA IF NOT EXISTS orbitlink.silver;
CREATE SCHEMA IF NOT EXISTS orbitlink.control;
CREATE SCHEMA IF NOT EXISTS orbitlink.gold;
CREATE SCHEMA IF NOT EXISTS orbitlink.research;
CREATE VOLUME IF NOT EXISTS orbitlink.bronze.raw_snapshots;
```

Notebook 08 also creates the research schema and its `experiment_artifacts` volume.

## 2. Load the raw snapshots

Manually upload the two original CelesTrak CSV snapshots to:

```text
/Volumes/orbitlink/bronze/raw_snapshots/
    satellites_20261026T084540Z.csv
    satellites_20261130T143456Z.csv
```

The full historical files are not committed to Git. The six research records in the evidence directory are **not** a substitute for the full catalog files for this bootstrap.

In an empty project workspace, create the Bronze managed Delta table using the source reader and file metadata convention used by notebook 04:

```sql
CREATE TABLE IF NOT EXISTS orbitlink.bronze.satellite_raw
USING DELTA AS
SELECT *,
       _metadata.file_name AS SOURCE_FILE,
       regexp_replace(_metadata.file_name, '[.]csv$', '') AS BATCH_ID
FROM read_files(
    '/Volumes/orbitlink/bronze/raw_snapshots/*.csv',
    format => 'csv',
    header => true,
    inferColumnTypes => false
);
```

Verify both batch counts. With the original two files, these should be 16,792 and 16,925 (33,717 total). This is a one-time seed operation. Do not use it to overwrite an existing working table; subsequent ingestion goes through the incremental workflow.

```sql
SELECT BATCH_ID, COUNT(*) AS records
FROM orbitlink.bronze.satellite_raw
GROUP BY BATCH_ID
ORDER BY BATCH_ID;
```

## 3. Notebook execution

| Notebook | Purpose and usage |
|---|---|
| 01 — Bronze validation | Inspect the initial raw table and batch counts. |
| 02 — Silver transformation | Initialise validated observations and quarantine Delta tables; execute in cell order, once for the initial bootstrap. |
| 03 — Silver orbital history | Build the SCD2-style orbital history from accepted observations. Refresh after changes to relevant batches. |
| 04 — Cloud batch control | Register the initial source files, reconcile Bronze/Silver counts, create control/audit tables and exercise incremental processing. Its final controlled reprocessing cell is specific to the two original batches and should only be run deliberately in the test workspace. |
| 05 — Gold satellite intelligence | Generate and publish the fixed newer-snapshot Gold outputs. Includes assertions for the three-satellite case. |
| 06 — Incremental ingestion | Plan and execute batch changes from the volume using source/config checksums and batch-level reconciliation. Run after bootstrap. Unchanged batches should be skipped. Refresh history separately when a batch changes. |
| 07 — Cloud integration tests | Exercise eight controlled data-quality cases using a record from the original newer snapshot as a template. Does not publish the test records to the normal tables. |
| 08 — Orbital freshness research | Run the fixed historical comparison from Silver, save evidence, and verify repeatability. Notebook cells depend on variables defined in previous cells; run in order. |

Notebook 02's initial managed-table creation is intended for a new workspace. Notebook 03 and notebook 05 replace their published history/Gold tables; notebook 04 includes a deliberate historical batch reprocessing test. Avoid running all notebooks indiscriminately in a workspace with data you want to preserve. The notebooks were developed and run individually.

## 4. Cloud objects

| Layer | Object |
|---|---|
| Bronze | `orbitlink.bronze.satellite_raw` |
| Silver | `orbitlink.silver.satellite_observations` |
| Silver | `orbitlink.silver.satellite_quarantine` |
| Silver | `orbitlink.silver.satellite_orbital_history` |
| Control | `orbitlink.control.batch_control` |
| Audit | `orbitlink.control.pipeline_audit` |
| Gold | `orbitlink.gold.satellite_positions` |
| Gold | `orbitlink.gold.satellite_passes` |
| Gold | `orbitlink.gold.communication_samples` |
| Gold | `orbitlink.gold.communication_summary` |
| Research | `/Volumes/orbitlink/research/experiment_artifacts/<run_id>/` |

For the original Gold case, the four Gold tables should contain 3, 33, 1,370 and 33 rows respectively. Table publication includes run IDs, source batch lineage and row-count validation. The Gold tables should not be taken as a permanent archive of every run; repeated publication replaces them.

## 5. Research repeatability

Notebook 08 expects both original batches and the selected three NORAD catalog IDs. Cells 1–16 set up the experiment, validate results, generate figures and save the run. After one complete run has been saved, execute a second experiment with identical inputs and parameters; the verification cell requires a prior experiment run. The last cell packages the verified current run into the release export. Do not repeatedly execute the persistence cell alone and interpret that as independent computational repeatability.

Outputs are written to the research volume. The included [experiment evidence](research/20261224T054610901839Z/) is the repeat run exported on 24 December 2026. It includes the reported byte-identical comparison of 12 CSV files to an earlier run; it does not include the earlier run's bytes.

From a local clone, check the included artifacts:

```bash
python docs/verify_research.py
```

## Scope

The architecture demonstrates batch processing, lineage, versioning, data-quality tests and reproducible computational satellite analysis. It does not claim live data streaming, autonomous orchestration, operational receiving stations, or measured orbital and RF accuracy. The SQL above describes the manual initialisation required by the committed notebooks; workspace permissions and runtime differences may require adaptation.
